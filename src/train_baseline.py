"""Step 4: Time-based split, recency-weighted baseline (Logistic Regression), and evaluation.

Splits strictly by season (Train 2008-2023, Val 2024, Test 2025-2026). Uses the
leak-free numerical state, Elo, and era/venue par features built in Step 3 (avoiding
raw one-hot team/venue IDs that memorize small-sample grounds), compares unweighted
vs recency-weighted Logistic Regression on Validation (2024), and saves the baseline
model to `models/baseline_logreg.joblib`.

Run from the project root:
    python -m src.train_baseline
"""
from __future__ import annotations

import inspect
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BASELINE_MODEL_PATH,
    FEATURES_PATH,
    MODELS_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.evaluation import (
    calibration_table,
    compute_metrics,
    compute_recency_weights,
    evaluate_by_innings,
    evaluate_by_phase,
    split_by_season,
)
from src.features import (
    COMMON_NUM_FEATURES,
    SECOND_INNINGS_EXTRA_FEATURES,
    featurize_scenario,
)
from src.model_utils import DualInningsWinModel

INN1_COLS = [f for f in COMMON_NUM_FEATURES if f != "innings"]
INN2_COLS = [f for f in COMMON_NUM_FEATURES + SECOND_INNINGS_EXTRA_FEATURES if f != "innings"]


def make_logreg_pipeline(alpha: float = 20.0) -> Pipeline:
    # sklearn 1.10+ replaced C with alpha=1/C; older type stubs still expect C.
    supports_alpha = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    reg_param = {"alpha": alpha} if supports_alpha else {"C": 1.0 / alpha}
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**reg_param, max_iter=1000, solver="lbfgs")),
    ])


def fit_dual_baseline(
    train_df: pd.DataFrame,
    half_life_years: float | None,
    alpha: float = 20.0,
) -> DualInningsWinModel:
    """Fit separate Innings 1 and Innings 2 Logistic Regression models with recency weights."""
    t1 = train_df[train_df["innings"] == 1]
    t2 = train_df[train_df["innings"] == 2]

    w1 = compute_recency_weights(t1["season"], half_life_years)
    w2 = compute_recency_weights(t2["season"], half_life_years)

    pipe1 = make_logreg_pipeline(alpha=alpha)
    pipe2 = make_logreg_pipeline(alpha=alpha)

    pipe1.fit(t1[INN1_COLS], t1["batting_team_won"], clf__sample_weight=w1)
    pipe2.fit(t2[INN2_COLS], t2["batting_team_won"], clf__sample_weight=w2)

    return DualInningsWinModel(
        model_inn1=pipe1,
        model_inn2=pipe2,
        cols_inn1=INN1_COLS,
        cols_inn2=INN2_COLS,
        metadata={"model_type": "baseline_logreg", "half_life_years": half_life_years, "alpha": alpha},
    )


def print_top_coefficients(pipe: Pipeline, cols: list[str], title: str, top_k: int = 10) -> None:
    coefs = pipe.named_steps["clf"].coef_[0]
    s = pd.Series(coefs, index=cols).sort_values()
    print(f"\n{title} — strongest negative / positive standardized weights:")
    top = pd.concat([s.head(top_k // 2), s.tail(top_k // 2)])
    for feat, val in top.items():
        print(f"  {feat:<28} {val:+.4f}")


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    train_df, val_df, test_df = split_by_season(df)

    print(
        f"Splits -> Train {TRAIN_SEASONS[0]}-{TRAIN_SEASONS[-1]}: {train_df['match_id'].nunique()} matches ({len(train_df):,} rows) | "
        f"Val {VAL_SEASONS[0]}: {val_df['match_id'].nunique()} matches ({len(val_df):,} rows) | "
        f"Test {TEST_SEASONS[0]}-{TEST_SEASONS[-1]}: {test_df['match_id'].nunique()} matches ({len(test_df):,} rows)"
    )

    # 1. Dumb baseline (training win rate per innings)
    priors = train_df.groupby("innings")["batting_team_won"].mean().to_dict()
    val_prior_prob = val_df["innings"].map(priors).to_numpy()
    prior_metrics = compute_metrics(val_df["batting_team_won"].to_numpy(), val_prior_prob)
    print(
        f"\nPrior-only baseline on Val (2024): "
        f"log_loss={prior_metrics['log_loss']:.4f}, brier={prior_metrics['brier']:.4f}, "
        f"auc={prior_metrics['roc_auc']:.4f}, acc={prior_metrics['accuracy']:.4f}"
    )

    # 2. Sweep recency half-life strictly on Validation (2024)
    print("\nRecency weighting sweep on Validation (2024):")
    candidates = [None, 20.0, 12.0, 8.0, 5.0, 3.0]
    best_hl = None
    best_val_ll = float("inf")
    best_model = None

    for hl in candidates:
        model = fit_dual_baseline(train_df, half_life_years=hl, alpha=20.0)
        val_prob = model.predict_proba(val_df)[:, 1]
        m = compute_metrics(val_df["batting_team_won"].to_numpy(), val_prob)
        m1 = compute_metrics(
            val_df.loc[val_df.innings == 1, "batting_team_won"].to_numpy(),
            val_prob[val_df.innings == 1],
        )
        m2 = compute_metrics(
            val_df.loc[val_df.innings == 2, "batting_team_won"].to_numpy(),
            val_prob[val_df.innings == 2],
        )
        w_series = compute_recency_weights(train_df["season"], hl)
        ratio_23_08 = w_series[train_df["season"] == 2023][0] / w_series[train_df["season"] == 2008][0]
        label = "Unweighted" if hl is None else f"Half-life {hl:>4.1f}y"
        print(
            f"  {label:<16} (2023/2008={ratio_23_08:>4.1f}x) | "
            f"log_loss={m['log_loss']:.4f} (inn1={m1['log_loss']:.4f}, inn2={m2['log_loss']:.4f}) "
            f"| brier={m['brier']:.4f} | auc={m['roc_auc']:.4f}"
        )
        if m["log_loss"] < best_val_ll:
            best_val_ll = m["log_loss"]
            best_hl = hl
            best_model = model

    assert best_model is not None
    print(f"\nBest on Validation (2024) -> half_life_years={best_hl}")

    # 3. Full evaluation on Validation (2024) and Test (2025-2026)
    val_prob = best_model.predict_proba(val_df)[:, 1]
    test_prob = best_model.predict_proba(test_df)[:, 1]

    print("\n=== Validation (2024) Metrics ===")
    print(evaluate_by_innings(val_df, val_prob).round(4).to_string())

    print("\n=== Test (2025-2026) Metrics ===")
    print(evaluate_by_innings(test_df, test_prob).round(4).to_string())

    print("\n=== Test (2025-2026) Phase Breakdown ===")
    print(evaluate_by_phase(test_df, test_prob).round(4).to_string(index=False))

    cal_df, ece = calibration_table(test_df["batting_team_won"].to_numpy(), test_prob, n_bins=10)
    print(f"\n=== Test Calibration (ECE = {ece:.4f}) ===")
    print(cal_df.to_string(index=False))

    # 4. Coefficient sanity check
    print_top_coefficients(best_model.model_inn1, INN1_COLS, "Innings 1 LogReg", top_k=10)
    print_top_coefficients(best_model.model_inn2, INN2_COLS, "Innings 2 LogReg", top_k=10)

    # 5. Save baseline model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BASELINE_MODEL_PATH)
    print(f"\nSaved baseline model -> {BASELINE_MODEL_PATH.relative_to(BASELINE_MODEL_PATH.parents[2])}")

    # 6. Quick sanity prediction: KKR vs DC at 50 balls bowled
    s1 = featurize_scenario(
        innings=1,
        batting_team="Kolkata Knight Riders",
        bowling_team="Delhi Capitals",
        balls_bowled=50,
        runs=85,
        wickets=2,
        venue="Eden Gardens, Kolkata",
    )
    p1 = best_model.predict_proba(s1)[0, 1]

    s2 = featurize_scenario(
        innings=2,
        batting_team="Kolkata Knight Riders",
        bowling_team="Delhi Capitals",
        balls_bowled=50,
        runs=85,
        wickets=2,
        target=195,
        venue="Eden Gardens, Kolkata",
    )
    p2 = best_model.predict_proba(s2)[0, 1]
    print("\nSanity check (KKR vs DC at 50 balls, 85/2, Eden Gardens):")
    print(f"  1st innings (setting target) -> KKR win prob: {p1:.1%} | DC win prob: {1 - p1:.1%}")
    print(f"  2nd innings (chasing 195)    -> KKR win prob: {p2:.1%} | DC win prob: {1 - p2:.1%}")


if __name__ == "__main__":
    main()
