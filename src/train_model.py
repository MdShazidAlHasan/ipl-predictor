"""Step 5: Train ensemble models (LogReg + era-invariant HGB) with rolling-CV selection.

Uses strictly era-invariant features for HistGradientBoosting (no raw runs, CRR,
target, or match-identifying raw Elo/par floats) so tree splits transfer cleanly to
high-scoring 2025-2026 seasons without memorizing matches.

Selects recency weighting and blend weights using 3-year rolling time-series CV
(2022, 2023, 2024) without touching Test (2025-2026), then evaluates once on Test
(2025-2026) against Step 4's `baseline_logreg.joblib` and verifies cricket sanity checks.

Run from the project root:
    python -m src.train_model
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BASELINE_MODEL_PATH,
    FEATURES_PATH,
    MODEL_PATH,
    MODELS_DIR,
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
from src.model_utils import (
    DualInningsWinModel,
    LogitBlendClassifier,
    make_logreg,
)

INN1_ALL = [f for f in COMMON_NUM_FEATURES if f != "innings"]
INN2_ALL = [f for f in COMMON_NUM_FEATURES + SECOND_INNINGS_EXTRA_FEATURES if f != "innings"]

# Strictly era-invariant / non-identifying features for tree models:
# removes raw runs, CRR, target, era_par, and raw bat/bowl Elo so trees generalize across eras.
INN1_TREE = [
    "balls_left", "wickets_left", "runs_vs_par_pace", "crr_vs_par_rr",
    "recent_rr_30", "recent_wickets_30", "venue_chase_win_rate",
    "elo_diff", "toss_won_by_bat", "toss_field",
]
INN2_TREE = [
    "runs_left", "balls_left", "wickets_left", "rrr", "crr_minus_rrr",
    "runs_per_wicket_left", "target_vs_par", "runs_vs_par_pace", "crr_vs_par_rr",
    "recent_rr_30", "venue_chase_win_rate", "elo_diff",
]

ROLLING_VAL_YEARS = (2022, 2023, 2024)


def fit_step5_model(
    train_df: pd.DataFrame,
    half_life_years: float | None = 12.0,
    w_lr1: float = 0.6,
    w_lr2: float = 0.85,
) -> DualInningsWinModel:
    t1 = train_df[train_df["innings"] == 1]
    t2 = train_df[train_df["innings"] == 2]

    w1 = compute_recency_weights(t1["season"], half_life_years)
    w2 = compute_recency_weights(t2["season"], half_life_years)

    lr1 = Pipeline([("scaler", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t1[INN1_ALL], t1["batting_team_won"], clf__sample_weight=w1
    )
    lr2 = Pipeline([("scaler", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t2[INN2_ALL], t2["batting_team_won"], clf__sample_weight=w2
    )

    hgb_kw = dict(
        learning_rate=0.03,
        max_iter=200,
        max_depth=3,
        min_samples_leaf=2500,
        l2_regularization=100.0,
        max_features=0.7,
        early_stopping=False,
        random_state=42,
    )
    hgb1 = HistGradientBoostingClassifier(**hgb_kw).fit(
        t1[INN1_TREE], t1["batting_team_won"], sample_weight=w1
    )
    hgb2 = HistGradientBoostingClassifier(**hgb_kw).fit(
        t2[INN2_TREE], t2["batting_team_won"], sample_weight=w2
    )

    inn1_model = LogitBlendClassifier([(lr1, INN1_ALL, w_lr1), (hgb1, INN1_TREE, 1.0 - w_lr1)])
    inn2_model = LogitBlendClassifier([(lr2, INN2_ALL, w_lr2), (hgb2, INN2_TREE, 1.0 - w_lr2)])

    return DualInningsWinModel(
        model_inn1=inn1_model,
        model_inn2=inn2_model,
        cols_inn1=INN1_ALL,
        cols_inn2=INN2_ALL,
        metadata={
            "model_type": "step5_logit_blend",
            "half_life_years": half_life_years,
            "w_lr1": w_lr1,
            "w_lr2": w_lr2,
        },
    )


def select_config_rolling_cv(df: pd.DataFrame) -> tuple[float | None, float, float]:
    """Compare candidate configs across 2022, 2023, 2024 rolling folds (no Test leakage)."""
    candidates = [
        ("Unweighted Blend (0.7 / 0.9)", None, 0.7, 0.9),
        ("Gentle 12y Blend (0.6 / 0.85)", 12.0, 0.6, 0.85),
        ("Gentle 12y Blend (0.7 / 0.9)", 12.0, 0.7, 0.9),
        ("Moderate 8y Blend (0.6 / 0.85)", 8.0, 0.6, 0.85),
    ]
    print("Rolling Time-Series CV (Val years: 2022, 2023, 2024):")
    best_cfg = (12.0, 0.6, 0.85)
    best_ll = float("inf")

    for label, hl, w1, w2 in candidates:
        yr_losses = []
        for vy in ROLLING_VAL_YEARS:
            m = fit_step5_model(df[df["season"] < vy], half_life_years=hl, w_lr1=w1, w_lr2=w2)
            va = df[df["season"] == vy]
            p = m.predict_proba(va)[:, 1]
            yr_losses.append(compute_metrics(va["batting_team_won"].to_numpy(), p)["log_loss"])
        mean_ll = float(np.mean(yr_losses))
        print(f"  {label:<32} | mean={mean_ll:.4f} | per-year={[round(x, 4) for x in yr_losses]}")
        if mean_ll < best_ll:
            best_ll = mean_ll
            best_cfg = (hl, w1, w2)

    print(f"Selected config -> half_life={best_cfg[0]}, w_lr1={best_cfg[1]}, w_lr2={best_cfg[2]}")
    return best_cfg


def run_cricket_sanity_checks(model: DualInningsWinModel) -> None:
    """Verify extreme endgames and monotonicity on hypothetical KKR vs DC states."""
    def prob(**kw) -> float:
        return float(model.predict_proba(featurize_scenario(**kw))[0, 1])

    easy_win = prob(
        innings=2, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals",
        balls_bowled=114, runs=189, wickets=1, target=190, venue="Eden Gardens, Kolkata",
    )
    impossible = prob(
        innings=2, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals",
        balls_bowled=114, runs=130, wickets=8, target=190, venue="Eden Gardens, Kolkata",
    )

    i1_weak = prob(innings=1, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals", balls_bowled=50, runs=60, wickets=5, venue="Eden Gardens, Kolkata")
    i1_mid = prob(innings=1, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals", balls_bowled=50, runs=85, wickets=2, venue="Eden Gardens, Kolkata")
    i1_strong = prob(innings=1, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals", balls_bowled=50, runs=105, wickets=1, venue="Eden Gardens, Kolkata")

    i2_weak = prob(innings=2, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals", balls_bowled=50, runs=60, wickets=5, target=195, venue="Eden Gardens, Kolkata")
    i2_mid = prob(innings=2, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals", balls_bowled=50, runs=85, wickets=2, target=195, venue="Eden Gardens, Kolkata")
    i2_strong = prob(innings=2, batting_team="Kolkata Knight Riders", bowling_team="Delhi Capitals", balls_bowled=50, runs=105, wickets=1, target=195, venue="Eden Gardens, Kolkata")

    checks = {
        f"1 run off 6 balls (9 wkts left) >= 95%  [{easy_win:.1%}]": easy_win >= 0.95,
        f"60 runs off 6 balls (2 wkts left) <= 5% [{impossible:.1%}]": impossible <= 0.05,
        f"Inn1 monotonic at 50b (60/5 < 85/2 < 105/1) [{i1_weak:.1%} < {i1_mid:.1%} < {i1_strong:.1%}]": i1_weak < i1_mid < i1_strong,
        f"Inn2 monotonic at 50b chasing 195 (60/5 < 85/2 < 105/1) [{i2_weak:.1%} < {i2_mid:.1%} < {i2_strong:.1%}]": i2_weak < i2_mid < i2_strong,
    }
    print("\n=== Cricket Sanity Checks ===")
    for desc, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {desc}")
    if not all(checks.values()):
        raise AssertionError("One or more cricket sanity checks failed!")


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    train_df, val_df, test_df = split_by_season(df)

    hl, w1, w2 = select_config_rolling_cv(df)

    # Benchmark fairly on Train (2008-2023) -> Test (2025-2026) vs Step 4 baseline
    model = fit_step5_model(train_df, half_life_years=hl, w_lr1=w1, w_lr2=w2)
    baseline = joblib.load(BASELINE_MODEL_PATH)

    for split_name, sdf in [("Validation (2024)", val_df), ("Test (2025-2026)", test_df)]:
        base_p = baseline.predict_proba(sdf)[:, 1]
        new_p = model.predict_proba(sdf)[:, 1]
        b_df = evaluate_by_innings(sdf, base_p).add_prefix("base_")
        n_df = evaluate_by_innings(sdf, new_p).add_prefix("new_")
        comp = pd.concat([
            b_df[["base_log_loss", "base_brier", "base_roc_auc"]],
            n_df[["new_log_loss", "new_brier", "new_roc_auc"]],
        ], axis=1)
        comp["delta_log_loss"] = comp["new_log_loss"] - comp["base_log_loss"]
        print(f"\n=== Baseline vs Step 5 on {split_name} (negative delta_log_loss = better) ===")
        print(comp.round(4).to_string())

    test_prob = model.predict_proba(test_df)[:, 1]
    print("\n=== Test (2025-2026) Phase Breakdown ===")
    print(evaluate_by_phase(test_df, test_prob).round(4).to_string(index=False))

    cal_df, ece = calibration_table(test_df["batting_team_won"].to_numpy(), test_prob, n_bins=10)
    print(f"\n=== Test Calibration (ECE = {ece:.4f}) ===")
    print(cal_df.to_string(index=False))

    # Permutation importance on Test (2025-2026) for Innings 1 HGB
    t1_te = test_df[test_df["innings"] == 1]
    hgb1 = model.model_inn1.components[1][0]
    perm = permutation_importance(
        hgb1, t1_te[INN1_TREE], t1_te["batting_team_won"],
        scoring="neg_log_loss", n_repeats=5, random_state=42, n_jobs=-1,
    )
    imp = pd.Series(perm.importances_mean, index=INN1_TREE).sort_values(ascending=False)
    print("\n=== Innings 1 HGB Top Features (Permutation Log-Loss Importance on Test 2025-2026) ===")
    for feat, val in imp.head(8).items():
        print(f"  {feat:<26} {val:+.5f}")

    run_cricket_sanity_checks(model)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved Step 5 model -> {MODEL_PATH.relative_to(MODEL_PATH.parents[2])}")


if __name__ == "__main__":
    main()
