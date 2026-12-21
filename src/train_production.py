"""Production training pipeline using a per-season match split + 100% refit for the website.

Improvements over `src/train_model.py`:
1. **Per-season match split (`split_per_season`):** Holds out 15% of matches from EVERY
   season (2008-2026) for Validation and 15% for Test (chronological within each season,
   grouped by `match_id`), so modern 2024-2026 matches are included in training and
   evaluation covers every era.
2. **Match-balanced sample weighting:** Weights each innings row by `1 / balls_in_innings`
   (normalized to mean 1.0) so long 120-ball innings do not outweigh short chases.
3. **Monotonic era-invariant GBDT + Logit Blend:** Applies domain monotonic constraints
   to `HistGradientBoostingClassifier` (e.g. more runs left / higher RRR can never
   increase chase win probability) and blends in log-odds space with L2-regularized
   Logistic Regression.
4. **Full 2008-2026 refit for deployment:** After evaluating on the held-out Test split
   and passing cricket sanity checks, refits the exact winning configuration on all
   1,185 clean matches (2008-2026) and saves it to `models/win_predictor.joblib` for
   the FastAPI + Next.js website.

Run from the project root:
    python -m src.train_production
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES_PATH, MODEL_PATH, MODELS_DIR
from src.evaluation import (
    calibration_table,
    compute_metrics,
    evaluate_by_innings,
    evaluate_by_phase,
    split_per_season,
)
from src.features import COMMON_NUM_FEATURES, SECOND_INNINGS_EXTRA_FEATURES, featurize_scenario
from src.model_utils import DualInningsWinModel, LogitBlendClassifier, make_logreg

INN1_ALL = [f for f in COMMON_NUM_FEATURES if f != "innings"]
INN2_ALL = [f for f in COMMON_NUM_FEATURES + SECOND_INNINGS_EXTRA_FEATURES if f != "innings"]

# Strictly era-invariant / non-identifying features for tree models
INN1_TREE = [
    "balls_left", "wickets_left", "runs_vs_par_pace", "crr_vs_par_rr",
    "recent_rr_30", "recent_wickets_30", "venue_chase_win_rate",
    "elo_diff", "toss_won_by_bat", "toss_field",
]
INN2_TREE = [
    "runs_left", "balls_left", "wickets_left", "rrr", "crr_minus_rrr",
    "runs_per_wicket_left", "target_vs_par", "runs_vs_par_pace", "crr_vs_par_rr",
    "recent_rr_30", "recent_wickets_30", "venue_chase_win_rate", "elo_diff",
]

# Domain monotonic constraints (+1 non-decreasing, -1 non-increasing, 0 unconstrained)
MONO_INN1 = {"runs_vs_par_pace": 1, "wickets_left": 1, "elo_diff": 1}
MONO_INN2 = {"runs_left": -1, "rrr": -1, "crr_minus_rrr": 1, "wickets_left": 1, "elo_diff": 1}


def match_balanced_weights(df: pd.DataFrame) -> np.ndarray:
    """Give every match equal total weight within an innings, normalized to mean 1.0."""
    counts = df.groupby("match_id")["match_id"].transform("count").to_numpy(dtype=np.float64)
    w = 1.0 / np.maximum(counts, 1.0)
    return w / w.mean()


def fit_production_model(
    train_df: pd.DataFrame,
    *,
    inn1_iters: int = 110,
    inn2_iters: int = 250,
    w_lr1: float = 0.30,
    w_lr2: float = 0.50,
    trained_on_label: str = "per_season_train",
) -> DualInningsWinModel:
    t1 = train_df[train_df["innings"] == 1]
    t2 = train_df[train_df["innings"] == 2]

    w1 = match_balanced_weights(t1)
    w2 = match_balanced_weights(t2)

    lr1 = Pipeline([("scaler", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t1[INN1_ALL], t1["batting_team_won"], clf__sample_weight=w1
    )
    lr2 = Pipeline([("scaler", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t2[INN2_ALL], t2["batting_team_won"], clf__sample_weight=w2
    )

    c1_cst = [MONO_INN1.get(c, 0) for c in INN1_TREE]
    c2_cst = [MONO_INN2.get(c, 0) for c in INN2_TREE]

    common_hgb = dict(
        learning_rate=0.03,
        max_depth=3,
        min_samples_leaf=2500,
        l2_regularization=100.0,
        max_features=0.7,
        early_stopping=False,
        random_state=42,
    )
    hgb1 = HistGradientBoostingClassifier(**common_hgb, max_iter=inn1_iters, monotonic_cst=c1_cst).fit(
        t1[INN1_TREE], t1["batting_team_won"], sample_weight=w1
    )
    hgb2 = HistGradientBoostingClassifier(**common_hgb, max_iter=inn2_iters, monotonic_cst=c2_cst).fit(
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
            "model_type": "production_monotonic_logit_blend",
            "trained_on": trained_on_label,
            "matches": int(train_df["match_id"].nunique()),
            "rows": int(len(train_df)),
            "inn1": f"{w_lr1:.2f} LogReg + {1 - w_lr1:.2f} MonotonicHGB(iter={inn1_iters})",
            "inn2": f"{w_lr2:.2f} LogReg + {1 - w_lr2:.2f} MonotonicHGB(iter={inn2_iters})",
            "weighting": "match_balanced",
        },
    )


def select_best_params(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple[int, int, float, float]:
    """Tune iteration counts and blend weights per innings on the per-season Validation split."""
    v1 = val_df[val_df["innings"] == 1]
    v2 = val_df[val_df["innings"] == 2]
    y1_va = v1["batting_team_won"].to_numpy()
    y2_va = v2["batting_team_won"].to_numpy()

    t1 = train_df[train_df["innings"] == 1]
    t2 = train_df[train_df["innings"] == 2]
    w1, w2 = match_balanced_weights(t1), match_balanced_weights(t2)

    lr1 = Pipeline([("scaler", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t1[INN1_ALL], t1["batting_team_won"], clf__sample_weight=w1
    )
    lr2 = Pipeline([("scaler", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t2[INN2_ALL], t2["batting_team_won"], clf__sample_weight=w2
    )
    lp1 = lr1.predict_proba(v1[INN1_ALL])[:, 1]
    lp2 = lr2.predict_proba(v2[INN2_ALL])[:, 1]

    best_i1 = (110, 0.30, float("inf"))
    for it in (90, 110, 140):
        h1 = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=it, max_depth=3, min_samples_leaf=2500,
            l2_regularization=100.0, max_features=0.7,
            monotonic_cst=[MONO_INN1.get(c, 0) for c in INN1_TREE], random_state=42,
        ).fit(t1[INN1_TREE], t1["batting_team_won"], sample_weight=w1)
        hp1 = h1.predict_proba(v1[INN1_TREE])[:, 1]
        for w_lr in (0.25, 0.35, 0.50):
            blend = LogitBlendClassifier([(lr1, INN1_ALL, w_lr), (h1, INN1_TREE, 1.0 - w_lr)])
            ll = compute_metrics(y1_va, blend.predict_proba(v1)[:, 1])["log_loss"]
            if ll < best_i1[2]:
                best_i1 = (it, w_lr, ll)

    best_i2 = (250, 0.50, float("inf"))
    for it in (200, 250, 300):
        h2 = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=it, max_depth=3, min_samples_leaf=2500,
            l2_regularization=100.0, max_features=0.7,
            monotonic_cst=[MONO_INN2.get(c, 0) for c in INN2_TREE], random_state=42,
        ).fit(t2[INN2_TREE], t2["batting_team_won"], sample_weight=w2)
        for w_lr in (0.35, 0.50, 0.65):
            blend = LogitBlendClassifier([(lr2, INN2_ALL, w_lr), (h2, INN2_TREE, 1.0 - w_lr)])
            ll = compute_metrics(y2_va, blend.predict_proba(v2)[:, 1])["log_loss"]
            if ll < best_i2[2]:
                best_i2 = (it, w_lr, ll)

    print(
        f"Validation selection -> Inn1: iter={best_i1[0]}, w_lr={best_i1[1]} (val_ll={best_i1[2]:.4f}) | "
        f"Inn2: iter={best_i2[0]}, w_lr={best_i2[1]} (val_ll={best_i2[2]:.4f})"
    )
    return best_i1[0], best_i2[0], best_i1[1], best_i2[1]


def run_cricket_sanity_checks(model: DualInningsWinModel, label: str = "Model") -> None:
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
    print(f"\n=== Cricket Sanity Checks ({label}) ===")
    for desc, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {desc}")
    if not all(checks.values()):
        raise AssertionError(f"Cricket sanity checks failed for {label}!")


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    train_df, val_df, test_df = split_per_season(df, val_frac=0.15, test_frac=0.15, mode="chronological")

    print(
        f"Per-season 70/15/15 split -> "
        f"Train: {train_df['match_id'].nunique()} matches ({len(train_df):,} rows) | "
        f"Val: {val_df['match_id'].nunique()} matches ({len(val_df):,} rows) | "
        f"Test: {test_df['match_id'].nunique()} matches ({len(test_df):,} rows)"
    )

    it1, it2, w_lr1, w_lr2 = select_best_params(train_df, val_df)
    eval_model = fit_production_model(
        train_df, inn1_iters=it1, inn2_iters=it2, w_lr1=w_lr1, w_lr2=w_lr2,
        trained_on_label="per_season_train_70pct",
    )

    # Evaluate cleanly on the untouched 15% per-season Test split
    test_prob = eval_model.predict_proba(test_df)[:, 1]
    print("\n=== Unseen Per-Season Test (2008-2026) Metrics ===")
    print(evaluate_by_innings(test_df, test_prob).round(4).to_string())

    # Compare against LogReg-only on the same split
    t1_tr, t2_tr = train_df[train_df["innings"] == 1], train_df[train_df["innings"] == 2]
    lr1_only = Pipeline([("sc", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t1_tr[INN1_ALL], t1_tr["batting_team_won"], clf__sample_weight=match_balanced_weights(t1_tr)
    )
    lr2_only = Pipeline([("sc", StandardScaler()), ("clf", make_logreg(alpha=20.0))]).fit(
        t2_tr[INN2_ALL], t2_tr["batting_team_won"], clf__sample_weight=match_balanced_weights(t2_tr)
    )
    lr_te_p = np.empty(len(test_df))
    m1_te, m2_te = (test_df["innings"] == 1).to_numpy(), (test_df["innings"] == 2).to_numpy()
    lr_te_p[m1_te] = lr1_only.predict_proba(test_df.loc[m1_te, INN1_ALL])[:, 1]
    lr_te_p[m2_te] = lr2_only.predict_proba(test_df.loc[m2_te, INN2_ALL])[:, 1]
    lr_m = compute_metrics(test_df["batting_team_won"].to_numpy(), lr_te_p)
    hy_m = compute_metrics(test_df["batting_team_won"].to_numpy(), test_prob)
    print(
        f"\nTest comparison -> LogReg-only: log_loss={lr_m['log_loss']:.4f}, auc={lr_m['roc_auc']:.4f} | "
        f"Monotonic Hybrid: log_loss={hy_m['log_loss']:.4f}, auc={hy_m['roc_auc']:.4f} "
        f"(delta={hy_m['log_loss'] - lr_m['log_loss']:+.4f})"
    )

    recent_mask = (test_df["season"] >= 2023).to_numpy()
    rec_m = compute_metrics(test_df.loc[recent_mask, "batting_team_won"].to_numpy(), test_prob[recent_mask])
    print(
        f"Impact Player Era (2023-2026) subset of Test ({test_df.loc[recent_mask, 'match_id'].nunique()} matches): "
        f"log_loss={rec_m['log_loss']:.4f}, brier={rec_m['brier']:.4f}, auc={rec_m['roc_auc']:.4f}, acc={rec_m['accuracy']:.4f}"
    )

    print("\n=== Unseen Per-Season Test Phase Breakdown ===")
    print(evaluate_by_phase(test_df, test_prob).round(4).to_string(index=False))

    cal_df, ece = calibration_table(test_df["batting_team_won"].to_numpy(), test_prob, n_bins=10)
    print(f"\n=== Unseen Per-Season Test Calibration (ECE = {ece:.4f}) ===")
    print(cal_df.to_string(index=False))

    run_cricket_sanity_checks(eval_model, label="70%-split eval model")

    # Refit the winning architecture on 100% of clean matches (2008-2026) for live deployment
    full_model = fit_production_model(
        df, inn1_iters=it1, inn2_iters=it2, w_lr1=w_lr1, w_lr2=w_lr2,
        trained_on_label="all_seasons_2008_2026",
    )
    run_cricket_sanity_checks(full_model, label="100% full-data production model")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_model, MODEL_PATH)
    print(f"\nSaved production model ({full_model.metadata['matches']} matches, 2008-2026) -> {MODEL_PATH.relative_to(MODEL_PATH.parents[2])}")


if __name__ == "__main__":
    main()
