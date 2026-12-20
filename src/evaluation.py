"""Shared splitting, recency-weighting, and evaluation utilities (Steps 4 & 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS


def split_by_season(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split features strictly by season so no match ever crosses splits."""
    train = df[df["season"].isin(TRAIN_SEASONS)].reset_index(drop=True)
    val = df[df["season"].isin(VAL_SEASONS)].reset_index(drop=True)
    test = df[df["season"].isin(TEST_SEASONS)].reset_index(drop=True)

    # Guard against accidental match overlap
    m_tr, m_va, m_te = set(train["match_id"]), set(val["match_id"]), set(test["match_id"])
    assert m_tr.isdisjoint(m_va) and m_tr.isdisjoint(m_te) and m_va.isdisjoint(m_te), (
        "Match ID overlap detected across splits!"
    )
    return train, val, test


def compute_recency_weights(seasons: pd.Series | np.ndarray, half_life_years: float | None) -> np.ndarray:
    """Compute exponential recency weights normalized to mean 1.0.

    If `half_life_years` is None or <= 0, returns uniform weights (all 1.0).
    Normalizing to mean 1.0 preserves the effective sample size N so regularization
    strength stays directly comparable between weighted and unweighted runs.
    """
    s = np.asarray(seasons, dtype=np.float64)
    if half_life_years is None or half_life_years <= 0:
        return np.ones(len(s), dtype=np.float64)

    age = s.max() - s
    w = 0.5 ** (age / float(half_life_years))
    return w / w.mean()


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Probability-first evaluation metrics (Log-Loss & Brier before Accuracy)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return {
        "rows": int(len(y_true)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, (y_prob >= 0.5).astype(int))),
    }


def evaluate_by_innings(df: pd.DataFrame, y_prob: np.ndarray) -> pd.DataFrame:
    """Return metrics table broken down by Innings 1, Innings 2, and Combined."""
    rows = []
    for label, mask in [
        ("Innings 1", (df["innings"] == 1).to_numpy()),
        ("Innings 2", (df["innings"] == 2).to_numpy()),
        ("Combined", np.ones(len(df), dtype=bool)),
    ]:
        m = compute_metrics(df.loc[mask, "batting_team_won"].to_numpy(), y_prob[mask])
        rows.append({"segment": label, **m})
    return pd.DataFrame(rows).set_index("segment")


def evaluate_by_phase(df: pd.DataFrame, y_prob: np.ndarray) -> pd.DataFrame:
    """Return metrics across T20 match phases: Powerplay, Middle, Death."""
    balls = df["balls_bowled"].to_numpy()
    phases = [
        ("Powerplay (1-36)", (balls >= 1) & (balls <= 36)),
        ("Middle (37-90)", (balls >= 37) & (balls <= 90)),
        ("Death (91-120+)", balls >= 91),
    ]
    rows = []
    for inn in (1, 2):
        inn_mask = (df["innings"] == inn).to_numpy()
        for phase_name, p_mask in phases:
            mask = inn_mask & p_mask
            if not mask.any():
                continue
            m = compute_metrics(df.loc[mask, "batting_team_won"].to_numpy(), y_prob[mask])
            rows.append({"innings": inn, "phase": phase_name, **m})
    return pd.DataFrame(rows)


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Bin predictions into deciles and return (table, ECE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1], right=True), 0, n_bins - 1)

    rows = []
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        mean_p = float(y_prob[mask].mean())
        actual = float(y_true[mask].mean())
        cnt = int(mask.sum())
        ece += (cnt / n) * abs(mean_p - actual)
        rows.append({
            "bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}",
            "count": cnt,
            "pred_mean": round(mean_p, 4),
            "actual_win_rate": round(actual, 4),
            "gap": round(mean_p - actual, 4),
        })
    return pd.DataFrame(rows), float(ece)
