"""Model wrappers and custom feature transformers (shared across Steps 4, 5, and 6)."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


def make_logreg(alpha: float = 20.0, max_iter: int = 1000) -> LogisticRegression:
    """Create LogisticRegression compatible with both sklearn >=1.10 (`alpha`) and <1.10 (`C`)."""
    supports_alpha = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    reg_param = {"alpha": alpha} if supports_alpha else {"C": 1.0 / alpha}
    return LogisticRegression(**reg_param, max_iter=max_iter, solver="lbfgs")


def add_inn1_interactions(X: pd.DataFrame) -> np.ndarray:
    """Add smooth phase-scaled scoring & wicket-resource interactions for 1st innings."""
    progress = X["progress"].to_numpy()
    balls_left = X["balls_left"].to_numpy()
    wkts_left = X["wickets_left"].to_numpy()
    par_pace = X["runs_vs_par_pace"].to_numpy()
    extra = np.column_stack([
        par_pace * progress,
        par_pace / np.sqrt(balls_left + 12.0),
        wkts_left * np.sqrt(balls_left),
        (10.0 - wkts_left) * (1.0 - progress),
    ])
    return np.hstack([X.to_numpy(), extra])


def add_inn2_interactions(X: pd.DataFrame) -> np.ndarray:
    """Add DLS-style chase-resource and pressure interactions for 2nd innings."""
    balls_left = X["balls_left"].to_numpy()
    runs_left = X["runs_left"].to_numpy()
    wkts_left = X["wickets_left"].to_numpy()
    crr_rrr = X["crr_minus_rrr"].to_numpy()
    rrr = X["rrr"].to_numpy()
    par_pace = X["runs_vs_par_pace"].to_numpy()
    progress = X["progress"].to_numpy()
    resources = (balls_left / 120.0) * np.sqrt(wkts_left / 10.0)
    extra = np.column_stack([
        resources,
        runs_left - 190.0 * resources,
        crr_rrr * progress,
        rrr / np.sqrt(wkts_left + 1.0),
        par_pace * progress,
        np.log1p(runs_left) - np.log1p(balls_left),
    ])
    return np.hstack([X.to_numpy(), extra])


class LogitBlendClassifier:
    """Blends multiple fitted classifiers in log-odds (logit) space."""

    def __init__(self, components: list[tuple[object, list[str], float]]) -> None:
        # components: [(fitted_model, feature_cols, weight), ...] with weights summing to 1.0
        self.components = components

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        total_logit = np.zeros(len(df), dtype=np.float64)
        for model, cols, weight in self.components:
            p = np.clip(model.predict_proba(df[cols])[:, 1], 1e-6, 1.0 - 1e-6)
            total_logit += weight * logit(p)
        p_win = expit(total_logit)
        return np.column_stack([1.0 - p_win, p_win])


class DualInningsWinModel:
    """Combines separate Innings 1 and Innings 2 classifiers behind one predict_proba API."""

    def __init__(
        self,
        model_inn1,
        model_inn2,
        cols_inn1: list[str],
        cols_inn2: list[str],
        metadata: dict | None = None,
    ) -> None:
        self.model_inn1 = model_inn1
        self.model_inn2 = model_inn2
        self.cols_inn1 = cols_inn1
        self.cols_inn2 = cols_inn2
        self.metadata = metadata or {}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return (n_rows, 2) probabilities [P(loss), P(batting_team_wins)]."""
        n = len(df)
        p_win = np.empty(n, dtype=np.float64)

        mask1 = (df["innings"] == 1).to_numpy()
        mask2 = (df["innings"] == 2).to_numpy()
        if not (mask1 | mask2).all():
            raise ValueError("All rows must have innings == 1 or innings == 2")

        if mask1.any():
            p_win[mask1] = self.model_inn1.predict_proba(df.loc[mask1, self.cols_inn1])[:, 1]
        if mask2.any():
            p_win[mask2] = self.model_inn2.predict_proba(df.loc[mask2, self.cols_inn2])[:, 1]

        return np.column_stack([1.0 - p_win, p_win])
