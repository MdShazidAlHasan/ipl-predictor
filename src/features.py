"""Step 3: leak-free feature engineering for both 1st and 2nd innings.

Turns the raw snapshots in `data/processed/ball_by_ball.parquet` into model-ready
features in `data/processed/features.parquet`, plus `data/processed/latest_context.json`
(team Elo ratings, era par, and venue biases after the final match, for Step 6 inference).

Run from the project root:
    python -m src.features

Design principles
-----------------
1. **Strict past-only history:** Era par, venue biases, and team Elo ratings for a match
   are recorded *before* that match is played and updated *after* all matches on that
   date finish (so double-headers cannot leak across each other).
2. **Era-aware venue stats:** Venue scoring bias is tracked as `(inn1_runs - era_par)`
   rather than raw runs, so a stadium's scoring offset stays calibrated across eras.
3. **Train / inference parity:** `featurize_scenario()` builds the exact same feature
   columns for a hypothetical mid-match state (e.g., 50 balls bowled, KKR vs DC).
"""
from __future__ import annotations

import json
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from src.config import (
    BALL_BY_BALL_PATH,
    CONTEXT_PATH,
    DEFAULT_PAR,
    ELO_K,
    ELO_SEASON_REGRESSION,
    ELO_START,
    ERA_WINDOW,
    FEATURES_PATH,
    MAX_WICKETS,
    PROCESSED_DIR,
    RECENT_BALLS,
    RRR_CAP,
    TOTAL_BALLS,
    VENUE_PRIOR_MATCHES,
    canon_team,
    canon_venue,
)

# Feature column lists shared with Step 4 (baseline), Step 5 (models), and Step 6 (predict).
COMMON_NUM_FEATURES = [
    "innings",
    "balls_bowled",
    "balls_left",
    "progress",
    "runs",
    "wickets",
    "wickets_left",
    "crr",
    "recent_runs_30",
    "recent_wickets_30",
    "recent_rr_30",
    "era_par",
    "venue_expected_par",
    "venue_chase_win_rate",
    "runs_vs_par_pace",
    "crr_vs_par_rr",
    "bat_elo",
    "bowl_elo",
    "elo_diff",
    "toss_won_by_bat",
    "toss_field",
]

SECOND_INNINGS_EXTRA_FEATURES = [
    "target",
    "runs_left",
    "rrr",
    "crr_minus_rrr",
    "target_vs_par",
    "runs_per_wicket_left",
]

ALL_NUM_FEATURES = COMMON_NUM_FEATURES + SECOND_INNINGS_EXTRA_FEATURES
CAT_FEATURES = ["batting_team", "bowling_team", "venue"]
META_COLS = ["match_id", "date", "season", "delivery_no", "is_legal", "batting_team_won"]


# --------------------------------------------------------------------------- pre-match historical state
def _elo_expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))


def compute_prematch_context(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute strictly past-only match context (era par, venue biases, Elo) in date order.

    Returns
    -------
    match_ctx : DataFrame indexed by `match_id` with pre-match features for each match.
    latest_context : dict containing post-dataset Elo, era_par, and venue stats for inference.
    """
    # One summary row per match (take last row of each innings to get final scores and winner).
    last_inn = df.groupby(["match_id", "innings"], sort=False).tail(1)
    inn1 = last_inn[last_inn["innings"] == 1].set_index("match_id")
    inn2 = last_inn[last_inn["innings"] == 2].set_index("match_id")

    matches = pd.DataFrame({
        "date": inn1["date"],
        "season": inn1["season"],
        "venue": inn1["venue"].astype(str),
        "bat_first": inn1["batting_team"].astype(str),
        "bat_second": inn2["batting_team"].astype(str),
        "inn1_runs": inn1["runs"].astype(float),
        "chaser_won": inn2["batting_team_won"].astype(float),
        "bat_first_won": inn1["batting_team_won"].astype(float),
    }).sort_values(["date", "bat_first"], kind="mergesort")

    # Historical state trackers
    elo: dict[str, float] = defaultdict(lambda: ELO_START)
    recent_inn1_totals: deque[float] = deque(maxlen=ERA_WINDOW)
    venue_par_diff_sum: dict[str, float] = defaultdict(float)
    venue_chase_wins: dict[str, float] = defaultdict(float)
    venue_matches: dict[str, int] = defaultdict(int)

    current_season: int | None = None
    ctx_rows: list[dict] = []

    # Process date-by-date so double-headers on the same day never leak into each other.
    for _, day_df in matches.groupby("date", sort=False):
        season = int(day_df["season"].iloc[0])
        if current_season is not None and season != current_season:
            for team in list(elo.keys()):
                elo[team] = ELO_START + (1.0 - ELO_SEASON_REGRESSION) * (elo[team] - ELO_START)
        current_season = season

        era_par = float(np.mean(recent_inn1_totals)) if recent_inn1_totals else DEFAULT_PAR

        # 1) Snapshot PRE-MATCH features for every match on this date
        for match_id, row in day_df.iterrows():
            v = row["venue"]
            n_v = venue_matches[v]
            # Shrink venue par offset and chase win rate toward neutral (0 offset, 0.50 chase rate)
            v_offset = venue_par_diff_sum[v] / (n_v + VENUE_PRIOR_MATCHES)
            v_chase_rate = (venue_chase_wins[v] + VENUE_PRIOR_MATCHES * 0.5) / (n_v + VENUE_PRIOR_MATCHES)

            ctx_rows.append({
                "match_id": match_id,
                "era_par": era_par,
                "venue_expected_par": era_par + v_offset,
                "venue_chase_win_rate": v_chase_rate,
                "pre_bat_first_elo": elo[row["bat_first"]],
                "pre_bat_second_elo": elo[row["bat_second"]],
            })

        # 2) Update trackers AFTER all matches on this date finish
        for _, row in day_df.iterrows():
            v = row["venue"]
            t1, t2 = row["bat_first"], row["bat_second"]
            s1 = row["bat_first_won"]

            # Venue & era updates
            recent_inn1_totals.append(row["inn1_runs"])
            venue_par_diff_sum[v] += row["inn1_runs"] - era_par
            venue_chase_wins[v] += row["chaser_won"]
            venue_matches[v] += 1

            # Elo update
            e1 = _elo_expected(elo[t1], elo[t2])
            delta = ELO_K * (s1 - e1)
            elo[t1] += delta
            elo[t2] -= delta

    match_ctx = pd.DataFrame(ctx_rows).set_index("match_id")

    # Export post-dataset context so Step 6 can score new scenarios with up-to-date priors
    final_era_par = float(np.mean(recent_inn1_totals)) if recent_inn1_totals else DEFAULT_PAR
    venue_stats = {}
    for v, n_v in venue_matches.items():
        v_offset = venue_par_diff_sum[v] / (n_v + VENUE_PRIOR_MATCHES)
        v_chase = (venue_chase_wins[v] + VENUE_PRIOR_MATCHES * 0.5) / (n_v + VENUE_PRIOR_MATCHES)
        venue_stats[v] = {
            "matches": int(n_v),
            "par_offset": round(v_offset, 3),
            "chase_win_rate": round(v_chase, 4),
        }

    latest_context = {
        "last_date": str(matches["date"].max().date()),
        "last_season": int(current_season) if current_season is not None else 0,
        "era_par": round(final_era_par, 3),
        "team_elo": {t: round(r, 2) for t, r in sorted(elo.items())},
        "venue_stats": dict(sorted(venue_stats.items())),
    }
    return match_ctx, latest_context


# --------------------------------------------------------------------------- recent momentum
def add_recent_form(df: pd.DataFrame, window: int = RECENT_BALLS) -> pd.DataFrame:
    """Add runs and wickets over the last `window` legal balls within each innings."""
    n = len(df)
    recent_runs = np.zeros(n, dtype=np.float64)
    recent_wkts = np.zeros(n, dtype=np.float64)

    balls_arr = df["balls_bowled"].to_numpy()
    runs_arr = df["runs"].to_numpy()
    wkts_arr = df["wickets"].to_numpy()

    # Group boundaries on pre-sorted (match_id, innings)
    group_id = df["match_id"].ne(df["match_id"].shift()) | df["innings"].ne(df["innings"].shift())
    starts = np.flatnonzero(group_id.to_numpy())
    ends = np.append(starts[1:], n)

    for start, end in zip(starts, ends):
        b_slice = balls_arr[start:end]
        r_slice = runs_arr[start:end]
        w_slice = wkts_arr[start:end]

        max_b = int(b_slice[-1])
        runs_at_b = np.zeros(max_b + 1, dtype=np.float64)
        wkts_at_b = np.zeros(max_b + 1, dtype=np.float64)
        # Assigning forward overwrites with the LAST delivery at each legal ball count b
        runs_at_b[b_slice] = r_slice
        wkts_at_b[b_slice] = w_slice
        runs_at_b[0] = 0.0
        wkts_at_b[0] = 0.0

        lookback = np.maximum(0, b_slice - window)
        recent_runs[start:end] = r_slice - runs_at_b[lookback]
        recent_wkts[start:end] = w_slice - wkts_at_b[lookback]

    df["recent_runs_30"] = recent_runs
    df["recent_wickets_30"] = recent_wkts
    eff_balls = np.minimum(balls_arr, window)
    df["recent_rr_30"] = np.where(eff_balls > 0, recent_runs * 6.0 / np.maximum(eff_balls, 1), 0.0)
    return df


# --------------------------------------------------------------------------- shared state math
def _add_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute in-match rates and par-relative features identically for batch and scenario."""
    balls_bowled = df["balls_bowled"].astype(np.float64)
    balls_left = df["balls_left"].astype(np.float64)
    runs = df["runs"].astype(np.float64)
    wickets = df["wickets"].astype(np.float64)

    df["progress"] = np.clip(balls_bowled / TOTAL_BALLS, 0.0, 1.0)
    df["wickets_left"] = np.clip(MAX_WICKETS - wickets, 0, MAX_WICKETS)
    df["crr"] = np.where(balls_bowled > 0, runs * 6.0 / np.maximum(balls_bowled, 1.0), 0.0)

    # Par-pace comparison (works in BOTH 1st and 2nd innings)
    par = df["venue_expected_par"].astype(np.float64)
    df["runs_vs_par_pace"] = runs - par * df["progress"]
    df["crr_vs_par_rr"] = df["crr"] - (par / 20.0)

    # Elo difference from the batting team's perspective
    df["elo_diff"] = df["bat_elo"] - df["bowl_elo"]

    # Toss perspective relative to current batting team
    df["toss_won_by_bat"] = (df["toss_winner"].astype(str) == df["batting_team"].astype(str)).astype(np.int8)
    df["toss_field"] = (df["toss_decision"].astype(str) == "field").astype(np.int8)

    # 2nd-innings-only features (remain NaN in 1st innings)
    is_inn2 = df["innings"] == 2
    target = df["target"].astype(np.float64)

    runs_left = np.where(is_inn2, np.maximum(target - runs, 0.0), np.nan)
    rrr = np.where(
        ~is_inn2,
        np.nan,
        np.where(
            balls_left > 0,
            np.minimum(runs_left * 6.0 / np.maximum(balls_left, 1.0), RRR_CAP),
            np.where(runs_left == 0, 0.0, RRR_CAP),
        ),
    )

    df["target"] = np.where(is_inn2, target, np.nan)
    df["runs_left"] = runs_left
    df["rrr"] = rrr
    df["crr_minus_rrr"] = np.where(is_inn2, df["crr"] - rrr, np.nan)
    df["target_vs_par"] = np.where(is_inn2, target - par, np.nan)
    df["runs_per_wicket_left"] = np.where(is_inn2, runs_left / (df["wickets_left"] + 1.0), np.nan)
    return df


# --------------------------------------------------------------------------- batch pipeline
def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Transform `ball_by_ball` DataFrame into the complete feature DataFrame."""
    df = df.sort_values(["date", "match_id", "innings", "delivery_no"]).reset_index(drop=True)

    match_ctx, latest_context = compute_prematch_context(df)
    df = df.join(match_ctx, on="match_id")

    # Map pre-match Elo onto batting_team / bowling_team depending on innings
    df["bat_elo"] = np.where(df["innings"] == 1, df["pre_bat_first_elo"], df["pre_bat_second_elo"])
    df["bowl_elo"] = np.where(df["innings"] == 1, df["pre_bat_second_elo"], df["pre_bat_first_elo"])
    df = df.drop(columns=["pre_bat_first_elo", "pre_bat_second_elo"])

    df = add_recent_form(df, window=RECENT_BALLS)
    df = _add_state_features(df)

    keep_cols = META_COLS + CAT_FEATURES + ALL_NUM_FEATURES
    return df[keep_cols].copy(), latest_context


# --------------------------------------------------------------------------- single-scenario featurizer (Step 6)
def featurize_scenario(
    *,
    innings: int,
    batting_team: str,
    bowling_team: str,
    balls_bowled: int,
    runs: int,
    wickets: int,
    target: int | None = None,
    venue: str | None = None,
    toss_winner: str | None = None,
    toss_decision: str | None = None,
    recent_runs_30: float | None = None,
    recent_wickets_30: float | None = None,
    context: dict | None = None,
) -> pd.DataFrame:
    """Create a 1-row feature DataFrame for a hypothetical match state.

    Matches the exact column names and calculations used during training.
    """
    if innings not in (1, 2):
        raise ValueError(f"innings must be 1 or 2, got {innings}")
    if innings == 2 and target is None:
        raise ValueError("target is required for 2nd innings scenarios")
    if not (0 <= wickets <= MAX_WICKETS):
        raise ValueError(f"wickets must be between 0 and {MAX_WICKETS}, got {wickets}")
    if not (0 <= balls_bowled <= TOTAL_BALLS):
        raise ValueError(f"balls_bowled must be between 0 and {TOTAL_BALLS}, got {balls_bowled}")

    if context is None:
        with open(CONTEXT_PATH, encoding="utf-8") as f:
            context = json.load(f)

    bat = canon_team(batting_team)
    bowl = canon_team(bowling_team)
    ven = canon_venue(venue) if venue else "Unknown"

    era_par = float(context.get("era_par", DEFAULT_PAR))
    v_info = context.get("venue_stats", {}).get(ven, {})
    v_expected_par = era_par + float(v_info.get("par_offset", 0.0))
    v_chase_rate = float(v_info.get("chase_win_rate", 0.5))

    team_elo = context.get("team_elo", {})
    bat_elo = float(team_elo.get(bat, ELO_START))
    bowl_elo = float(team_elo.get(bowl, ELO_START))

    eff_balls = min(balls_bowled, RECENT_BALLS)
    if recent_runs_30 is None:
        # Assume steady scoring at current run rate if recent-5-over runs are not given
        recent_runs = float(runs) * (eff_balls / balls_bowled) if balls_bowled > 0 else 0.0
    else:
        recent_runs = float(recent_runs_30)

    if recent_wickets_30 is None:
        recent_wkts = float(wickets) * (eff_balls / balls_bowled) if balls_bowled > 0 else 0.0
    else:
        recent_wkts = float(recent_wickets_30)

    recent_rr = (recent_runs * 6.0 / eff_balls) if eff_balls > 0 else 0.0

    row = pd.DataFrame([{
        "innings": innings,
        "batting_team": bat,
        "bowling_team": bowl,
        "venue": ven,
        "toss_winner": canon_team(toss_winner) if toss_winner else "",
        "toss_decision": toss_decision or "",
        "balls_bowled": balls_bowled,
        "balls_left": max(TOTAL_BALLS - balls_bowled, 0),
        "runs": runs,
        "wickets": wickets,
        "target": float(target) if target is not None else np.nan,
        "recent_runs_30": recent_runs,
        "recent_wickets_30": recent_wkts,
        "recent_rr_30": recent_rr,
        "era_par": era_par,
        "venue_expected_par": v_expected_par,
        "venue_chase_win_rate": v_chase_rate,
        "bat_elo": bat_elo,
        "bowl_elo": bowl_elo,
    }])
    row = _add_state_features(row)
    return row[CAT_FEATURES + ALL_NUM_FEATURES]


# --------------------------------------------------------------------------- validation
def validate_features(df: pd.DataFrame) -> None:
    inn1 = df[df["innings"] == 1]
    inn2 = df[df["innings"] == 2]

    checks = {
        "no NaNs in common features or categories":
            df[CAT_FEATURES + COMMON_NUM_FEATURES].notna().all().all(),
        "2nd-innings features NaN in 1st innings":
            inn1[SECOND_INNINGS_EXTRA_FEATURES].isna().all().all(),
        "2nd-innings features non-NaN in 2nd innings":
            inn2[SECOND_INNINGS_EXTRA_FEATURES].notna().all().all(),
        "no infinite values":
            np.isfinite(df[ALL_NUM_FEATURES].fillna(0.0).to_numpy()).all(),
        "recent_runs_30 <= runs":
            (df["recent_runs_30"] <= df["runs"]).all(),
        "recent_wickets_30 <= wickets":
            (df["recent_wickets_30"] <= df["wickets"]).all(),
        "rrr bounded within [0, RRR_CAP]":
            inn2["rrr"].between(0.0, RRR_CAP).all(),
        "pre-match context constant within a match":
            df.groupby("match_id")[["era_par", "venue_expected_par", "venue_chase_win_rate"]].nunique().eq(1).all().all(),
        "first match uses DEFAULT_PAR (no future leak)":
            np.isclose(df.iloc[0]["era_par"], DEFAULT_PAR),
        "first match starts both teams at ELO_START":
            np.isclose(df.iloc[0]["bat_elo"], ELO_START) and np.isclose(df.iloc[0]["bowl_elo"], ELO_START),
    }

    width = max(map(len, checks))
    print("\nFeature Validation")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}")
    failed = [n for n, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Feature validation failed: {failed}")


def main() -> None:
    raw_df = pd.read_parquet(BALL_BY_BALL_PATH)
    feat_df, latest_context = build_features(raw_df)
    validate_features(feat_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feat_df.to_parquet(FEATURES_PATH, index=False)
    with open(CONTEXT_PATH, "w", encoding="utf-8") as f:
        json.dump(latest_context, f, indent=2)

    print(f"\nSaved features -> {FEATURES_PATH.relative_to(FEATURES_PATH.parents[2])}  ({len(feat_df):,} rows x {feat_df.shape[1]} cols)")
    print(f"Saved context  -> {CONTEXT_PATH.relative_to(CONTEXT_PATH.parents[2])}")
    print(f"\nLatest era_par: {latest_context['era_par']}  (as of {latest_context['last_date']})")
    print("Top 5 current Elo ratings:")
    for team, rating in sorted(latest_context["team_elo"].items(), key=lambda x: -x[1])[:5]:
        print(f"  {team:<30} {rating:.1f}")


if __name__ == "__main__":
    main()
