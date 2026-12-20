"""Step 2: build the ball-by-ball "match state" dataset.

Turns the raw Cricsheet JSON files into ONE ROW PER DELIVERY for BOTH innings.
Each row is a snapshot of the match *after* that delivery, plus the final result as the label.

    run from the project root:
        python -m src.build_dataset

Output: data/processed/ball_by_ball.parquet

Row design
----------
* Every delivery gets a row (including wides / no-balls), but `balls_bowled` only counts
  LEGAL balls. That way, a match that ends on a wide (e.g. a winning wide in a chase)
  still gets its final state, and the ball count stays correct.
* Only RAW state is stored here (score, wickets, legal balls, target, context).
  Derived features (run rates, runs needed, recent form, ...) are Step 3's job, so
  this file stays a single source of truth.
* Label `batting_team_won` = 1 if the team batting in that row won the match.
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from src.config import (
    BALL_BY_BALL_PATH,
    MAX_WICKETS,
    NON_DISMISSAL_KINDS,
    NON_LEGAL_EXTRAS,
    PROCESSED_DIR,
    RAW_DIR,
    TOTAL_BALLS,
    canon_team,
    canon_venue,
)


# --------------------------------------------------------------------------- delivery helpers
def is_legal(ball: dict) -> bool:
    """Wides and no-balls do not count as one of the 120 balls."""
    return not any(k in NON_LEGAL_EXTRAS for k in ball.get("extras", {}))


def wickets_on_ball(ball: dict) -> int:
    """Number of dismissals on this delivery (a ball can rarely have 2, e.g. run out + retired)."""
    return sum(1 for w in ball.get("wickets", []) if w["kind"] not in NON_DISMISSAL_KINDS)


def regular_innings(match: dict) -> list[dict]:
    """Drop super-over innings; keep the normal 1st and 2nd innings."""
    return [inn for inn in match["innings"] if not inn.get("super_over", False)]


# --------------------------------------------------------------------------- match filter
def clean_check(match: dict) -> str:
    """Apply Cleaning Rules v1. Returns 'ok' or the reason the match is dropped."""
    info = match["info"]
    outcome = info.get("outcome", {})

    if "winner" not in outcome:
        return "tie" if outcome.get("result") == "tie" else "no result"
    if "method" in outcome:
        return "D/L"
    if info.get("overs", 20) != 20 or info.get("balls_per_over", 6) != 6:
        return "non-standard format"

    reg = regular_innings(match)
    if len(reg) < 2:
        return "incomplete innings"
    if reg[1].get("target", {}).get("overs") != 20:
        return "shortened match"
    return "ok"


# --------------------------------------------------------------------------- row builder
def match_context(match_id: str, info: dict) -> dict:
    """Pre-match information that is known before the first ball (safe to use as features)."""
    toss = info.get("toss", {})
    return {
        "match_id": match_id,
        "date": pd.Timestamp(info["dates"][0]),
        "season": pd.Timestamp(info["dates"][0]).year,   # season = year of match date
        "venue": canon_venue(info["venue"]),
        "toss_winner": canon_team(toss.get("winner", "")),
        "toss_decision": toss.get("decision"),
    }


def innings_rows(ctx: dict, teams: list[str], inn: dict, innings_no: int,
                 target: int | None, winner: str) -> list[dict]:
    batting = canon_team(inn["team"])
    bowling = next(t for t in teams if t != batting)
    won = int(winner == batting)

    runs = wickets = balls = 0
    rows = []
    for over in inn.get("overs", []):
        for ball in over["deliveries"]:
            legal = is_legal(ball)
            ball_runs = ball["runs"]["total"]
            ball_wkts = wickets_on_ball(ball)

            runs += ball_runs
            wickets += ball_wkts
            balls += legal

            rows.append({
                **ctx,
                "innings": innings_no,
                "batting_team": batting,
                "bowling_team": bowling,
                "delivery_no": len(rows) + 1,            # every delivery, incl. extras
                "is_legal": legal,
                "ball_runs": ball_runs,                  # runs off THIS delivery
                "ball_wickets": ball_wkts,               # wickets on THIS delivery
                "balls_bowled": balls,                   # cumulative LEGAL balls
                "balls_left": max(TOTAL_BALLS - balls, 0),  # clipped: umpires sometimes bowl 7-ball overs
                "runs": runs,                            # cumulative score
                "wickets": wickets,                      # cumulative wickets
                "target": target,                        # None in 1st innings
                "batting_team_won": won,                 # LABEL
            })
    return rows


def build_match_rows(match_id: str, match: dict) -> list[dict]:
    info = match["info"]
    winner = canon_team(info["outcome"]["winner"])
    teams = [canon_team(t) for t in info["teams"]]
    ctx = match_context(match_id, info)
    inn1, inn2 = regular_innings(match)[:2]

    return (
        innings_rows(ctx, teams, inn1, 1, None, winner)
        + innings_rows(ctx, teams, inn2, 2, inn2["target"]["runs"], winner)
    )


# --------------------------------------------------------------------------- validation
def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the dataset breaks any cricket logic."""
    last = df.groupby(["match_id", "innings"]).tail(1).set_index(["match_id", "innings"])
    inn1 = last.xs(1, level="innings")
    inn2 = last.xs(2, level="innings")

    checks = {
        "no missing values in key columns":
            df.drop(columns="target").notna().all().all(),
        "target missing only in 1st innings":
            df.loc[df.innings == 1, "target"].isna().all() and df.loc[df.innings == 2, "target"].notna().all(),
        "every match has both innings":
            inn1.index.equals(inn2.index),
        "wickets never exceed 10":
            df["wickets"].le(MAX_WICKETS).all(),
        "balls_left never negative":
            df["balls_left"].ge(0).all(),
        "target = 1st-innings total + 1":
            (inn1["runs"] + 1 == inn2["target"]).all(),
        "exactly one team wins each match":
            (inn1["batting_team_won"] + inn2["batting_team_won"] == 1).all(),
        "chaser wins <=> chaser reached target":
            ((inn2["runs"] >= inn2["target"]) == inn2["batting_team_won"].astype(bool)).all(),
        "batting team != bowling team":
            (df["batting_team"] != df["bowling_team"]).all(),
        "label constant within an innings":
            df.groupby(["match_id", "innings"])["batting_team_won"].nunique().eq(1).all(),
    }
    width = max(map(len, checks))
    print("\nValidation")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<{width}}")
    failed = [n for n, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Validation failed: {failed}")


# --------------------------------------------------------------------------- main
def build() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("*.json"))
    drop_reasons: Counter[str] = Counter()
    all_rows: list[dict] = []

    for path in files:
        with open(path, encoding="utf-8") as f:
            match = json.load(f)
        reason = clean_check(match)
        if reason != "ok":
            drop_reasons[reason] += 1
            continue
        all_rows.extend(build_match_rows(path.stem, match))

    df = pd.DataFrame(all_rows)
    df["target"] = df["target"].astype("Int64")
    df["is_legal"] = df["is_legal"].astype(bool)
    for col in ["venue", "batting_team", "bowling_team", "toss_winner", "toss_decision"]:
        df[col] = df[col].astype("category")
    df = df.sort_values(["date", "match_id", "innings", "delivery_no"]).reset_index(drop=True)

    n_matches = df["match_id"].nunique()
    print(f"Files read      : {len(files)}")
    print(f"Matches kept    : {n_matches}")
    print(f"Matches dropped : {sum(drop_reasons.values())}  {dict(drop_reasons)}")
    print(f"Rows            : {len(df):,}  (legal balls: {df['is_legal'].sum():,})")
    return df


def main() -> None:
    df = build()
    validate(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(BALL_BY_BALL_PATH, index=False)
    print(f"\nSaved -> {BALL_BY_BALL_PATH.relative_to(BALL_BY_BALL_PATH.parents[2])}")

    print("\nRows per innings / label balance:")
    print(df.groupby("innings")["batting_team_won"].agg(rows="size", win_rate="mean").round(3))


if __name__ == "__main__":
    main()
