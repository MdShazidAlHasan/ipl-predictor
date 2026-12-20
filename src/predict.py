"""Step 6: Reusable prediction helper and CLI for hypothetical IPL match scenarios.

Run from the project root:
    python -m src.predict --innings 2 --bat KKR --bowl DC --balls 50 --runs 85 --wickets 2 --target 195
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import joblib

from src.config import CONTEXT_PATH, MAX_WICKETS, MODEL_PATH, TOTAL_BALLS, canon_team, canon_venue
from src.features import featurize_scenario

TEAM_ALIASES = {
    "csk": "Chennai Super Kings",
    "chennai": "Chennai Super Kings",
    "dc": "Delhi Capitals",
    "dd": "Delhi Capitals",
    "delhi": "Delhi Capitals",
    "gt": "Gujarat Titans",
    "gujarat": "Gujarat Titans",
    "kkr": "Kolkata Knight Riders",
    "kolkata": "Kolkata Knight Riders",
    "lsg": "Lucknow Super Giants",
    "lucknow": "Lucknow Super Giants",
    "mi": "Mumbai Indians",
    "mumbai": "Mumbai Indians",
    "pbks": "Punjab Kings",
    "kxip": "Punjab Kings",
    "punjab": "Punjab Kings",
    "rr": "Rajasthan Royals",
    "rajasthan": "Rajasthan Royals",
    "rcb": "Royal Challengers Bengaluru",
    "bengaluru": "Royal Challengers Bengaluru",
    "bangalore": "Royal Challengers Bengaluru",
    "srh": "Sunrisers Hyderabad",
    "hyderabad": "Sunrisers Hyderabad",
    "sunrisers": "Sunrisers Hyderabad",
}


def resolve_team(name: str) -> str:
    cleaned = name.strip()
    if cleaned.lower() in TEAM_ALIASES:
        return TEAM_ALIASES[cleaned.lower()]
    return canon_team(cleaned)


@lru_cache(maxsize=1)
def load_predictor():
    model = joblib.load(MODEL_PATH)
    with open(CONTEXT_PATH, encoding="utf-8") as f:
        context = json.load(f)
    return model, context


def predict_win_probability(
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
) -> dict:
    """Predict calibrated win probabilities for any live or hypothetical IPL match state."""
    bat = resolve_team(batting_team)
    bowl = resolve_team(bowling_team)
    if bat == bowl:
        raise ValueError(f"batting_team and bowling_team must be different (both resolved to '{bat}')")
    if runs < 0:
        raise ValueError("runs cannot be negative")
    if recent_runs_30 is not None and recent_runs_30 > runs:
        raise ValueError("recent_runs_30 cannot exceed total runs")
    if recent_wickets_30 is not None and recent_wickets_30 > wickets:
        raise ValueError("recent_wickets_30 cannot exceed total wickets")

    model, context = load_predictor()
    toss_win_resolved = resolve_team(toss_winner) if toss_winner else None
    ven = canon_venue(venue) if venue else None

    feat_row = featurize_scenario(
        innings=innings,
        batting_team=bat,
        bowling_team=bowl,
        balls_bowled=balls_bowled,
        runs=runs,
        wickets=wickets,
        target=target,
        venue=ven,
        toss_winner=toss_win_resolved,
        toss_decision=toss_decision,
        recent_runs_30=recent_runs_30,
        recent_wickets_30=recent_wickets_30,
        context=context,
    )

    # Handle already-decided 2nd innings match states explicitly
    settled_reason = None
    if innings == 2 and target is not None:
        if runs >= target:
            p_bat = 1.0
            settled_reason = "target_reached"
        elif wickets >= MAX_WICKETS or balls_bowled >= TOTAL_BALLS:
            p_bat = 0.5 if runs == target - 1 else 0.0
            settled_reason = "innings_complete"
        else:
            p_bat = float(model.predict_proba(feat_row)[0, 1])
    else:
        p_bat = float(model.predict_proba(feat_row)[0, 1])

    r = feat_row.iloc[0]
    return {
        "innings": innings,
        "batting_team": bat,
        "bowling_team": bowl,
        "venue": str(r["venue"]),
        "balls_bowled": balls_bowled,
        "balls_left": int(r["balls_left"]),
        "runs": runs,
        "wickets": wickets,
        "wickets_left": int(r["wickets_left"]),
        "target": int(target) if target is not None else None,
        "batting_win_prob": round(p_bat, 4),
        "bowling_win_prob": round(1.0 - p_bat, 4),
        "settled_reason": settled_reason,
        "stats": {
            "crr": round(float(r["crr"]), 2),
            "rrr": round(float(r["rrr"]), 2) if innings == 2 else None,
            "runs_left": int(r["runs_left"]) if innings == 2 else None,
            "venue_expected_par": round(float(r["venue_expected_par"]), 1),
            "runs_vs_par_pace": round(float(r["runs_vs_par_pace"]), 1),
            "bat_elo": round(float(r["bat_elo"]), 1),
            "bowl_elo": round(float(r["bowl_elo"]), 1),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict IPL win probability for a match scenario.")
    parser.add_argument("--innings", type=int, choices=[1, 2], required=True)
    parser.add_argument("--bat", required=True, help="Batting team (e.g. KKR or Kolkata Knight Riders)")
    parser.add_argument("--bowl", required=True, help="Bowling team (e.g. DC or Delhi Capitals)")
    parser.add_argument("--balls", type=int, required=True, help="Legal balls bowled (0-120)")
    parser.add_argument("--runs", type=int, required=True, help="Current score")
    parser.add_argument("--wickets", type=int, required=True, help="Wickets fallen (0-10)")
    parser.add_argument("--target", type=int, default=None, help="Target score (required for 2nd innings)")
    parser.add_argument("--venue", default=None, help="Stadium name (optional)")
    args = parser.parse_args()

    res = predict_win_probability(
        innings=args.innings,
        batting_team=args.bat,
        bowling_team=args.bowl,
        balls_bowled=args.balls,
        runs=args.runs,
        wickets=args.wickets,
        target=args.target,
        venue=args.venue,
    )
    print(f"\n{res['batting_team']} vs {res['bowling_team']} ({res['venue']}, Innings {res['innings']})")
    print(f"State: {res['runs']}/{res['wickets']} after {res['balls_bowled']} balls (CRR {res['stats']['crr']})")
    if res["innings"] == 2:
        print(f"Target: {res['target']} | Need {res['stats']['runs_left']} off {res['balls_left']} balls (RRR {res['stats']['rrr']})")
    print(f"Win Probability -> {res['batting_team']}: {res['batting_win_prob']:.1%} | {res['bowling_team']}: {res['bowling_win_prob']:.1%}")


if __name__ == "__main__":
    main()
