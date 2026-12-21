"""FastAPI backend serving the IPL Win Predictor model and match context.

Run from the project root:
    uvicorn src.api:app --reload --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from src.predict import load_predictor, predict_win_probability

ACTIVE_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]


class PredictRequest(BaseModel):
    innings: Literal[1, 2]
    batting_team: str = Field(..., min_length=2)
    bowling_team: str = Field(..., min_length=2)
    balls_bowled: int = Field(..., ge=0, le=120)
    runs: int = Field(..., ge=0, le=400)
    wickets: int = Field(..., ge=0, le=10)
    target: int | None = Field(default=None, ge=1, le=450)
    venue: str | None = None
    toss_winner: str | None = None
    toss_decision: Literal["bat", "field"] | None = None
    recent_runs_30: float | None = Field(default=None, ge=0, le=200)
    recent_wickets_30: float | None = Field(default=None, ge=0, le=10)

    @model_validator(mode="after")
    def check_consistency(self) -> "PredictRequest":
        if self.innings == 2 and self.target is None:
            raise ValueError("target is required when innings is 2")
        if self.recent_runs_30 is not None and self.recent_runs_30 > self.runs:
            raise ValueError("recent_runs_30 cannot exceed runs")
        if self.recent_wickets_30 is not None and self.recent_wickets_30 > self.wickets:
            raise ValueError("recent_wickets_30 cannot exceed wickets")
        return self


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm up model & context on startup
    load_predictor()
    yield


app = FastAPI(
    title="IPL Win Predictor API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    model, context = load_predictor()
    return {
        "status": "ok",
        "model": model.metadata,
        "last_match_date": context.get("last_date"),
    }


@app.get("/api/metadata")
def metadata() -> dict:
    model, context = load_predictor()
    all_teams = sorted(context["team_elo"].keys())
    inactive_teams = [t for t in all_teams if t not in ACTIVE_TEAMS]

    venues_sorted = [
        {"name": name, **stats}
        for name, stats in sorted(
            context["venue_stats"].items(),
            key=lambda kv: (-kv[1]["matches"], kv[0]),
        )
    ]

    return {
        "active_teams": ACTIVE_TEAMS,
        "historical_teams": inactive_teams,
        "era_par": context["era_par"],
        "last_date": context["last_date"],
        "team_elo": context["team_elo"],
        "venues": venues_sorted,
        "model": model.metadata,
    }


def _compute_sensitivity(req: PredictRequest) -> dict:
    """Compute how win probability changes with +/- runs and +/- wickets at this ball."""
    base_kwargs = dict(
        innings=req.innings,
        batting_team=req.batting_team,
        bowling_team=req.bowling_team,
        balls_bowled=req.balls_bowled,
        wickets=req.wickets,
        target=req.target,
        venue=req.venue,
        toss_winner=req.toss_winner,
        toss_decision=req.toss_decision,
    )

    score_curve = []
    for delta in (-20, -10, 0, 10, 20):
        r = max(0, req.runs + delta)
        p = predict_win_probability(runs=r, **base_kwargs)["batting_win_prob"]
        score_curve.append({"delta_runs": delta, "runs": r, "batting_win_prob": p})

    wicket_curve = []
    for w in range(0, 10):
        p = predict_win_probability(
            innings=req.innings,
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            balls_bowled=req.balls_bowled,
            runs=req.runs,
            wickets=w,
            target=req.target,
            venue=req.venue,
            toss_winner=req.toss_winner,
            toss_decision=req.toss_decision,
        )["batting_win_prob"]
        wicket_curve.append({"wickets": w, "batting_win_prob": p})

    return {"by_runs": score_curve, "by_wickets": wicket_curve}


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    try:
        result = predict_win_probability(
            innings=req.innings,
            batting_team=req.batting_team,
            bowling_team=req.bowling_team,
            balls_bowled=req.balls_bowled,
            runs=req.runs,
            wickets=req.wickets,
            target=req.target,
            venue=req.venue,
            toss_winner=req.toss_winner,
            toss_decision=req.toss_decision,
            recent_runs_30=req.recent_runs_30,
            recent_wickets_30=req.recent_wickets_30,
        )
        result["sensitivity"] = _compute_sensitivity(req)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
