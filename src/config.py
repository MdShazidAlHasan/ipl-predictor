"""Shared project settings and the Cleaning Rules v1 decided in Step 1 (notebooks/01_eda.ipynb).

Every script and notebook imports from here, so a rule only ever lives in one place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "ipl_json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
BALL_BY_BALL_PATH = PROCESSED_DIR / "ball_by_ball.parquet"
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
CONTEXT_PATH = PROCESSED_DIR / "latest_context.json"   # team/venue/era state after the last match (for predictions)
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logreg.joblib"
MODEL_PATH = MODELS_DIR / "win_predictor.joblib"

# ---------------------------------------------------------------- match format
TOTAL_BALLS = 120          # 20 overs x 6 legal balls
MAX_WICKETS = 10

# ---------------------------------------------------------------- delivery rules
# A delivery is a LEGAL ball unless it is a wide or a no-ball.
NON_LEGAL_EXTRAS = frozenset({"wides", "noballs"})
# Every dismissal counts as a wicket except "retired hurt" (batter is not out and may return).
NON_DISMISSAL_KINDS = frozenset({"retired hurt"})

# ---------------------------------------------------------------- name normalisation
# Same franchise renamed over time -> current name.
# Deccan Chargers and Sunrisers Hyderabad are deliberately kept separate (different franchises).
TEAM_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# Same ground, different spelling or renamed.
VENUE_MAP = {
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Subrata Roy Sahara Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chennai",
}

# ---------------------------------------------------------------- feature settings (Step 3)
RECENT_BALLS = 30            # "recent form" window = last 5 overs
RRR_CAP = 36.0               # cap required run rate (6 sixes an over) so it never explodes near the end
ERA_WINDOW = 60              # era par = average 1st-innings total of the previous 60 matches
DEFAULT_PAR = 160.0          # fallback par before any history exists (first matches of 2008)
VENUE_PRIOR_MATCHES = 10     # shrink venue effect toward 0 until a ground has ~10 matches of history
ELO_START = 1500.0
ELO_K = 20.0                 # how fast Elo ratings move after each match
ELO_SEASON_REGRESSION = 0.25 # pull ratings 25% back to 1500 between seasons (squads change every year)

# ---------------------------------------------------------------- time-based split & recency weights (Step 4)
TRAIN_SEASONS = tuple(range(2008, 2024))   # 2008-2023
VAL_SEASONS = (2024,)
TEST_SEASONS = (2025, 2026)
RECENCY_HALF_LIFE_YEARS = 5.0  # training weight halves every 5 seasons back from 2023


def canon_team(name: str) -> str:
    return TEAM_MAP.get(name, name)


def canon_venue(name: str) -> str:
    return VENUE_MAP.get(name, name)
