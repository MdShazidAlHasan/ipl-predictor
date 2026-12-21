# IPL Win Probability Predictor

A ball-by-ball **Indian Premier League (IPL) win probability engine** for **both 1st and 2nd innings**, built end-to-end from raw Cricsheet JSON match logs (2008–2026) through leak-free feature engineering, temporal validation, and a **FastAPI + Next.js** web interface.

Given any mid-match state—for example, *50 legal balls bowled, 85/2 at Eden Gardens, Kolkata Knight Riders vs Delhi Capitals*—the model outputs calibrated win probabilities for both teams along with run/wicket sensitivity curves.

---

## Key Highlights & Results

- **Dataset:** 1,243 raw Cricsheet JSON (v1.3.0) IPL matches → **1,185 clean matches** (**285,001 delivery snapshots**, 274,303 legal balls) after filtering no-results, Super Over ties, D/L, and rain-shortened games.
- **Zero-Leakage History:** Team Elo ratings, rolling 60-match era par scores (`era_par`), and shrinkage-smoothed venue scoring/chase biases are computed strictly from matches played *before* each match date.
- **Era-Invariant Hybrid Model (`DualInningsWinModel`):**
  - **Innings 1:** Log-odds (`logit`) blend of **25% L2-Regularized Logistic Regression** + **75% Match-Balanced Monotonic `HistGradientBoostingClassifier`**
  - **Innings 2:** Log-odds blend of **50% L2-Regularized Logistic Regression** + **50% Match-Balanced Monotonic `HistGradientBoostingClassifier`**
  - Deployed model (`models/win_predictor.joblib`) is refitted on **all 1,185 matches (2008–2026)** after validating on a **per-season 70/15/15 match split** (`0.5283` Log-Loss vs `0.5391` LogReg-only, `0.0287` calibration ECE; `0.4984` Log-Loss / `0.8212` AUC on 2023–2026 Impact Player matches).
- **Time-Forward Test Performance (trained 2008–2023, tested on unseen 2025–2026):**
  - **Combined Log-Loss:** `0.5169` (vs `0.5191` baseline, `0.6952` prior-only)
  - **Brier Score:** `0.1754` | **ROC-AUC:** `0.8159` | **Calibration ECE:** `0.0282`

For a full technical breakdown of all 6 steps and why each algorithm was chosen, see [docs/IPL_Win_Predictor_Guide.pdf](docs/IPL_Win_Predictor_Guide.pdf).

---

## Project Structure

```text
ipl-predictor/
├── docs/
│   ├── IPL_Win_Predictor_Guide.pdf          # Technical walkthrough & benchmark report
│   ├── IPL_Win_Predictor_Presentation.pdf   # 11-slide widescreen presentation (PDF)
│   └── IPL_Win_Predictor_Presentation.pptx  # 11-slide editable PowerPoint deck
├── data/
│   └── processed/
│       └── latest_context.json       # Post-2026 Elo, era_par, and venue priors for inference
├── models/
│   ├── baseline_logreg.joblib        # Step 4 Logistic Regression baseline
│   └── win_predictor.joblib          # Step 5 final calibrated hybrid ensemble
├── notebooks/
│   └── 01_eda.ipynb                  # Step 1 data audit & Cleaning Rules v1
├── src/
│   ├── config.py                     # Shared paths, team/venue maps, season splits, constants
│   ├── build_dataset.py              # Step 2 raw JSON -> ball_by_ball.parquet
│   ├── features.py                   # Step 3 leak-free features & featurize_scenario()
│   ├── evaluation.py                 # Time-split, recency weights, Log-Loss/Brier/AUC/ECE
│   ├── model_utils.py                # DualInningsWinModel & LogitBlendClassifier
│   ├── train_baseline.py             # Step 4 baseline training & recency sweep
│   ├── train_model.py                # Step 5 time-forward rolling-CV ensemble benchmark
│   ├── train_production.py           # Per-season 70/15/15 monotonic hybrid + 100% 2008-2026 refit
│   ├── predict.py                    # Step 6 reusable predictor & CLI
│   └── api.py                        # Step 6 FastAPI backend
├── frontend/                         # Step 6 Next.js 16 + Tailwind CSS v4 web UI
└── requirements.txt
```

> **Note:** Pre-trained models (`models/*.joblib`) and `data/processed/latest_context.json` are included in the repository, so you can run predictions and the web app right away without downloading the raw JSON dataset.

---

## Quick Start (Run Predictions & Web UI)

### Prerequisites
- **Python 3.12** (tested with Python `3.12.10` and `scikit-learn==1.10.0`)
- **Node.js 20+** and **npm** (for the Next.js frontend)

### 1. Clone & Set Up Python Environment

```bash
git clone https://github.com/MdShazidAlHasan/ipl-predictor.git
cd ipl-predictor

python -m venv .venv
```

Activate the virtual environment and install dependencies:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### 2. Run a Prediction from the CLI

```bash
# 2nd innings chase: KKR 85/2 after 50 balls chasing 195 vs DC at Eden Gardens
python -m src.predict --innings 2 --bat KKR --bowl DC --balls 50 --runs 85 --wickets 2 --target 195 --venue "Eden Gardens, Kolkata"

# 1st innings: KKR 85/2 after 50 balls setting a target vs DC
python -m src.predict --innings 1 --bat KKR --bowl DC --balls 50 --runs 85 --wickets 2 --venue "Eden Gardens, Kolkata"
```

Team shorthand aliases (`KKR`, `DC`, `CSK`, `MI`, `RCB`, `SRH`, `RR`, `PBKS`, `GT`, `LSG`) and legacy names (e.g., `Delhi Daredevils`, `Kings XI Punjab`) are resolved automatically.

### 3. Run the FastAPI + Next.js Web App

Open **two terminals** from the project root:

**Terminal 1 — Start the FastAPI backend (port `8000`):**
```bash
uvicorn src.api:app --reload --port 8000
```
API docs are available at `http://127.0.0.1:8000/docs`.

**Terminal 2 — Start the Next.js frontend (port `3000`):**
```bash
cd frontend
npm install
npm run dev
```

Open **`http://localhost:3000`** in your browser. Next.js automatically proxies `/api/*` requests to `http://127.0.0.1:8000/api/*` (configurable via `BACKEND_URL`).

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Model metadata and latest historical context date |
| `GET` | `/api/metadata` | Active & historical teams, 36 canonical venues with par scores, `era_par`, and team Elo ratings |
| `POST` | `/api/predict` | Returns win probabilities, CRR/RRR/par pace stats, and ±20 run / 0–9 wicket sensitivity curves |

Example `POST /api/predict` payload:

```json
{
  "innings": 2,
  "batting_team": "Kolkata Knight Riders",
  "bowling_team": "Delhi Capitals",
  "balls_bowled": 50,
  "runs": 85,
  "wickets": 2,
  "target": 195,
  "venue": "Eden Gardens, Kolkata"
}
```

Optional fields: `toss_winner`, `toss_decision` (`"bat"` | `"field"`), `recent_runs_30`, `recent_wickets_30`.

---

## Rebuilding & Retraining from Scratch (Optional)

Raw Cricsheet JSON files and large intermediate `.parquet` files are excluded from Git. To reproduce the entire 6-step pipeline locally:

1. Download the IPL JSON archive from [Cricsheet](https://cricsheet.org/downloads/ipl_json.zip) and extract the `.json` files into `data/ipl_json/`.
2. Run the pipeline stages in order:
   ```bash
   python -m src.build_dataset    # Step 2: JSON -> data/processed/ball_by_ball.parquet
   python -m src.features         # Step 3: -> data/processed/features.parquet & latest_context.json
   python -m src.train_baseline   # Step 4: -> models/baseline_logreg.joblib
   python -m src.train_model      # Step 5: -> time-forward benchmark model
   python -m src.train_production # Production: -> per-season monotonic hybrid + 100% refit -> models/win_predictor.joblib
   ```
3. Explore or audit the raw data interactively in `notebooks/01_eda.ipynb`.
