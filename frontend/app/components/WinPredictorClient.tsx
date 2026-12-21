"use client";

import { useEffect, useRef, useState } from "react";
import {
  PRESETS,
  PresetScenario,
  formatOvers,
  getTeamStyle,
} from "@/app/lib/teams";

interface VenueItem {
  name: string;
  matches: number;
  par_offset: number;
  chase_win_rate: number;
}

interface MetadataResponse {
  active_teams: string[];
  historical_teams: string[];
  era_par: number;
  last_date: string;
  team_elo: Record<string, number>;
  venues: VenueItem[];
  model?: {
    model_type?: string;
    trained_on?: string;
    matches?: number;
  };
}

interface SensitivityRunsPoint {
  delta_runs: number;
  runs: number;
  batting_win_prob: number;
}

interface SensitivityWicketsPoint {
  wickets: number;
  batting_win_prob: number;
}

interface PredictResponse {
  innings: 1 | 2;
  batting_team: string;
  bowling_team: string;
  venue: string;
  balls_bowled: number;
  balls_left: number;
  runs: number;
  wickets: number;
  wickets_left: number;
  target: number | null;
  batting_win_prob: number;
  bowling_win_prob: number;
  settled_reason: string | null;
  stats: {
    crr: number;
    rrr: number | null;
    runs_left: number | null;
    venue_expected_par: number;
    runs_vs_par_pace: number;
    bat_elo: number;
    bowl_elo: number;
  };
  sensitivity: {
    by_runs: SensitivityRunsPoint[];
    by_wickets: SensitivityWicketsPoint[];
  };
}

export default function WinPredictorClient() {
  const [meta, setMeta] = useState<MetadataResponse | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);

  const [innings, setInnings] = useState<1 | 2>(2);
  const [battingTeam, setBattingTeam] = useState("Kolkata Knight Riders");
  const [bowlingTeam, setBowlingTeam] = useState("Delhi Capitals");
  const [venue, setVenue] = useState("Eden Gardens, Kolkata");
  const [ballsBowled, setBallsBowled] = useState(50);
  const [runs, setRuns] = useState(85);
  const [wickets, setWickets] = useState(2);
  const [target, setTarget] = useState(195);

  const [showAdvanced, setShowAdvanced] = useState(false);
  const [recentRuns, setRecentRuns] = useState<string>("");
  const [recentWickets, setRecentWickets] = useState<string>("");
  const [tossWinner, setTossWinner] = useState<string>("");
  const [tossDecision, setTossDecision] = useState<"" | "bat" | "field">("");

  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // Load metadata once on mount
  useEffect(() => {
    let active = true;
    fetch("/api/metadata")
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return (await res.json()) as MetadataResponse;
      })
      .then((data) => {
        if (!active) return;
        setMeta(data);
        setMetaError(null);
      })
      .catch(() => {
        if (!active) return;
        setMetaError(
          "Could not reach FastAPI backend at /api/metadata. Make sure uvicorn is running on port 8000."
        );
      });
    return () => {
      active = false;
    };
  }, []);

  // Debounced live prediction whenever scenario inputs change
  const sameTeamError =
    battingTeam === bowlingTeam
      ? "Batting and bowling teams must be different."
      : null;

  useEffect(() => {
    if (battingTeam === bowlingTeam) {
      return;
    }

    const timer = setTimeout(() => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      setLoading(true);
      setPredError(null);

      const payload: Record<string, unknown> = {
        innings,
        batting_team: battingTeam,
        bowling_team: bowlingTeam,
        balls_bowled: ballsBowled,
        runs,
        wickets,
        venue,
      };
      if (innings === 2) payload.target = target;
      if (recentRuns.trim() !== "") payload.recent_runs_30 = Number(recentRuns);
      if (recentWickets.trim() !== "")
        payload.recent_wickets_30 = Number(recentWickets);
      if (tossWinner) payload.toss_winner = tossWinner;
      if (tossDecision) payload.toss_decision = tossDecision;

      fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: ctrl.signal,
      })
        .then(async (res) => {
          const data = await res.json();
          if (!res.ok) {
            const msg =
              typeof data.detail === "string"
                ? data.detail
                : Array.isArray(data.detail)
                  ? data.detail.map((d: { msg: string }) => d.msg).join("; ")
                  : `HTTP ${res.status}`;
            throw new Error(msg);
          }
          return data as PredictResponse;
        })
        .then((data) => {
          setPrediction(data);
          setPredError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setPredError(err instanceof Error ? err.message : "Prediction failed");
        })
        .finally(() => setLoading(false));
    }, 100);

    return () => clearTimeout(timer);
  }, [
    innings,
    battingTeam,
    bowlingTeam,
    venue,
    ballsBowled,
    runs,
    wickets,
    target,
    recentRuns,
    recentWickets,
    tossWinner,
    tossDecision,
  ]);

  function applyPreset(p: PresetScenario) {
    setInnings(p.innings);
    setBattingTeam(p.batting_team);
    setBowlingTeam(p.bowling_team);
    setBallsBowled(p.balls_bowled);
    setRuns(p.runs);
    setWickets(p.wickets);
    setTarget(p.target);
    setVenue(p.venue);
    setRecentRuns("");
    setRecentWickets("");
  }

  function swapTeams() {
    setBattingTeam(bowlingTeam);
    setBowlingTeam(battingTeam);
  }

  const batStyle = getTeamStyle(battingTeam);
  const bowlStyle = getTeamStyle(bowlingTeam);
  const batPct = prediction ? Math.round(prediction.batting_win_prob * 1000) / 10 : 50;
  const bowlPct = prediction ? Math.round(prediction.bowling_win_prob * 1000) / 10 : 50;

  const allTeams = meta
    ? [...meta.active_teams, ...meta.historical_teams]
    : [
        "Kolkata Knight Riders",
        "Delhi Capitals",
        "Chennai Super Kings",
        "Mumbai Indians",
        "Royal Challengers Bengaluru",
        "Sunrisers Hyderabad",
        "Rajasthan Royals",
        "Punjab Kings",
        "Gujarat Titans",
        "Lucknow Super Giants",
      ];

  return (
    <div className="mx-auto w-full max-w-6xl px-4 py-8 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="mb-1.5 inline-flex items-center gap-2 rounded-full border border-amber-400/25 bg-amber-400/10 px-3 py-1 text-xs font-medium text-amber-300">
            <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
            IPL Win Probability Engine · Both Innings
          </div>
          <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Live Match Scenario Predictor
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Dial in any ball-by-ball state (e.g. 50 balls bowled, score, wickets) to compute calibrated win odds.
          </p>
        </div>

        {meta && (
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2 text-xs text-slate-300">
            <div>
              Era Par (2026):{" "}
              <span className="font-mono font-semibold text-amber-300">
                {meta.era_par.toFixed(1)}
              </span>
            </div>
            <div className="text-slate-500">
              {meta.model?.matches
                ? `${meta.model.matches.toLocaleString()} matches (2008–2026) · `
                : ""}
              through {meta.last_date}
            </div>
          </div>
        )}
      </header>

      {metaError && (
        <div className="mb-6 rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {metaError}
        </div>
      )}

      {/* Preset Chips */}
      <div className="mb-6 flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 mr-1">
          Presets:
        </span>
        {PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            onClick={() => applyPreset(preset)}
            className="cursor-pointer rounded-lg border border-slate-700/80 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:border-amber-400/50 hover:bg-slate-800 hover:text-amber-200"
          >
            {preset.label}
          </button>
        ))}
      </div>

      {/* Main 2-Column Layout */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Scenario Controls */}
        <section className="lg:col-span-5 rounded-2xl border border-slate-800 bg-slate-900/75 p-5 shadow-2xl backdrop-blur">
          <h2 className="mb-4 text-sm font-semibold uppercase tracking-wider text-slate-300">
            Match State
          </h2>

          {/* Innings Switcher */}
          <div className="mb-5 grid grid-cols-2 gap-2 rounded-xl bg-slate-950 p-1 border border-slate-800">
            {([1, 2] as const).map((inn) => (
              <button
                key={inn}
                type="button"
                onClick={() => setInnings(inn)}
                className={`cursor-pointer rounded-lg py-2 text-xs font-semibold transition ${
                  innings === inn
                    ? "bg-amber-400 text-slate-950 shadow"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {inn === 1 ? "1st Innings (Setting)" : "2nd Innings (Chasing)"}
              </button>
            ))}
          </div>

          {/* Teams */}
          <div className="mb-4 space-y-3">
            <div>
              <label className="mb-1 flex items-center justify-between text-xs font-medium text-slate-400">
                <span>Batting Team</span>
                {meta?.team_elo[battingTeam] && (
                  <span className="font-mono text-[11px] text-slate-500">
                    Elo {meta.team_elo[battingTeam].toFixed(0)}
                  </span>
                )}
              </label>
              <select
                value={battingTeam}
                onChange={(e) => setBattingTeam(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-white focus:border-amber-400 focus:outline-none"
              >
                {allTeams.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex justify-center">
              <button
                type="button"
                onClick={swapTeams}
                className="cursor-pointer inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-800/80 px-3 py-1 text-xs font-medium text-slate-300 transition hover:border-amber-400/50 hover:text-amber-200"
              >
                ⇅ Swap Batting / Bowling
              </button>
            </div>

            <div>
              <label className="mb-1 flex items-center justify-between text-xs font-medium text-slate-400">
                <span>Bowling Team</span>
                {meta?.team_elo[bowlingTeam] && (
                  <span className="font-mono text-[11px] text-slate-500">
                    Elo {meta.team_elo[bowlingTeam].toFixed(0)}
                  </span>
                )}
              </label>
              <select
                value={bowlingTeam}
                onChange={(e) => setBowlingTeam(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-white focus:border-amber-400 focus:outline-none"
              >
                {allTeams.map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Venue */}
          <div className="mb-5">
            <label className="mb-1 block text-xs font-medium text-slate-400">
              Venue
            </label>
            <select
              value={venue}
              onChange={(e) => setVenue(e.target.value)}
              className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-sm text-white focus:border-amber-400 focus:outline-none"
            >
              {meta ? (
                meta.venues.map((v) => (
                  <option key={v.name} value={v.name}>
                    {v.name} (Par {(meta.era_par + v.par_offset).toFixed(0)} · {v.matches}m)
                  </option>
                ))
              ) : (
                <option value={venue}>{venue}</option>
              )}
              <option value="Neutral / Other">Neutral / Unknown Venue</option>
            </select>
          </div>

          {/* Sliders + Numeric Inputs */}
          <div className="space-y-4 border-t border-slate-800 pt-4">
            {/* Balls Bowled */}
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">
                  Balls Bowled{" "}
                  <span className="font-mono text-amber-300">
                    ({formatOvers(ballsBowled)})
                  </span>
                </span>
                <input
                  type="number"
                  min={0}
                  max={120}
                  value={ballsBowled}
                  onChange={(e) =>
                    setBallsBowled(Math.max(0, Math.min(120, Number(e.target.value) || 0)))
                  }
                  className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-right font-mono text-sm text-white"
                />
              </div>
              <input
                type="range"
                min={0}
                max={120}
                value={ballsBowled}
                onChange={(e) => setBallsBowled(Number(e.target.value))}
                className="w-full cursor-pointer"
              />
            </div>

            {/* Current Score */}
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Current Runs</span>
                <input
                  type="number"
                  min={0}
                  max={350}
                  value={runs}
                  onChange={(e) =>
                    setRuns(Math.max(0, Math.min(350, Number(e.target.value) || 0)))
                  }
                  className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-right font-mono text-sm text-white"
                />
              </div>
              <input
                type="range"
                min={0}
                max={280}
                value={Math.min(runs, 280)}
                onChange={(e) => setRuns(Number(e.target.value))}
                className="w-full cursor-pointer"
              />
            </div>

            {/* Wickets */}
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="font-medium text-slate-300">Wickets Fallen</span>
                <input
                  type="number"
                  min={0}
                  max={10}
                  value={wickets}
                  onChange={(e) =>
                    setWickets(Math.max(0, Math.min(10, Number(e.target.value) || 0)))
                  }
                  className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-right font-mono text-sm text-white"
                />
              </div>
              <input
                type="range"
                min={0}
                max={10}
                value={wickets}
                onChange={(e) => setWickets(Number(e.target.value))}
                className="w-full cursor-pointer"
              />
            </div>

            {/* Target (2nd Innings) */}
            {innings === 2 && (
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-300">Target Score</span>
                  <input
                    type="number"
                    min={1}
                    max={350}
                    value={target}
                    onChange={(e) =>
                      setTarget(Math.max(1, Math.min(350, Number(e.target.value) || 1)))
                    }
                    className="w-20 rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-right font-mono text-sm text-white"
                  />
                </div>
                <input
                  type="range"
                  min={60}
                  max={280}
                  value={Math.min(Math.max(target, 60), 280)}
                  onChange={(e) => setTarget(Number(e.target.value))}
                  className="w-full cursor-pointer"
                />
              </div>
            )}
          </div>

          {/* Optional Momentum & Toss */}
          <div className="mt-5 border-t border-slate-800 pt-3">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="cursor-pointer flex w-full items-center justify-between text-xs font-medium text-slate-400 hover:text-slate-200"
            >
              <span>Optional: Last 5 Overs Momentum &amp; Toss</span>
              <span>{showAdvanced ? "▲" : "▼"}</span>
            </button>

            {showAdvanced && (
              <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="mb-1 block text-slate-400">
                    Runs in last 30b
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={runs}
                    placeholder="Auto (CRR pace)"
                    value={recentRuns}
                    onChange={(e) => setRecentRuns(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-white placeholder:text-slate-600"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">
                    Wickets in last 30b
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={wickets}
                    placeholder="Auto"
                    value={recentWickets}
                    onChange={(e) => setRecentWickets(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-white placeholder:text-slate-600"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Toss Winner</label>
                  <select
                    value={tossWinner}
                    onChange={(e) => setTossWinner(e.target.value)}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
                  >
                    <option value="">Unspecified</option>
                    <option value={battingTeam}>{batStyle.short}</option>
                    <option value={bowlingTeam}>{bowlStyle.short}</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Toss Decision</label>
                  <select
                    value={tossDecision}
                    onChange={(e) =>
                      setTossDecision(e.target.value as "" | "bat" | "field")
                    }
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
                  >
                    <option value="">Unspecified</option>
                    <option value="field">Field</option>
                    <option value="bat">Bat</option>
                  </select>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Right: Probability Output & Analytics */}
        <section className="lg:col-span-7 space-y-6">
          {/* Win Probability Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-6 shadow-2xl backdrop-blur">
            <div className="mb-4 flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Win Probability Forecast
              </span>
              <span className="text-xs font-mono text-slate-400">
                {loading ? "Updating..." : prediction?.settled_reason ? "Match Decided" : "Live Model"}
              </span>
            </div>

            {(sameTeamError || predError) && (
              <div className="mb-4 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3.5 py-2 text-xs text-rose-200">
                {sameTeamError || predError}
              </div>
            )}

            {/* Big Team Percentages */}
            <div className="mb-4 grid grid-cols-2 gap-4">
              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4">
                <div className="mb-1 flex items-center gap-2">
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: batStyle.accent }}
                  />
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Batting · {batStyle.short}
                  </span>
                </div>
                <div className="truncate text-sm font-medium text-slate-200">
                  {battingTeam}
                </div>
                <div
                  className="mt-2 font-mono text-4xl font-bold tracking-tight"
                  style={{ color: batStyle.accent }}
                >
                  {batPct.toFixed(1)}%
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-right">
                <div className="mb-1 flex items-center justify-end gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Bowling · {bowlStyle.short}
                  </span>
                  <span
                    className="inline-block h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: bowlStyle.accent }}
                  />
                </div>
                <div className="truncate text-sm font-medium text-slate-200">
                  {bowlingTeam}
                </div>
                <div
                  className="mt-2 font-mono text-4xl font-bold tracking-tight"
                  style={{ color: bowlStyle.accent }}
                >
                  {bowlPct.toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Split Probability Bar */}
            <div className="relative h-5 w-full overflow-hidden rounded-full bg-slate-950 border border-slate-800 flex">
              <div
                className="h-full transition-all duration-300 ease-out"
                style={{
                  width: `${batPct}%`,
                  background: `linear-gradient(90deg, ${batStyle.primary}, ${batStyle.accent})`,
                }}
              />
              <div
                className="h-full transition-all duration-300 ease-out"
                style={{
                  width: `${bowlPct}%`,
                  background: `linear-gradient(90deg, ${bowlStyle.accent}, ${bowlStyle.primary})`,
                }}
              />
              <div className="pointer-events-none absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-white/40" />
            </div>

            {/* Situation Summary Strip */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
              <span className="font-mono">
                Score: <strong className="text-white">{runs}/{wickets}</strong> ({formatOvers(ballsBowled)})
              </span>
              {innings === 2 && prediction?.stats.runs_left !== null && prediction ? (
                <span className="font-mono text-amber-300">
                  Need {prediction.stats.runs_left} off {prediction.balls_left} balls
                </span>
              ) : (
                <span className="font-mono text-slate-400">
                  {120 - ballsBowled} balls remaining in 1st innings
                </span>
              )}
            </div>

            {/* KPI Cards */}
            {prediction && (
              <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-500">
                    Current RR
                  </div>
                  <div className="mt-1 font-mono text-lg font-semibold text-white">
                    {prediction.stats.crr.toFixed(2)}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-500">
                    {innings === 2 ? "Required RR" : "Venue Par"}
                  </div>
                  <div className="mt-1 font-mono text-lg font-semibold text-amber-300">
                    {innings === 2 && prediction.stats.rrr !== null
                      ? prediction.stats.rrr.toFixed(2)
                      : prediction.stats.venue_expected_par.toFixed(1)}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-500">
                    vs Par Pace
                  </div>
                  <div
                    className={`mt-1 font-mono text-lg font-semibold ${
                      prediction.stats.runs_vs_par_pace >= 0
                        ? "text-emerald-400"
                        : "text-rose-400"
                    }`}
                  >
                    {prediction.stats.runs_vs_par_pace >= 0 ? "+" : ""}
                    {prediction.stats.runs_vs_par_pace.toFixed(1)}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-3">
                  <div className="text-[11px] uppercase tracking-wider text-slate-500">
                    Elo Edge ({batStyle.short})
                  </div>
                  <div
                    className={`mt-1 font-mono text-lg font-semibold ${
                      prediction.stats.bat_elo - prediction.stats.bowl_elo >= 0
                        ? "text-emerald-400"
                        : "text-rose-400"
                    }`}
                  >
                    {prediction.stats.bat_elo - prediction.stats.bowl_elo >= 0 ? "+" : ""}
                    {(prediction.stats.bat_elo - prediction.stats.bowl_elo).toFixed(0)}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Sensitivity Charts */}
          {prediction && (
            <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
              {/* Score Sensitivity */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5 shadow-xl">
                <h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Run Sensitivity (at {ballsBowled} balls, {wickets}w)
                </h3>
                <p className="mb-4 text-xs text-slate-500">
                  How {batStyle.short} win odds shift with ±10 / ±20 runs
                </p>
                <div className="space-y-2.5">
                  {prediction.sensitivity.by_runs.map((pt) => {
                    const pct = pt.batting_win_prob * 100;
                    const isCurrent = pt.delta_runs === 0;
                    return (
                      <div key={pt.delta_runs} className="flex items-center gap-2 text-xs">
                        <span
                          className={`w-16 font-mono ${
                            isCurrent ? "font-bold text-amber-300" : "text-slate-400"
                          }`}
                        >
                          {pt.runs}/{wickets}
                        </span>
                        <div className="h-3.5 flex-1 overflow-hidden rounded-full bg-slate-950 border border-slate-800">
                          <div
                            className="h-full rounded-full transition-all duration-300"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: isCurrent ? "#f59e0b" : batStyle.accent,
                              opacity: isCurrent ? 1 : 0.75,
                            }}
                          />
                        </div>
                        <span
                          className={`w-12 text-right font-mono ${
                            isCurrent ? "font-bold text-amber-300" : "text-slate-300"
                          }`}
                        >
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Wicket Sensitivity */}
              <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5 shadow-xl">
                <h3 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Wicket Impact (at {runs} runs, {ballsBowled} balls)
                </h3>
                <p className="mb-4 text-xs text-slate-500">
                  Win probability across 0–9 wickets fallen
                </p>
                <div className="flex h-36 items-end gap-1.5 pt-4">
                  {prediction.sensitivity.by_wickets.map((pt) => {
                    const pct = pt.batting_win_prob * 100;
                    const isCurrent = pt.wickets === wickets;
                    return (
                      <div
                        key={pt.wickets}
                        className="flex flex-1 flex-col items-center gap-1 h-full justify-end"
                        title={`${pt.wickets} wickets: ${pct.toFixed(1)}%`}
                      >
                        <span className="font-mono text-[10px] text-slate-400">
                          {Math.round(pct)}
                        </span>
                        <div className="w-full flex-1 flex items-end rounded-t bg-slate-950/70 overflow-hidden">
                          <div
                            className="w-full rounded-t transition-all duration-300"
                            style={{
                              height: `${Math.max(pct, 3)}%`,
                              backgroundColor: isCurrent ? "#f59e0b" : batStyle.accent,
                              opacity: isCurrent ? 1 : 0.65,
                            }}
                          />
                        </div>
                        <span
                          className={`font-mono text-[11px] ${
                            isCurrent ? "font-bold text-amber-300" : "text-slate-500"
                          }`}
                        >
                          {pt.wickets}w
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
