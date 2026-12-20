export interface TeamStyle {
  short: string;
  primary: string;
  accent: string;
}

export const TEAM_STYLES: Record<string, TeamStyle> = {
  "Chennai Super Kings": { short: "CSK", primary: "#eab308", accent: "#fde047" },
  "Delhi Capitals": { short: "DC", primary: "#2563eb", accent: "#60a5fa" },
  "Gujarat Titans": { short: "GT", primary: "#0f766e", accent: "#2dd4bf" },
  "Kolkata Knight Riders": { short: "KKR", primary: "#7e22ce", accent: "#c084fc" },
  "Lucknow Super Giants": { short: "LSG", primary: "#0284c7", accent: "#38bdf8" },
  "Mumbai Indians": { short: "MI", primary: "#1d4ed8", accent: "#93c5fd" },
  "Punjab Kings": { short: "PBKS", primary: "#dc2626", accent: "#f87171" },
  "Rajasthan Royals": { short: "RR", primary: "#db2777", accent: "#f472b6" },
  "Royal Challengers Bengaluru": { short: "RCB", primary: "#b91c1c", accent: "#fbbf24" },
  "Sunrisers Hyderabad": { short: "SRH", primary: "#ea580c", accent: "#fb923c" },
  "Deccan Chargers": { short: "DCH", primary: "#475569", accent: "#94a3b8" },
  "Pune Warriors": { short: "PWI", primary: "#0369a1", accent: "#7dd3fc" },
  "Gujarat Lions": { short: "GL", primary: "#d97706", accent: "#fcd34d" },
  "Rising Pune Supergiant": { short: "RPS", primary: "#9333ea", accent: "#d8b4fe" },
  "Kochi Tuskers Kerala": { short: "KTK", primary: "#c2410c", accent: "#fdba74" },
};

export function getTeamStyle(team: string): TeamStyle {
  return (
    TEAM_STYLES[team] ?? {
      short: team.slice(0, 3).toUpperCase(),
      primary: "#6366f1",
      accent: "#a5b4fc",
    }
  );
}

export function formatOvers(balls: number): string {
  const ov = Math.floor(balls / 6);
  const rem = balls % 6;
  return `${ov}.${rem} ov`;
}

export interface PresetScenario {
  label: string;
  innings: 1 | 2;
  batting_team: string;
  bowling_team: string;
  balls_bowled: number;
  runs: number;
  wickets: number;
  target: number;
  venue: string;
}

export const PRESETS: PresetScenario[] = [
  {
    label: "KKR vs DC · 50 balls · 85/2 (Chase 195)",
    innings: 2,
    batting_team: "Kolkata Knight Riders",
    bowling_team: "Delhi Capitals",
    balls_bowled: 50,
    runs: 85,
    wickets: 2,
    target: 195,
    venue: "Eden Gardens, Kolkata",
  },
  {
    label: "KKR vs DC · 50 balls · 85/2 (1st Inn)",
    innings: 1,
    batting_team: "Kolkata Knight Riders",
    bowling_team: "Delhi Capitals",
    balls_bowled: 50,
    runs: 85,
    wickets: 2,
    target: 195,
    venue: "Eden Gardens, Kolkata",
  },
  {
    label: "Death Thriller · MI vs CSK · Need 24 off 12",
    innings: 2,
    batting_team: "Mumbai Indians",
    bowling_team: "Chennai Super Kings",
    balls_bowled: 108,
    runs: 176,
    wickets: 5,
    target: 200,
    venue: "Wankhede Stadium, Mumbai",
  },
  {
    label: "Early Collapse · RCB vs GT · 42/4 off 36b",
    innings: 1,
    batting_team: "Royal Challengers Bengaluru",
    bowling_team: "Gujarat Titans",
    balls_bowled: 36,
    runs: 42,
    wickets: 4,
    target: 185,
    venue: "M Chinnaswamy Stadium, Bengaluru",
  },
];
