from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from data.fetch import FEATURE_COLS, fetch_player_stats, fetch_team_roster, fetch_team_stats, get_all_teams
from data.wrangle import (
    DEFAULT_TRAIN_SEASONS,
    build_training_data,
    get_team_stats_row,
    matchup_features,
)
from model.predictor import (
    get_feature_coefficients,
    load_model,
    predict_matchup,
    series_probabilities,
    simulate_box_score,
    simulate_series,
    train_model,
)
from viz.charts import (
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_series_prediction,
    plot_stat_comparison,
    plot_win_probability,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NBA Playoff Predictor",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Hide Streamlit chrome ───────────────────────── */
#MainMenu, footer { visibility: hidden; }
[data-testid="stToolbar"] { visibility: hidden; }
header[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
    border-bottom: none !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
[data-testid="stMainBlockContainer"] { padding-top: 0 !important; }


/* ── Hero banner ─────────────────────────────────── */
.hero-banner {
    background: linear-gradient(135deg,
        rgba(23, 64, 139, 0.92) 0%,
        rgba(200, 16, 46, 0.88) 100%);
    border-radius: 14px;
    padding: 28px 36px 22px;
    margin-bottom: 24px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
    border: 1px solid rgba(255,255,255,0.2);
}
.hero-title {
    color: #ffffff;
    font-size: 2.2rem;
    font-weight: 900;
    letter-spacing: -0.5px;
    margin: 0 0 4px;
    text-shadow: 0 2px 8px rgba(0,0,0,0.3);
}
.hero-sub {
    color: rgba(255,255,255,0.82);
    font-size: 0.95rem;
    margin: 0;
}

/* ── Team card — glass panel ─────────────────────── */
.team-card {
    background: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(29, 66, 138, 0.18);
    border-radius: 14px;
    padding: 20px 16px 14px;
    text-align: center;
    transition: border-color .2s, box-shadow .2s;
    backdrop-filter: blur(8px);
    box-shadow: 0 2px 12px rgba(0,0,60,0.10);
}
.team-card:hover {
    border-color: rgba(29, 66, 138, 0.50);
    box-shadow: 0 4px 20px rgba(29, 66, 138, 0.18);
}
.team-name {
    color: #0d1830;
    font-size: 1.05rem;
    font-weight: 700;
    margin-top: 10px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.team-prob { font-size: 2.4rem; font-weight: 900; margin: 4px 0 0; }

/* ── VS badge ────────────────────────────────────── */
.vs-badge {
    background: rgba(255, 255, 255, 0.75);
    border: 2px solid rgba(29, 66, 138, 0.30);
    border-radius: 50%;
    width: 52px; height: 52px;
    line-height: 52px;
    text-align: center;
    font-size: 1rem;
    font-weight: 900;
    color: #1d428a;
    margin: auto;
}

/* ── Winner banner ───────────────────────────────── */
.winner-banner {
    background: linear-gradient(90deg,
        rgba(212,237,218,0.92) 0%, rgba(195,230,203,0.88) 100%);
    border-radius: 10px;
    padding: 14px 20px;
    margin-bottom: 20px;
    color: #155724;
    font-size: 1.15rem;
    font-weight: 700;
    border-left: 5px solid #28a745;
    backdrop-filter: blur(8px);
}

/* ── Section heading ─────────────────────────────── */
.section-heading {
    color: #0d1830;
    font-size: 1.15rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: .08em;
    padding: 6px 0 10px;
    border-bottom: 2px solid rgba(29, 66, 138, 0.30);
    margin-bottom: 14px;
}
</style>
""", unsafe_allow_html=True)

# ── Hero banner ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <div class="hero-title">🏀 NBA Playoff Predictor</div>
  <p class="hero-sub">
    Logistic Regression trained on 10 seasons of playoff data · Best-of-7 series simulation · powered by nba_api
  </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    prediction_season = st.selectbox(
        "Prediction Season",
        options=["2025-26", "2024-25", "2023-24", "2022-23"],
        help="Regular-season stats used to characterise each team.",
    )

    st.divider()
    st.markdown("### 🧠 Model Training")

    train_seasons = st.multiselect(
        "Training Seasons",
        options=[
            "2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
            "2020-21", "2021-22", "2022-23", "2023-24", "2024-25",
        ],
        default=DEFAULT_TRAIN_SEASONS,
        help="Playoff results from these seasons train the model.",
    )

    retrain_clicked = st.button("🔄 Retrain Model", type="primary", use_container_width=True)

    st.divider()
    st.caption("Data cached in `data/cache/` after first fetch. Delete CSVs to force refresh.")

# ── Helpers ────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _team_list() -> list[dict]:
    return sorted(get_all_teams(), key=lambda t: t["full_name"])


@st.cache_data(show_spinner=False)
def _team_stats(season: str) -> pd.DataFrame:
    return fetch_team_stats(season)


@st.cache_data(show_spinner=False)
def _training_data(seasons_key: tuple) -> tuple[np.ndarray, np.ndarray]:
    return build_training_data(list(seasons_key))


@st.cache_data(show_spinner=False)
def _roster(team_id: int, season: str) -> list[dict]:
    return fetch_team_roster(team_id, season)


@st.cache_data(show_spinner=False)
def _player_stats(season: str) -> pd.DataFrame:
    return fetch_player_stats(season)


# nba_api abbreviations that differ from ESPN's CDN slug
_ESPN_SLUG = {
    "GSW": "gs", "NYK": "ny", "NOP": "no",
    "SAS": "sa", "UTA": "utah", "WAS": "wsh",
}

def logo_html(team_id: int, size: int = 110) -> str:
    abbr = id_to_abbr.get(team_id, "")
    slug = _ESPN_SLUG.get(abbr, abbr.lower())
    url  = f"https://a.espncdn.com/i/teamlogos/nba/500/{slug}.png"
    return (
        f'<div style="text-align:center;padding:8px 0">'
        f'<img src="{url}" width="{size}" height="{size}" '
        f'style="object-fit:contain;filter:drop-shadow(0 3px 10px rgba(0,0,0,0.55))" />'
        f'</div>'
    )


# ── Model init ─────────────────────────────────────────────────────────────────
seasons_key = tuple(sorted(train_seasons))

if retrain_clicked or "model" not in st.session_state:
    if not train_seasons:
        st.error("Select at least one training season in the sidebar.")
        st.stop()

    msg = "🔄 Retraining…" if retrain_clicked else "⏳ Loading data & training model — ~30 s on first run…"
    with st.spinner(msg):
        try:
            X, y = _training_data(seasons_key)
            model, metrics = train_model(X, y)
            st.session_state.update({"model": model, "metrics": metrics, "X_train": X})
            st.toast(f"Model ready · CV accuracy {metrics['cv_accuracy']:.1%}", icon="✅")
        except Exception as exc:
            st.error(f"Training failed: {exc}")
            st.stop()

model     = st.session_state["model"]
metrics   = st.session_state.get("metrics")
X_train   = st.session_state.get("X_train")

# ── Team selection ─────────────────────────────────────────────────────────────
all_teams   = _team_list()
name_to_id  = {t["full_name"]: t["id"] for t in all_teams}
id_to_abbr  = {t["id"]: t["abbreviation"] for t in all_teams}
team_names  = list(name_to_id.keys())

default_t1 = team_names.index("Oklahoma City Thunder") if "Oklahoma City Thunder" in team_names else 0
default_t2 = team_names.index("New York Knicks")       if "New York Knicks"       in team_names else 1

# Reserve logo row first (renders ABOVE selectors because containers are created first)
logo_col1, logo_mid_col, logo_col2 = st.columns([5, 1, 5])

# Selectors
sel_col1, sel_mid, sel_col2 = st.columns([5, 1, 5])
with sel_col1:
    team1_name = st.selectbox("🔵 Team 1", team_names, index=default_t1)
with sel_mid:
    st.markdown(
        "<div class='vs-badge' style='margin-top:28px'>VS</div>",
        unsafe_allow_html=True,
    )
with sel_col2:
    team2_name = st.selectbox("🔴 Team 2", team_names, index=default_t2)

# Fill logos (visually above selectors due to container creation order)
t1_id = name_to_id[team1_name]
t2_id = name_to_id[team2_name]
with logo_col1:
    st.markdown(logo_html(t1_id, 120), unsafe_allow_html=True)
    st.markdown(f"<div style='text-align:center;font-size:1.05rem;font-weight:700;color:#0d1830;margin-top:8px'>{team1_name}</div>",
                unsafe_allow_html=True)
with logo_mid_col:
    st.markdown("<div style='height:120px'></div>", unsafe_allow_html=True)
with logo_col2:
    st.markdown(logo_html(t2_id, 120), unsafe_allow_html=True)
    st.markdown(f"<div style='text-align:center;font-size:1.05rem;font-weight:700;color:#0d1830;margin-top:8px'>{team2_name}</div>",
                unsafe_allow_html=True)

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
predict_clicked = st.button("⚡ Predict Matchup", type="primary", use_container_width=True)

# ── Tooltip CSS injected once globally ────────────────────────────────────────
st.markdown("""
<style>
/* ── NBA player tooltip ──────────────────────────────────────────────────── */
.nba-plyr { position:relative; display:inline-block; cursor:pointer; }
.nba-plyr .nba-tip {
    display:none; position:absolute; left:0; top:calc(100% + 4px);
    z-index:99999; width:290px;
    border-radius:14px; overflow:hidden;
    box-shadow:0 16px 48px rgba(0,0,0,0.35);
    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
    pointer-events:none;
}
.nba-plyr:hover .nba-tip { display:block; }
.nba-tip-banner {
    background:linear-gradient(135deg,#17408b 0%,#c8102e 100%);
    padding:14px 16px; display:flex; align-items:center; gap:14px;
}
.nba-tip-banner img {
    width:68px; height:68px; border-radius:50%;
    object-fit:cover; object-position:top;
    border:2px solid rgba(255,255,255,0.4);
    background:rgba(255,255,255,0.15);
    flex-shrink:0;
}
.nba-tip-meta { flex:1; min-width:0; }
.nba-tip-name {
    color:#fff; font-weight:800; font-size:0.95rem;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}
.nba-tip-pos { color:rgba(255,255,255,0.65); font-size:0.72rem; margin-top:2px; }
.nba-tip-body {
    background:#1a1a2e; padding:12px 16px;
    display:grid; grid-template-columns:repeat(5,1fr); gap:2px;
}
.nba-tip-stat { text-align:center; }
.nba-tip-val  { color:#FFD700; font-weight:900; font-size:1.05rem; line-height:1.1; }
.nba-tip-lbl  { color:rgba(255,255,255,0.5); font-size:0.6rem;
                text-transform:uppercase; letter-spacing:.04em; margin-top:2px; }
.nba-tip-note { color:rgba(255,255,255,0.3); font-size:0.65rem;
                text-align:center; padding:4px 0 8px; background:#1a1a2e;
                border-top:1px solid rgba(255,255,255,0.08); }

/* ── NBA-style box score table ───────────────────────────────────────────── */
.nba-bs { width:100%; border-collapse:collapse;
          font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
          font-size:0.82rem; }
.nba-bs thead tr th {
    background:#17408b; color:#fff; padding:8px 10px;
    font-size:0.7rem; font-weight:700; letter-spacing:.06em;
    text-transform:uppercase; text-align:center; white-space:nowrap;
}
.nba-bs thead tr th:first-child { text-align:left; min-width:140px; }
.nba-bs tbody tr td { padding:7px 10px; text-align:center;
    border-bottom:1px solid #f0f2f5; color:#1f2328; }
.nba-bs tbody tr td:first-child { text-align:left; }
.nba-bs tbody tr:hover td { background:#f0f6ff; }
.nba-bs tbody tr.nba-totals td {
    background:#eef2ff; font-weight:700; color:#17408b;
    border-top:2px solid #17408b; border-bottom:none;
}
.nba-bs .pts-cell { font-weight:800; font-size:0.92rem; }
/* keep overflow visible so tooltip escapes the table */
.nba-bs, .nba-bs td, .nba-bs tr, .nba-bs tbody { overflow:visible; }
</style>
""", unsafe_allow_html=True)


# ── Module-level dialog (must live outside if-blocks so it survives re-runs) ──
@st.dialog("Game Box Score", width="large")
def _game_dialog() -> None:
    d = st.session_state.get("_dlg")
    if not d:
        return

    g        = d["g"]
    df1, df2 = d["df1"], d["df2"]
    t1n, t2n = d["t1n"], d["t2n"]
    t1_id_d  = d["t1_id"]
    t2_id_d  = d["t2_id"]
    ps          = d.get("ps", {})
    pos_lookup  = d.get("pos", {})
    win_name    = t1n if g["t1_wins"] else t2n

    # ── Header ─────────────────────────────────────────────────────────────
    lcol, mcol, rcol = st.columns([3, 4, 3])
    with lcol:
        st.markdown(logo_html(t1_id_d, 56), unsafe_allow_html=True)
        st.markdown(f"<div style='text-align:center;font-weight:700;color:#0969da;"
                    f"font-size:1rem'>{t1n}</div>", unsafe_allow_html=True)
    with mcol:
        st.markdown(
            f"<div style='text-align:center;padding-top:6px'>"
            f"<div style='font-size:2.2rem;font-weight:900;letter-spacing:-1px'>"
            f"<span style='color:#0969da'>{g['t1_score']}</span>"
            f"<span style='color:#d0d7de;font-size:1.4rem;margin:0 6px'>–</span>"
            f"<span style='color:#cf222e'>{g['t2_score']}</span>"
            f"</div>"
            f"<div style='color:#57606a;font-size:0.78rem;margin-top:4px'>"
            f"Game {g['game']} &nbsp;·&nbsp; "
            f"Series {g['t1_wins_total']}–{g['t2_wins_total']} &nbsp;·&nbsp; "
            f"<b>{win_name}</b> win</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with rcol:
        st.markdown(logo_html(t2_id_d, 56), unsafe_allow_html=True)
        st.markdown(f"<div style='text-align:center;font-weight:700;color:#cf222e;"
                    f"font-size:1rem'>{t2n}</div>", unsafe_allow_html=True)

    st.divider()

    # ── Tab per team ────────────────────────────────────────────────────────
    tab1, tab2 = st.tabs([f"🔵 {t1n}", f"🔴 {t2n}"])

    def _build_table(df: pd.DataFrame, pts_color: str, season_label: str) -> str:
        cols = ["Player", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG", "3P", "FT"]
        header_cells = "".join(f"<th>{c}</th>" for c in cols)

        rows_html = ""
        for _, row in df.iterrows():
            is_totals = row["Player"] == "TEAM"
            pid = int(row.get("player_id", 0))

            if is_totals:
                cells = "".join(
                    f"<td><b>{row[c]}</b></td>" if c != "Player"
                    else f"<td><b>TEAM TOTALS</b></td>"
                    for c in cols
                )
                rows_html += f"<tr class='nba-totals'>{cells}</tr>"
                continue

            # Build tooltip from real season averages
            stats = ps.get(pid, {})
            ppg  = f"{stats.get('PTS',  '–'):.1f}" if isinstance(stats.get('PTS'),  float) else "–"
            rpg  = f"{stats.get('REB',  '–'):.1f}" if isinstance(stats.get('REB'),  float) else "–"
            apg  = f"{stats.get('AST',  '–'):.1f}" if isinstance(stats.get('AST'),  float) else "–"
            fgp  = f"{stats.get('FG_PCT','–'):.1%}" if isinstance(stats.get('FG_PCT'), float) else "–"
            fg3p = f"{stats.get('FG3_PCT','–'):.1%}" if isinstance(stats.get('FG3_PCT'), float) else "–"
            pos  = pos_lookup.get(pid, '')

            headshot = f"https://cdn.nba.com/headshots/nba/latest/1040x760/{pid}.png"

            tooltip = (
                f"<div class='nba-tip'>"
                f"  <div class='nba-tip-banner'>"
                f"    <img src='{headshot}' onerror=\"this.style.opacity='0'\" />"
                f"    <div class='nba-tip-meta'>"
                f"      <div class='nba-tip-name'>{row['Player']}</div>"
                f"      <div class='nba-tip-pos'>{pos} &nbsp;·&nbsp; {season_label} averages</div>"
                f"    </div>"
                f"  </div>"
                f"  <div class='nba-tip-body'>"
                f"    <div class='nba-tip-stat'><div class='nba-tip-val'>{ppg}</div><div class='nba-tip-lbl'>PPG</div></div>"
                f"    <div class='nba-tip-stat'><div class='nba-tip-val'>{rpg}</div><div class='nba-tip-lbl'>RPG</div></div>"
                f"    <div class='nba-tip-stat'><div class='nba-tip-val'>{apg}</div><div class='nba-tip-lbl'>APG</div></div>"
                f"    <div class='nba-tip-stat'><div class='nba-tip-val'>{fgp}</div><div class='nba-tip-lbl'>FG%</div></div>"
                f"    <div class='nba-tip-stat'><div class='nba-tip-val'>{fg3p}</div><div class='nba-tip-lbl'>3P%</div></div>"
                f"  </div>"
                f"  <div class='nba-tip-note'>Regular season {season_label}</div>"
                f"</div>"
            )

            pos_badge = (
                f"<span style='font-size:0.65rem;color:#8b949e;font-weight:500;"
                f"margin-left:5px;vertical-align:middle'>{pos}</span>"
            ) if pos else ""
            name_cell = (
                f"<td><span class='nba-plyr'>"
                f"<span style='color:{pts_color};font-weight:600;text-decoration:underline "
                f"dotted {pts_color};text-underline-offset:3px'>{row['Player']}</span>"
                f"{pos_badge}"
                f"{tooltip}"
                f"</span></td>"
            )
            pts_cell = f"<td class='pts-cell' style='color:{pts_color}'>{row['PTS']}</td>"

            other_cells = "".join(
                f"<td>{row[c]}</td>" for c in cols if c not in ("Player", "MIN", "PTS")
            )
            rows_html += f"<tr>{name_cell}<td>{row['MIN']}</td>{pts_cell}{other_cells}</tr>"

        return (
            f"<div style='overflow-x:auto;overflow-y:visible'>"
            f"<table class='nba-bs'>"
            f"<thead><tr>{header_cells}</tr></thead>"
            f"<tbody>{rows_html}</tbody>"
            f"</table></div>"
        )

    season_label = d.get("season", "2025-26")

    with tab1:
        st.markdown(_build_table(df1, "#0969da", season_label), unsafe_allow_html=True)
    with tab2:
        st.markdown(_build_table(df2, "#cf222e", season_label), unsafe_allow_html=True)


# ── Compute & store prediction on button click ─────────────────────────────────
if predict_clicked:
    if team1_name == team2_name:
        st.warning("Please select two different teams.")
        st.stop()

    with st.spinner(f"Loading {prediction_season} stats…"):
        stats_df = _team_stats(prediction_season)
        t1_stats = get_team_stats_row(t1_id, stats_df)
        t2_stats = get_team_stats_row(t2_id, stats_df)

    if t1_stats is None or t2_stats is None:
        missing = team1_name if t1_stats is None else team2_name
        st.error(
            f"No stats found for **{missing}** in the {prediction_season} season. "
            "Try a different Prediction Season in the sidebar."
        )
        st.stop()

    with st.spinner("Fetching rosters & player stats…"):
        roster1      = _roster(t1_id, prediction_season)
        roster2      = _roster(t2_id, prediction_season)
        player_stats = _player_stats(prediction_season)

    prob      = predict_matchup(model, matchup_features(t1_stats, t2_stats))
    outcomes  = series_probabilities(prob)
    sim_games = simulate_series(prob, t1_stats["PTS"], t2_stats["PTS"])

    # Build ps_lookup early so we can sort rosters by PPG (stars first)
    ps_lookup: dict[int, dict] = {}
    if not player_stats.empty and "PLAYER_ID" in player_stats.columns:
        for _, row in player_stats.iterrows():
            ps_lookup[int(row["PLAYER_ID"])] = row.to_dict()

    # Position lookup from roster data (LeagueDashPlayerStats has no position column)
    pos_lookup: dict[int, str] = {
        p["player_id"]: p.get("position", "") for p in roster1 + roster2
    }

    def _sort_roster(roster: list[dict]) -> list[dict]:
        return sorted(roster, key=lambda p: ps_lookup.get(p["player_id"], {}).get("PTS", 0), reverse=True)

    roster1 = _sort_roster(roster1)
    roster2 = _sort_roster(roster2)

    box_scores = [
        simulate_box_score(roster1, roster2, g["t1_score"], g["t2_score"], t1_stats, t2_stats)
        for g in sim_games
    ]

    winner   = team1_name if prob >= 0.5 else team2_name
    loser    = team2_name if prob >= 0.5 else team1_name
    margin   = max(prob, 1 - prob)

    if margin >= 0.65:
        confidence = "strong favourite"
    elif margin >= 0.55:
        confidence = "moderate favourite"
    else:
        confidence = "slight favourite"

    best      = max(outcomes, key=lambda o: max(o["prob_t1"], o["prob_t2"]))
    best_team = winner
    best_pct  = best["prob_t1"] if prob >= 0.5 else best["prob_t2"]

    st.session_state["pred"] = dict(
        prob=prob, outcomes=outcomes, sim_games=sim_games, box_scores=box_scores,
        t1_stats=t1_stats, t2_stats=t2_stats,
        team1_name=team1_name, team2_name=team2_name,
        t1_id=t1_id, t2_id=t2_id,
        winner=winner, loser=loser, margin=margin, confidence=confidence,
        best=best, best_team=best_team, best_pct=best_pct,
        p_t1_series=sum(o["prob_t1"] for o in outcomes),
        p_t2_series=sum(o["prob_t2"] for o in outcomes),
        ps_lookup=ps_lookup,
        pos_lookup=pos_lookup,
    )

# ── Render results whenever a prediction exists in session_state ───────────────
if "pred" in st.session_state:
    p = st.session_state["pred"]
    prob        = p["prob"]
    outcomes    = p["outcomes"]
    sim_games   = p["sim_games"]
    box_scores  = p["box_scores"]
    t1_stats    = p["t1_stats"]
    t2_stats    = p["t2_stats"]
    team1_name  = p["team1_name"]
    team2_name  = p["team2_name"]
    t1_id       = p["t1_id"]
    t2_id       = p["t2_id"]
    winner      = p["winner"]
    loser       = p["loser"]
    margin      = p["margin"]
    confidence  = p["confidence"]
    best        = p["best"]
    best_team   = p["best_team"]
    best_pct    = p["best_pct"]
    p_t1_series = p["p_t1_series"]
    p_t2_series = p["p_t2_series"]

    # ── Winner banner ──────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="winner-banner">'
        f'🏆 <b>{winner}</b> is the <b>{confidence}</b> over {loser} — '
        f'<b>{margin:.0%}</b> per-game win probability · '
        f'Most likely series result: <b>{best_team} wins {best["label"]}</b> ({best_pct:.0%})'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Per-game probability ───────────────────────────────────────────────────
    st.markdown('<div class="section-heading">Single Game Win Probability</div>',
                unsafe_allow_html=True)

    c1, cmid, c2 = st.columns([5, 1, 5])
    with c1:
        color = "#1d428a" if prob >= 0.5 else "#8b949e"
        st.markdown(
            f'<div class="team-card">{logo_html(t1_id, 80)}'
            f'<div class="team-name">{team1_name}</div>'
            f'<div class="team-prob" style="color:{color}">{prob:.1%}</div></div>',
            unsafe_allow_html=True,
        )
    with cmid:
        st.markdown(
            "<div style='text-align:center;padding-top:60px;font-size:1.4rem;"
            "color:#57606a;font-weight:700'>VS</div>",
            unsafe_allow_html=True,
        )
    with c2:
        color = "#c8102e" if prob < 0.5 else "#8b949e"
        st.markdown(
            f'<div class="team-card">{logo_html(t2_id, 80)}'
            f'<div class="team-name">{team2_name}</div>'
            f'<div class="team-prob" style="color:{color}">{1-prob:.1%}</div></div>',
            unsafe_allow_html=True,
        )

    st.pyplot(plot_win_probability(prob, team1_name, team2_name), use_container_width=True)

    # ── Simulated game scores heading + disclaimer ─────────────────────────────
    st.markdown(
        '<div class="section-heading" style="margin-top:16px">Simulated Game Scores</div>'
        "<div style='margin-top:-10px;margin-bottom:10px;font-size:0.8rem;color:#57606a'>"
        "⚡ Click <b>Predict Matchup</b> again for a fresh simulation &nbsp;·&nbsp; "
        "Click <b>📊</b> on any game to see the full box score &amp; player stats."
        "</div>",
        unsafe_allow_html=True,
    )

    # ── Game rows ──────────────────────────────────────────────────────────────
    for idx, g in enumerate(sim_games):
        t1_w = g["t1_wins_total"]
        t2_w = g["t2_wins_total"]
        series_str = f"{t1_w}–{t2_w}"

        if t1_w == 4:
            series_label, series_color = f"{team1_name} win series", "#1a7f37"
        elif t2_w == 4:
            series_label, series_color = f"{team2_name} win series", "#1a7f37"
        elif t1_w > t2_w:
            series_label, series_color = f"{team1_name} lead {series_str}", "#0969da"
        elif t2_w > t1_w:
            series_label, series_color = f"{team2_name} lead {series_str}", "#cf222e"
        else:
            series_label, series_color = f"Series tied {series_str}", "#57606a"

        t1_alpha = "1" if g["t1_wins"] else "0.4"
        t2_alpha = "1" if not g["t1_wins"] else "0.4"
        t1_trophy = " 🏆" if g["t1_wins"] else ""
        t2_trophy = "🏆 " if not g["t1_wins"] else ""
        t1_sc = "#0969da" if g["t1_wins"] else "#57606a"
        t2_sc = "#cf222e" if not g["t1_wins"] else "#57606a"

        gc1, gc2, gc3, gc4, gc5, gc6 = st.columns([1, 4, 2, 4, 3, 1])
        with gc1:
            st.markdown(
                f"<div style='color:#57606a;font-size:0.82rem;padding-top:10px'>Game {g['game']}</div>",
                unsafe_allow_html=True,
            )
        with gc2:
            st.markdown(
                f"<div style='text-align:right;opacity:{t1_alpha};padding-top:6px'>"
                f"<span style='font-size:1rem;font-weight:700;color:#1f2328'>{team1_name}{t1_trophy}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with gc3:
            st.markdown(
                f"<div style='text-align:center;font-size:1.55rem;font-weight:900;line-height:1.2'>"
                f"<span style='color:{t1_sc}'>{g['t1_score']}</span>"
                f"<span style='color:#d0d7de;font-size:1rem;margin:0 4px'>–</span>"
                f"<span style='color:{t2_sc}'>{g['t2_score']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with gc4:
            st.markdown(
                f"<div style='text-align:left;opacity:{t2_alpha};padding-top:6px'>"
                f"<span style='font-size:1rem;font-weight:700;color:#1f2328'>{t2_trophy}{team2_name}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with gc5:
            st.markdown(
                f"<div style='text-align:right;padding-top:8px;"
                f"font-size:0.82rem;color:{series_color};font-weight:600'>{series_label}</div>",
                unsafe_allow_html=True,
            )
        with gc6:
            if st.button("📊", key=f"box_{idx}", help="View box score & player stats"):
                st.session_state["_dlg"] = dict(
                    g=g,
                    df1=box_scores[idx][0],
                    df2=box_scores[idx][1],
                    t1n=team1_name,
                    t2n=team2_name,
                    t1_id=t1_id,
                    t2_id=t2_id,
                    ps=p["ps_lookup"],
                    pos=p["pos_lookup"],
                    season=prediction_season,
                )
                _game_dialog()

    # ── Best-of-7 series ───────────────────────────────────────────────────────
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Best-of-7 Series Prediction</div>',
                unsafe_allow_html=True)

    s1, smid, s2 = st.columns([5, 1, 5])
    with s1:
        st.metric(f"{team1_name} wins series", f"{p_t1_series:.1%}")
    with smid:
        st.markdown(
            "<div style='text-align:center;padding-top:18px;font-size:1rem;color:#57606a'>series</div>",
            unsafe_allow_html=True,
        )
    with s2:
        st.metric(f"{team2_name} wins series", f"{p_t2_series:.1%}")

    st.pyplot(
        plot_series_prediction(outcomes, team1_name, team2_name, prob),
        use_container_width=True,
    )

    # ── Stats comparison ───────────────────────────────────────────────────────
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Regular Season Stats Comparison</div>',
                unsafe_allow_html=True)
    st.pyplot(plot_stat_comparison(t1_stats, t2_stats, team1_name, team2_name),
              use_container_width=True)

    # ── Expanders ──────────────────────────────────────────────────────────────
    with st.expander("🔬 Model Details", expanded=False):
        if metrics:
            st.metric("5-Fold CV Accuracy", f"{metrics['cv_accuracy']:.1%}",
                      delta=f"±{metrics['cv_std']:.1%}")
        coefs = get_feature_coefficients(model, FEATURE_COLS)
        st.pyplot(plot_feature_importance(coefs), use_container_width=True)

    with st.expander("📊 Feature Correlation Heatmap", expanded=False):
        if X_train is not None:
            st.pyplot(plot_correlation_heatmap(X_train, FEATURE_COLS), use_container_width=True)
        else:
            st.info("Retrain the model to generate the heatmap.")

    with st.expander("📋 Raw Stats Table", expanded=False):
        df_cmp = pd.DataFrame(
            [t1_stats, t2_stats], index=[team1_name, team2_name]
        ).rename(columns={c: c.replace("_", " ") for c in FEATURE_COLS})
        st.dataframe(df_cmp, use_container_width=True)
