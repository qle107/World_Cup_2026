"""Interactive dashboard for the World Cup prediction core.

Run with:
    streamlit run app/dashboard.py

Requires a trained model (python scripts/run_pipeline.py --stage all).
"""
from __future__ import annotations

import pathlib
import sys

_APP_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_APP_DIR))                       # local modules (theme)
sys.path.insert(0, str(_APP_DIR.parents[0] / "src"))    # wcpred package

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme
from wcpred.config import load_config, load_groups, resolve_path
from wcpred.data.fixtures import get_current_matches, get_match_lineups, get_upcoming_fixtures
from wcpred.explain.shap_explain import reasons_as_text
from wcpred.pipeline import load_service
from wcpred.scorers import likely_scorers
from wcpred.simulate.tournament import TournamentSimulator

st.set_page_config(
    page_title="World Cup 2026 Predictor",
    page_icon=str(_APP_DIR / "assets" / "favicon.svg"),  # brand mark, not an emoji
    layout="wide",
)
theme.apply()
CFG = load_config()


@st.cache_resource(show_spinner="Loading trained model...")
def get_service():
    return load_service(CFG)


@st.cache_data(show_spinner=False)
def load_processed(name: str) -> pd.DataFrame:
    path = resolve_path(CFG, CFG["data"]["processed_dir"]) / name
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


try:
    service = get_service()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Train the model first:  python scripts/run_pipeline.py --stage all")
    st.stop()

teams = service.team_names()
PAGES = ["Match prediction", "Upcoming fixtures", "Team comparison", "Tournament simulation"]
page = st.sidebar.radio("View", PAGES)
st.sidebar.caption("Probabilistic core trained on free historical results. "
                   "Predictions are estimates; confidence and warnings flag weak calls.")
if service.metadata:
    st.sidebar.caption(
        f"Data through {service.metadata.get('data_through', '?')}  ·  "
        f"2026 WC included: {'yes' if service.metadata.get('includes_wc2026') else 'no'}"
    )

# Custom brand blue colourscale for the scoreline heatmap.
BLUE_SCALE = [[0.0, "#FFFFFF"], [0.25, "#DBEAFE"], [0.5, "#93C5FD"],
              [0.75, "#3B82F6"], [1.0, theme.PRIMARY]]


_DISPLAY_TZ = CFG.get("fixtures", {}).get("display_timezone", "Europe/Paris")


def format_kickoff(value) -> str:
    """Turn a UTC ISO timestamp from the feed into a readable local time."""
    if not isinstance(value, str) or not value:
        return "TBD"
    try:
        ts = pd.to_datetime(value, utc=True).tz_convert(_DISPLAY_TZ)
        return ts.strftime("%a %d %b, %H:%M")
    except Exception:
        return str(value)


@st.cache_data(show_spinner=False, ttl=300)
def current_match() -> dict | None:
    """The match to feature by default: a live game if one is on, otherwise the
    soonest upcoming fixture. Best-effort - a feed error just yields None, so the
    Match prediction page falls back to its static default teams."""
    try:
        live = get_current_matches(CFG)
        if len(live):
            r = live.iloc[0]
            return {"home": str(r["home_team"]), "away": str(r["away_team"]),
                    "neutral": bool(r.get("neutral", True))}
    except Exception:
        pass
    try:
        fx = get_upcoming_fixtures(CFG)
        if len(fx):
            if "date" in fx.columns and fx["date"].notna().any():
                fx = fx.sort_values("date")
            r = fx.iloc[0]
            return {"home": str(r["home_team"]), "away": str(r["away_team"]),
                    "neutral": bool(r.get("neutral", True))}
    except Exception:
        pass
    return None


def wdl_bar(pred: dict) -> go.Figure:
    """Grouped comparison of the three models across the three outcomes."""
    labels = [pred["home_team"], "Draw", pred["away_team"]]
    fig = go.Figure()
    for name, key in (("Ensemble", "prob"), ("Goal model", "prob_goal_model"),
                      ("Classifier", "prob_classifier")):
        p = pred[key]
        vals = [p["home"] * 100, p["draw"] * 100, p["away"] * 100]
        fig.add_bar(
            name=name, x=labels, y=vals,
            marker_color=theme.MODEL_COLORS[name],
            text=[f"{v:.0f}" for v in vals], textposition="outside",
            textfont=dict(size=11, color=theme.INK_MUTED),
            hovertemplate="%{x} · " + name + ": %{y:.1f}%<extra></extra>",
        )
    fig.update_layout(barmode="group", yaxis_title="Probability (%)")
    theme.style_fig(fig, height=340)
    return fig


def score_heatmap(matrix: list, max_show: int = 6) -> go.Figure:
    m = np.array(matrix)[: max_show + 1, : max_show + 1] * 100
    fig = go.Figure(data=go.Heatmap(
        z=m, x=list(range(m.shape[1])), y=list(range(m.shape[0])),
        colorscale=BLUE_SCALE, colorbar=dict(title="%", outlinewidth=0),
        hovertemplate="Home %{y} vs Away %{x}: %{z:.1f}%<extra></extra>",
        xgap=2, ygap=2))
    fig.update_layout(xaxis_title="Away goals", yaxis_title="Home goals")
    theme.style_fig(fig, height=340, legend=False)
    fig.update_xaxes(showgrid=False, ticks="", dtick=1)
    fig.update_yaxes(showgrid=False, ticks="", dtick=1, autorange="reversed")
    return fig


if page == "Match prediction":
    theme.masthead("World Cup 2026 Predictor", "Calibrated forecasts with ranked reasons")
    theme.eyebrow("Match prediction")

    # Default the two teams to the current match - live now, else the next fixture -
    # so the page opens on the game that is actually on, not a fixed example.
    cur = current_match()
    home_default = cur["home"] if cur and cur["home"] in teams else "Brazil"
    away_default = cur["away"] if cur and cur["away"] in teams else "Germany"

    def _team_index(name: str, fallback: int) -> int:
        return teams.index(name) if name in teams else fallback

    if cur and (cur["home"] in teams or cur["away"] in teams):
        st.caption(f"Defaulted to the current match: {cur['home']} vs {cur['away']}. "
                   "Change the teams below to forecast any other fixture.")

    col1, col2, col3 = st.columns([3, 3, 2])
    home = col1.selectbox("Home / first team", teams, index=_team_index(home_default, 0))
    away = col2.selectbox("Away / second team", teams, index=_team_index(away_default, 1))
    neutral = not col3.checkbox("Home advantage", value=bool(cur and not cur["neutral"]))

    if home == away:
        st.warning("Pick two different teams.")
        st.stop()

    pred = service.predict_fixture(home, away, neutral=neutral)
    prob, eg = pred["prob"], pred["expected_goals"]

    theme.fixture_card(home, away, prob, pred["confidence"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"{home} win", f"{prob['home']*100:.0f}%")
    m2.metric("Draw", f"{prob['draw']*100:.0f}%")
    m3.metric(f"{away} win", f"{prob['away']*100:.0f}%")
    m4.metric("Confidence", f"{pred['confidence']}%")

    for warning in pred["warnings"]:
        st.warning(warning)

    left, right = st.columns(2)
    left.markdown("**Model comparison**: win/draw/loss by model")
    left.plotly_chart(wdl_bar(pred), use_container_width=True)
    right.markdown("**Scoreline probability**: most likely exact scores")
    right.plotly_chart(score_heatmap(pred["scoreline_matrix"]), use_container_width=True)

    theme.eyebrow("Goals & markets")
    c1, c2, c3 = st.columns(3)
    c1.metric("Expected goals", f"{eg['home']:.2f} - {eg['away']:.2f}")
    c1.metric("Most likely score", f"{pred['predicted_score']['home']}-{pred['predicted_score']['away']}")
    c2.metric(f"Clean sheet {home}", f"{pred['clean_sheet']['home']*100:.0f}%")
    c2.metric(f"Clean sheet {away}", f"{pred['clean_sheet']['away']*100:.0f}%")
    c3.metric("Both teams to score", f"{pred['btts']*100:.0f}%")
    c3.metric("Over 2.5 goals", f"{pred['over_2_5']*100:.0f}%")

    st.subheader("Why this prediction")
    explanation = service.explain_fixture(home, away, neutral=neutral)
    st.caption(f"Method: {explanation['method']}; explaining outcome '{explanation['target']}'.")
    for line in reasons_as_text(explanation, home, away):
        st.write(line)

    goalscorers = load_processed("goalscorers.csv")
    if len(goalscorers):
        goalscorers["date"] = pd.to_datetime(goalscorers["date"], errors="coerce")
        st.subheader("Likely scorers (recent form, squad-agnostic)")
        sc1, sc2 = st.columns(2)
        sc1.caption(home)
        sc1.dataframe(likely_scorers(goalscorers, home, eg["home"]), use_container_width=True)
        sc2.caption(away)
        sc2.dataframe(likely_scorers(goalscorers, away, eg["away"]), use_container_width=True)


elif page == "Upcoming fixtures":
    theme.masthead("World Cup 2026 Predictor", "Upcoming fixtures and live schedule")
    theme.eyebrow("Upcoming fixtures")
    st.caption("Source is set in config (default: auto). Without an API key this is the "
               "pre-tournament group draw with already-played games removed, so it cannot show "
               "knockout fixtures. Add a free football-data.org key to pull the live schedule.")

    live_now = get_current_matches(CFG)
    if len(live_now):
        st.subheader("Live now")
        for lv in live_now.itertuples(index=False):
            pred = service.predict_fixture(lv.home_team, lv.away_team, neutral=bool(getattr(lv, "neutral", True)))
            hs, away_s = getattr(lv, "home_score", None), getattr(lv, "away_score", None)
            score = f"{int(hs)}-{int(away_s)}" if pd.notna(hs) and pd.notna(away_s) else "in play"
            p = pred["prob"]
            st.markdown(
                f"**{lv.home_team} {score} {lv.away_team}**  ·  pre-match "
                f"{p['home']*100:.0f}% / {p['draw']*100:.0f}% / {p['away']*100:.0f}%"
            )
            lineups = get_match_lineups(CFG, getattr(lv, "match_id", None))
            if lineups:
                with st.expander(f"Lineups: {lv.home_team} vs {lv.away_team}"):
                    lc1, lc2 = st.columns(2)
                    for col, side_key in ((lc1, "home"), (lc2, "away")):
                        info = lineups[side_key]
                        col.caption(f"{info['team']} ({info['formation'] or 'XI'})")
                        col.write("  ·  ".join(info["lineup"]) if info["lineup"] else "Not announced")
        st.divider()

    if st.button("Predict upcoming fixtures", type="primary"):
        with st.spinner("Predicting fixtures..."):
            fixtures = get_upcoming_fixtures(CFG)
            if "date" in fixtures.columns:
                fixtures = fixtures.sort_values("date")
            rows = []
            if len(fixtures) == 0:
                st.info("No upcoming fixtures with confirmed teams yet. Knockout matches appear "
                        "once both teams are decided (needs the live football-data source).")
            for fx in fixtures.itertuples(index=False):
                neutral = bool(getattr(fx, "neutral", True))
                pred = service.predict_fixture(fx.home_team, fx.away_team, neutral=neutral)
                eg = pred["expected_goals"]
                rows.append({
                    "Kickoff (Paris)": format_kickoff(getattr(fx, "date", "")),
                    "Stage": str(getattr(fx, "stage", "")).replace("_", " ").title(),
                    "Home": pred["home_team"],
                    "Away": pred["away_team"],
                    "Home win": f'{pred["prob"]["home"] * 100:.0f}%',
                    "Draw": f'{pred["prob"]["draw"] * 100:.0f}%',
                    "Away win": f'{pred["prob"]["away"] * 100:.0f}%',
                    "Likely score": f'{pred["predicted_score"]["home"]}-{pred["predicted_score"]["away"]}',
                    "Avg goals": f'{eg["home"]:.1f} - {eg["away"]:.1f}',
                    "Confidence": f'{pred["confidence"]:.0f}%',
                })
            st.session_state["fixtures_table"] = pd.DataFrame(rows)
    if "fixtures_table" in st.session_state:
        st.caption("Kickoff in French time (Europe/Paris). 'Likely score' is the most probable "
                   "scoreline; 'Avg goals' is the expected goals per side.")
        st.dataframe(st.session_state["fixtures_table"], use_container_width=True, height=560, hide_index=True)


elif page == "Team comparison":
    theme.masthead("World Cup 2026 Predictor", "Head-to-head strength and Elo standings")
    theme.eyebrow("Team comparison")
    state = service.team_state
    col1, col2 = st.columns(2)
    team_a = col1.selectbox("Team A", teams, index=teams.index("Brazil") if "Brazil" in teams else 0)
    team_b = col2.selectbox("Team B", teams, index=teams.index("France") if "France" in teams else 1)

    rows = []
    for team in (team_a, team_b):
        if team in state.index:
            s = state.loc[team]
            rows.append({
                "Team": team,
                "Elo": round(s["elo"], 0),
                "Form pts (last 10)": round(s["form_points_10"], 2),
                "Goals for (last 10)": round(s["gf_10"], 2),
                "Goals against (last 10)": round(s["ga_10"], 2),
                "Win rate (last 10)": round(s["winrate_10"], 2),
                "Recent matches": int(s["n_recent"]),
            })
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("Team"), use_container_width=True)

    ratings = load_processed("elo_ratings.csv")
    if len(ratings):
        ratings.columns = ["team", "elo"]
        st.subheader("Top 20 by Elo rating")
        st.dataframe(ratings.head(20).reset_index(drop=True), use_container_width=True)


elif page == "Tournament simulation":
    theme.masthead("World Cup 2026 Predictor", "Monte Carlo title-odds simulation")
    theme.eyebrow("Tournament simulation")
    st.caption("Monte Carlo over the group draw in config/wc2026_groups.yaml. "
               "Knockout bracket is seeded by group performance (see methodology).")
    n_sims = st.slider("Simulations", 500, 20000, 5000, step=500)
    if st.button("Run simulation", type="primary"):
        groups = load_groups(CFG)
        simulator = TournamentSimulator(
            service.goal_model, groups,
            host_teams=CFG["simulation"]["host_teams"],
            max_goals=CFG["goal_model"]["max_goals"],
            seed=CFG["project"]["random_seed"],
        )
        with st.spinner(f"Running {n_sims} simulations..."):
            table = simulator.run(n_sims)
        st.session_state["sim_table"] = table

    if "sim_table" in st.session_state:
        table = st.session_state["sim_table"]
        top = table.head(15)
        order = list(top.index[::-1])
        vals = list(top["P_win"][::-1])
        fig = go.Figure(go.Bar(
            x=vals, y=order, orientation="h",
            marker_color=theme.PRIMARY,
            text=[f"{v:.1f}%" for v in vals], textposition="outside",
            textfont=dict(size=11, color=theme.INK_MUTED),
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        ))
        fig.update_layout(xaxis_title="Title probability (%)",
                          title="Most likely champions (top 15)")
        theme.style_fig(fig, height=460, legend=False)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(table, use_container_width=True)
