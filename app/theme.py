"""Design system for the World Cup 2026 dashboard — "Floodlit Duel".

The organising idea: every prediction is a contest between two sides, which is
exactly what the model computes (home / draw / away). So the identity is a duel,
not a single brand colour:

    Home  → electric blue      Away → clay vermilion      Draw → graphite

...set in floodlit-navy ink on cool chalk paper. Forecasts read like a stadium
scoreboard: every headline figure is monospaced (IBM Plex Mono). The signature
element is the **Fixture Rail** — a blue│graphite│clay probability bar that is
the match hero and recurs as a hairline divider, so the page is unmistakably this.

    import theme
    theme.apply()                              # inject CSS (after set_page_config)
    theme.masthead("Title", "subtitle")        # navy brand plate + tri-colour rail
    theme.fixture_card(home, away, prob, conf)  # the duel hero (match page)
    theme.style_fig(fig)                        # consistent Plotly styling
"""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

# --- Design tokens -----------------------------------------------------------
INK = "#0B1F3A"          # Pitch Ink — floodlit navy (text, masthead)
INK_2 = "#13294B"        # secondary navy for the masthead gradient
CHALK = "#F4F5F7"        # cool paper canvas
SURFACE = "#FFFFFF"
LINE = "#DDE2E8"         # hairline rules
INK_MUTED = "#5B6676"    # secondary text / axes
ON_INK_MUTED = "#9FB0C9" # muted text on the navy plate

# The duel.
HOME = "#1D4ED8"         # electric blue — home side / primary
HOME_BRIGHT = "#3B82F6"  # brighter blue for rails on dark navy
AWAY = "#E0602E"         # clay vermilion — away side / accent
DRAW = "#64748B"         # graphite — the draw
DRAW_ON_INK = "#7C8699"  # lighter graphite, visible on navy

GRASS = "#2F7D58"        # pitch green — confidence / positive signal ONLY
DESTRUCTIVE = "#C0392B"

PRIMARY = HOME           # back-compat alias used by chart code

# Model series (grouped comparison charts).
MODEL_COLORS = {
    "Ensemble": HOME,
    "Goal model": HOME_BRIGHT,
    "Classifier": AWAY,
}

DISPLAY = "'Bricolage Grotesque', system-ui, sans-serif"
BODY = "'Hanken Grotesk', system-ui, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, monospace"
FONT = BODY  # back-compat alias used by chart code

# --- Radius scale (one documented system) ------------------------------------
# Containers step down by size; controls share one value; pills are fully round.
# Thin rails use the pill radius so their ends round cleanly. Nothing else.
R_PLATE = "16px"   # masthead hero plate — the single largest surface
R_CARD = "12px"    # cards & surfaces: fixture card, metric, dataframe
R_CTRL = "8px"     # interactive controls: buttons, alerts, the mark chip
R_PILL = "999px"   # pills, badges, conf chip, eyebrow tick, and the rails


# --- CSS ---------------------------------------------------------------------
_CSS = f"""
<style>
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1320px; }}

/* Display headings in Bricolage, tightened. */
h1, h2, h3 {{ font-family: {DISPLAY}; color: {INK}; letter-spacing: -0.02em; font-weight: 800; }}
h1 {{ font-size: 1.9rem; }}
h2 {{ font-size: 1.3rem; }}
h3 {{ font-size: 1.05rem; }}

/* --- Masthead: the navy brand plate --------------------------------------- */
.wc-plate {{
    position: relative; overflow: hidden;
    padding: 1.15rem 1.5rem 1.35rem;
    margin: 0 0 0.4rem 0;
    background: linear-gradient(135deg, {INK_2} 0%, {INK} 70%, #081729 100%);
    border-radius: {R_PLATE};
    box-shadow: 0 10px 30px -16px rgba(11, 31, 58, 0.7);
}}
.wc-plate .wc-row {{ display: flex; align-items: center; gap: 0.9rem; }}
.wc-plate .wc-mark {{
    flex: 0 0 auto; width: 40px; height: 40px; border-radius: {R_CTRL};
    display: grid; place-items: center;
    background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.18);
}}
.wc-plate .wc-title {{
    font-family: {DISPLAY}; font-weight: 800; color: #fff;
    font-size: clamp(1.5rem, 2.2vw, 2rem); line-height: 1.0; letter-spacing: -0.03em;
}}
.wc-plate .wc-sub {{ color: {ON_INK_MUTED}; font-size: 0.9rem; margin-top: 3px; }}
.wc-plate .wc-badge {{
    margin-left: auto; align-self: flex-start;
    font-family: {MONO}; font-weight: 600; font-size: 0.66rem;
    text-transform: uppercase; letter-spacing: 0.14em; color: #CFE0FF;
    padding: 5px 10px; border-radius: {R_PILL};
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.16);
    white-space: nowrap;
}}

/* --- The Fixture Rail (signature) ----------------------------------------- */
.wc-rail {{ display: flex; gap: 2px; height: 12px; border-radius: {R_PILL}; overflow: hidden; }}
.wc-rail > span {{ display: block; height: 100%; }}
/* thin tri-colour version used as a divider strip */
.wc-railstrip {{ display: flex; height: 4px; border-radius: {R_PILL}; overflow: hidden; margin: 0.1rem 0 1.2rem; }}
.wc-railstrip > span {{ display: block; height: 100%; }}

/* --- Fixture card: the duel hero ------------------------------------------ */
.wc-fix {{
    background: {SURFACE}; border: 1px solid {LINE}; border-radius: {R_CARD};
    padding: 1.1rem 1.3rem 1.2rem; margin: 0.2rem 0 0.4rem;
    box-shadow: 0 1px 2px rgba(11,31,58,0.04);
}}
.wc-fix .wc-fix-top {{
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.85rem;
}}
.wc-fix .wc-kicker {{
    font-family: {MONO}; font-weight: 600; font-size: 0.68rem;
    text-transform: uppercase; letter-spacing: 0.16em; color: {INK_MUTED};
}}
.wc-fix .wc-conf {{
    font-family: {MONO}; font-weight: 600; font-size: 0.74rem; color: {INK};
    padding: 3px 9px; border: 1px solid {LINE}; border-radius: {R_PILL};
}}
.wc-fix .wc-conf b {{ color: {GRASS}; }}
.wc-fix .wc-teams {{
    display: grid; grid-template-columns: 1fr auto 1fr; align-items: end;
    gap: 0.8rem; margin-bottom: 0.85rem;
}}
.wc-fix .wc-team {{ font-family: {DISPLAY}; font-weight: 700; font-size: clamp(1.1rem,1.7vw,1.5rem); line-height: 1.05; color: {INK}; }}
.wc-fix .wc-team.home {{ text-align: left; border-bottom: 3px solid {HOME}; padding-bottom: 4px; }}
.wc-fix .wc-team.away {{ text-align: right; border-bottom: 3px solid {AWAY}; padding-bottom: 4px; }}
.wc-fix .wc-split {{
    font-family: {MONO}; font-weight: 600; font-size: clamp(1.25rem,1.8vw,1.65rem);
    color: {INK}; white-space: nowrap; letter-spacing: -0.01em;
}}
.wc-fix .wc-split .sep {{ color: {LINE}; padding: 0 0.18em; }}
.wc-fix .wc-split .h {{ color: {HOME}; }}
.wc-fix .wc-split .a {{ color: {AWAY}; }}
.wc-fix .wc-legend {{
    display: flex; justify-content: space-between; margin-top: 0.5rem;
    font-family: {MONO}; font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.1em;
}}
.wc-fix .wc-legend .h {{ color: {HOME}; }}
.wc-fix .wc-legend .d {{ color: {INK_MUTED}; }}
.wc-fix .wc-legend .a {{ color: {AWAY}; }}

/* --- Eyebrow (telemetry-style section label) ------------------------------ */
.wc-eyebrow {{
    font-family: {MONO}; font-weight: 600; font-size: 0.7rem;
    text-transform: uppercase; letter-spacing: 0.14em; color: {INK_MUTED};
    margin: 0.6rem 0 0.5rem;
    display: flex; align-items: center; gap: 0.5rem;
}}
.wc-eyebrow::before {{ content: ""; width: 16px; height: 3px; border-radius: {R_PILL}; background: {HOME}; }}

/* --- Metric cards: scoreboard digits -------------------------------------- */
[data-testid="stMetric"] {{
    background: {SURFACE}; border: 1px solid {LINE}; border-radius: {R_CARD};
    padding: 0.8rem 1rem;
    transition: box-shadow 160ms ease, border-color 160ms ease;
}}
[data-testid="stMetric"]:hover {{ box-shadow: 0 8px 20px -12px rgba(11,31,58,0.3); border-color: #C5CDD8; }}
[data-testid="stMetricLabel"] {{
    color: {INK_MUTED}; font-size: 0.72rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.06em;
}}
[data-testid="stMetricValue"] {{
    font-family: {MONO}; font-weight: 600; color: {INK};
    letter-spacing: -0.02em; font-variant-numeric: tabular-nums;
}}

/* --- Buttons -------------------------------------------------------------- */
.stButton > button, .stDownloadButton > button {{
    border-radius: {R_CTRL}; font-weight: 600; cursor: pointer;
    transition: background 150ms ease, box-shadow 150ms ease, transform 80ms ease;
}}
.stButton > button:active, .stDownloadButton > button:active {{ transform: translateY(1px); }}

/* --- Sidebar / tables / alerts -------------------------------------------- */
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: {R_CARD}; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: {R_CTRL}; }}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ transition: none !important; animation: none !important; }}
}}
</style>
"""

_MARK = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9"/>'
    '<path d="M12 7.5l3.8 2.8-1.5 4.5h-4.6l-1.5-4.5L12 7.5z"/>'
    '<path d="M12 3v4.5M19.6 9.9l-4.3 3.1M16.7 17.3H7.3M4.4 9.9l4.3 3.1"/></svg>'
)


def apply() -> None:
    """Inject the global stylesheet. Call once, right after set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def masthead(title: str, subtitle: str, badge: str = "WC 2026 · 48 NATIONS") -> None:
    """Navy brand plate, closed by the tri-colour Fixture Rail strip."""
    st.markdown(
        f'<div class="wc-plate"><div class="wc-row">'
        f'<div class="wc-mark">{_MARK}</div>'
        f'<div><div class="wc-title">{html.escape(title)}</div>'
        f'<div class="wc-sub">{html.escape(subtitle)}</div></div>'
        f'<span class="wc-badge">{html.escape(badge)}</span>'
        f'</div></div>'
        f'<div class="wc-railstrip">'
        f'<span style="flex:1;background:{HOME}"></span>'
        f'<span style="flex:1;background:{DRAW}"></span>'
        f'<span style="flex:1;background:{AWAY}"></span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def fixture_card(home: str, away: str, prob: dict, confidence) -> None:
    """The duel hero: matchup, scoreboard split, and the Fixture Rail."""
    h, d, a = prob["home"] * 100, prob["draw"] * 100, prob["away"] * 100
    st.markdown(
        f'<div class="wc-fix">'
        f'<div class="wc-fix-top">'
        f'<span class="wc-kicker">Matchday forecast</span>'
        f'<span class="wc-conf">CONF&nbsp;<b>{int(round(float(confidence)))}</b></span>'
        f'</div>'
        f'<div class="wc-teams">'
        f'<span class="wc-team home">{html.escape(home)}</span>'
        f'<span class="wc-split"><span class="h">{h:.0f}</span>'
        f'<span class="sep">·</span><span>{d:.0f}</span>'
        f'<span class="sep">·</span><span class="a">{a:.0f}</span></span>'
        f'<span class="wc-team away">{html.escape(away)}</span>'
        f'</div>'
        f'<div class="wc-rail">'
        f'<span style="width:{h:.2f}%;background:{HOME}"></span>'
        f'<span style="width:{d:.2f}%;background:{DRAW}"></span>'
        f'<span style="width:{a:.2f}%;background:{AWAY}"></span>'
        f'</div>'
        f'<div class="wc-legend">'
        f'<span class="h">{html.escape(home)} win</span>'
        f'<span class="d">Draw</span>'
        f'<span class="a">{html.escape(away)} win</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def eyebrow(text: str) -> None:
    """Telemetry-style section label with a leading home-blue tick."""
    st.markdown(f'<p class="wc-eyebrow">{html.escape(text)}</p>', unsafe_allow_html=True)


# --- Plotly styling ----------------------------------------------------------
def style_fig(fig: go.Figure, *, height: int | None = None, legend: bool = True) -> go.Figure:
    """House chart style: Hanken body, mono scoreboard tick figures, chalk grid."""
    mono_ticks = dict(family=MONO, color=INK_MUTED, size=12)
    fig.update_layout(
        font=dict(family=BODY, size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40, b=8),
        hoverlabel=dict(font=dict(family=MONO, size=12, color=INK), bgcolor=SURFACE, bordercolor=LINE),
        colorway=[HOME, AWAY, HOME_BRIGHT, DRAW, GRASS],
    )
    if height is not None:
        fig.update_layout(height=height)
    if legend:
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0, yanchor="bottom",
                                      font=dict(family=MONO, size=11, color=INK_MUTED),
                                      bgcolor="rgba(0,0,0,0)"))
    else:
        fig.update_layout(showlegend=False)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE, ticks="outside",
                     tickcolor=LINE, tickfont=mono_ticks, title_font=dict(color=INK_MUTED, size=12))
    fig.update_yaxes(showgrid=True, gridcolor="#EDF0F4", zeroline=False, linecolor="rgba(0,0,0,0)",
                     tickfont=mono_ticks, title_font=dict(color=INK_MUTED, size=12))
    return fig
