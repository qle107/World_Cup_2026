# Design System Master File

> **LOGIC:** When building a specific page, first check `design-system/pages/[page-name].md`.
> If that file exists, its rules **override** this Master file.
> If not, strictly follow the rules below.

---

**Project:** World Cup 2026 Predictor
**Generated:** 2026-06-26 02:13:13
**Category:** Analytics Dashboard

---

## Global Rules

### Color Palette

> Canonical source: `app/theme.py` constants + `.streamlit/config.toml`. This is the
> **"Floodlit Duel"** palette as built. The table below reflects the live tokens, not
> the original generator defaults.

| Role | Hex | `theme.py` const | Notes |
|------|-----|------------------|-------|
| Primary / Home | `#1D4ED8` | `HOME` | Electric blue. Home side, primary actions, focus, selected. |
| Home bright | `#3B82F6` | `HOME_BRIGHT` | Brighter blue for rails on dark navy, second chart series. |
| Accent / Away | `#E0602E` | `AWAY` | Clay vermilion. Away side, accent. One accent role only. |
| Draw | `#64748B` | `DRAW` | Graphite. The draw outcome. |
| On Primary | `#FFFFFF` | `SURFACE` | Text on blue, surfaces. |
| Background | `#F4F5F7` | `CHALK` | Cool chalk paper canvas. |
| Foreground / text | `#0B1F3A` | `INK` | Pitch Ink, floodlit navy. |
| Masthead gradient | `#13294B` | `INK_2` | Secondary navy for the brand plate. |
| Muted text / axes | `#5B6676` | `INK_MUTED` | Secondary text, chart axes. |
| Border | `#DDE2E8` | `LINE` | Hairline rules. |
| Positive | `#2F7D58` | `GRASS` | Pitch green. Confidence / positive signal ONLY. |
| Destructive | `#C0392B` | `DESTRUCTIVE` | Warnings, errors. |

**Color Notes:** The accent is the **duel**, not a single colour: Home blue vs Away clay
vermilion vs Draw graphite, on floodlit-navy ink over cool chalk paper. The data triad
(Home / Draw / Away) is colour-blind-safe and deliberately not red/green. Green and red are
reserved as single-purpose semantics (confidence, destructive) and never used for outcomes.

### Typography

- **Display / Headings:** Bricolage Grotesque (weights 700, 800)
- **Body:** Hanken Grotesk (weights 400, 500, 600, 700)
- **Data / numerals:** IBM Plex Mono (weights 500, 600) — scoreboard digits, headline figures, chart ticks only
- **Mood:** stadium scoreboard, data, analytics, precise, distinctive
- **Where loaded:** `[[theme.fontFaces]]` blocks in `.streamlit/config.toml`; mirrored as `DISPLAY` / `BODY` / `MONO` constants in `app/theme.py`.

**Google Fonts:** [Bricolage Grotesque + Hanken Grotesk + IBM Plex Mono](https://fonts.google.com/share?selection.family=Bricolage+Grotesque:opsz,wght@12..96,200..800|Hanken+Grotesk:wght@400;500;600;700|IBM+Plex+Mono:wght@500;600)

### Spacing Variables

| Token | Value | Usage |
|-------|-------|-------|
| `--space-xs` | `4px` / `0.25rem` | Tight gaps |
| `--space-sm` | `8px` / `0.5rem` | Icon gaps, inline spacing |
| `--space-md` | `16px` / `1rem` | Standard padding |
| `--space-lg` | `24px` / `1.5rem` | Section padding |
| `--space-xl` | `32px` / `2rem` | Large gaps |
| `--space-2xl` | `48px` / `3rem` | Section margins |
| `--space-3xl` | `64px` / `4rem` | Hero padding |

### Shadow Depths

| Level | Value | Usage |
|-------|-------|-------|
| `--shadow-sm` | `0 1px 2px rgba(0,0,0,0.05)` | Subtle lift |
| `--shadow-md` | `0 4px 6px rgba(0,0,0,0.1)` | Cards, buttons |
| `--shadow-lg` | `0 10px 15px rgba(0,0,0,0.1)` | Modals, dropdowns |
| `--shadow-xl` | `0 20px 25px rgba(0,0,0,0.15)` | Hero images, featured cards |

### Radius Scale

One documented scale, four tiers. Every corner on the page maps to exactly one of these —
no ad-hoc in-between values. Canonical source: `R_*` constants in `app/theme.py`.

| Token | `theme.py` | Value | Usage |
|-------|-----------|-------|-------|
| Plate | `R_PLATE` | `16px` | The masthead hero plate — the single largest surface. |
| Card | `R_CARD` | `12px` | Cards & surfaces: fixture card, metric tiles, dataframe. |
| Control | `R_CTRL` | `8px` | Interactive controls: buttons, alerts, the mark chip. Matches Streamlit `baseRadius = "medium"` so native widgets align. |
| Pill | `R_PILL` | `999px` | Pills & badges (conf chip, masthead badge), the eyebrow tick, and the Fixture Rails (rounded ends). |

---

## Component Specs

### Buttons

> Reference templates for a raw-HTML build. The live app renders these as native
> Streamlit widgets styled in `app/theme.py`; hexes below use the as-built tokens.

```css
/* Primary Button — Home blue */
.btn-primary {
  background: #1D4ED8;   /* theme.HOME */
  color: white;
  padding: 12px 24px;
  border-radius: 9px;
  font-weight: 600;
  transition: all 200ms ease;
  cursor: pointer;
}

.btn-primary:hover {
  opacity: 0.9;
  transform: translateY(-1px);
}

/* Secondary Button */
.btn-secondary {
  background: transparent;
  color: #1D4ED8;        /* theme.HOME */
  border: 2px solid #1D4ED8;
  padding: 12px 24px;
  border-radius: 9px;
  font-weight: 600;
  transition: all 200ms ease;
  cursor: pointer;
}
```

### Cards

```css
.card {
  background: #FFFFFF;      /* theme.SURFACE */
  border: 1px solid #DDE2E8; /* theme.LINE */
  border-radius: 14px;
  padding: 24px;
  box-shadow: var(--shadow-md);
  transition: all 200ms ease;
  cursor: pointer;
}

.card:hover {
  box-shadow: var(--shadow-lg);
  transform: translateY(-2px);
}
```

### Inputs

```css
.input {
  padding: 12px 16px;
  border: 1px solid #DDE2E8;  /* theme.LINE */
  border-radius: 10px;
  font-size: 16px;
  transition: border-color 200ms ease;
}

.input:focus {
  border-color: #1D4ED8;       /* theme.HOME */
  outline: none;
  box-shadow: 0 0 0 3px #1D4ED820;
}
```

### Modals

```css
.modal-overlay {
  background: rgba(0, 0, 0, 0.5);
  backdrop-filter: blur(4px);
}

.modal {
  background: white;
  border-radius: 16px;
  padding: 32px;
  box-shadow: var(--shadow-xl);
  max-width: 500px;
  width: 90%;
}
```

---

## Style Guidelines

**Style:** Data-Dense Dashboard

**Keywords:** Multiple charts/widgets, data tables, KPI cards, minimal padding, grid layout, space-efficient, maximum data visibility

**Best For:** Business intelligence dashboards, financial analytics, enterprise reporting, operational dashboards, data warehousing

**Key Effects:** Hover tooltips, chart zoom on click, row highlighting on hover, smooth filter animations, data loading spinners

### Page Pattern

**Pattern Name:** Real-Time / Operations Landing

- **Conversion Strategy:** For ops/security/iot products. Demo or sandbox link. Trust signals.
- **CTA Placement:** Primary CTA in nav + After metrics
- **Section Order:** 1. Hero (product + live preview or status), 2. Key metrics/indicators, 3. How it works, 4. CTA (Start trial / Contact)

---

## Anti-Patterns (Do NOT Use)

- ❌ Ornate design
- ❌ No filtering

### Additional Forbidden Patterns

- ❌ **Emojis as icons** — Use SVG icons (Heroicons, Lucide, Simple Icons)
- ❌ **Missing cursor:pointer** — All clickable elements must have cursor:pointer
- ❌ **Layout-shifting hovers** — Avoid scale transforms that shift layout
- ❌ **Low contrast text** — Maintain 4.5:1 minimum contrast ratio
- ❌ **Instant state changes** — Always use transitions (150-300ms)
- ❌ **Invisible focus states** — Focus states must be visible for a11y

---

## Pre-Delivery Checklist

Before delivering any UI code, verify:

- [ ] No emojis used as icons (use SVG instead)
- [ ] All icons from consistent icon set (Heroicons/Lucide)
- [ ] `cursor-pointer` on all clickable elements
- [ ] Hover states with smooth transitions (150-300ms)
- [ ] Light mode: text contrast 4.5:1 minimum
- [ ] Focus states visible for keyboard navigation
- [ ] `prefers-reduced-motion` respected
- [ ] Responsive: 375px, 768px, 1024px, 1440px
- [ ] No content hidden behind fixed navbars
- [ ] No horizontal scroll on mobile

---

## As-Built Reconciliation (Streamlit implementation)

This project renders in **Streamlit 1.58 + Plotly**, not raw HTML/CSS. The tokens above
are the design source of truth; the rules below record where the live build intentionally
deviates and where each token actually lives. Keep this section in sync when editing the theme.

**Where the tokens live**
- `.streamlit/config.toml` — native theme (colours, fonts via `[[theme.fontFaces]]`, radius, borders).
- `app/theme.py` — design tokens as Python constants + injected CSS + Plotly `style_fig()` helper.
- `app/dashboard.py` — consumes `theme.apply()`, `theme.masthead()`, `theme.fixture_card()`, `theme.eyebrow()`, `theme.style_fig()`.
- `app/assets/favicon.svg` — the brand mark, used as the page icon (not an emoji).

**Intentional deviations from the original generated defaults**

The generator first proposed a Fira Code / Fira Sans + amber-accent analytics theme. The
as-built "Floodlit Duel" identity replaced it wholesale. Recorded here so the history is clear:

| Token | Generated default | As-built ("Floodlit Duel") | Reason |
|-------|-------------------|----------------------------|--------|
| Heading font | Fira Code | **Bricolage Grotesque** (`DISPLAY`) | Distinctive grotesque display; Fira Code (mono) demoted to numerals only. |
| Body font | Fira Sans | **Hanken Grotesk** (`BODY`) | Cleaner humanist body for a data tool. |
| Numerals / mono | (unspecified) | **IBM Plex Mono** (`MONO`) | Scoreboard digits and chart ticks read as a stadium readout. |
| Foreground / body text | `#1E3A8A` (blue) | `#0B1F3A` floodlit navy (`theme.INK`) | Pure-blue body text reads poorly for a data tool; deep navy is calmer and higher AA contrast. |
| Border | `#DBEAFE` (blue-100) | `#DDE2E8` (`theme.LINE`) | Neutral separators read calmer than tinted ones in a dense grid. |
| Accent / Away | amber `#D97706` | clay vermilion `#E0602E` (`theme.AWAY`) | The accent role is the *away side* of the duel; vermilion pairs with home blue more distinctively than amber. |
| Primary button | amber `#D97706` | blue `#1D4ED8` (Streamlit `primaryColor` = `theme.HOME`) | Primary actions use Home blue. One accent role, not two. |

**Semantic data colours** (charts) — a colour-blind-safe triad, deliberately not red/green:
- Home win → `#1D4ED8` (`theme.HOME`)
- Draw → `#64748B` graphite (`theme.DRAW`)
- Away win → `#E0602E` clay vermilion (`theme.AWAY`)

**Signature elements**
- **Masthead plate** (`theme.masthead`) — navy gradient brand plate closed by the tri-colour Fixture Rail strip.
- **Fixture Rail** (`theme.fixture_card`) — the blue│graphite│clay probability bar; the match hero, and recurs as a hairline divider.
- **Eyebrow** (`theme.eyebrow`) — telemetry-style mono section label with a leading home-blue tick. Use at most one or two per page.

**Effects mapping** — the generated effects translate to Streamlit as: hover tooltips →
Plotly unified hover; row highlighting → native `st.dataframe`; KPI cards → CSS on
`[data-testid="stMetric"]`; loading spinners → `st.spinner`. `prefers-reduced-motion` is
honoured by a media query in `theme.py`.

> Mobile/responsive checklist items apply loosely — Streamlit dashboards are desktop-first
> and reflow automatically; verify the 4-column metric rows stack acceptably at ~768px.
