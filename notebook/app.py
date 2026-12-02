"""
Chicago Crime Analytics Dashboard (2025)
========================================
Single-file Streamlit application.  Run with:   streamlit run app.py

Layout of this file
-------------------
1. Configuration & constants
2. Data loading (cached, read-only) and filtering helpers
3. Theme / CSS
4. Small UI + chart helpers
5. Sidebar (filters inside a form -> Apply / Reset)
6. Header, KPI cards, automatic insights
7. Tabs: Overview | Patterns | Geographic | Arrest & Domestic | Data Explorer
8. Footer

Notes
-----
* The CSV on disk is never modified.  All cleaning happens in memory.
* The cached DataFrame is shared and must be treated as READ-ONLY.
* Every number shown is computed from the filtered data - nothing is hard-coded.
* The data are *reported incidents*; descriptive charts do not prove causation.
"""

from __future__ import annotations

import html
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Chicago Crime Analytics",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_FILENAME = "crime.csv"

# Columns we actually need (drops X/Y coordinate, Location, Updated On, Year to save memory)
USECOLS = [
    "ID", "Case Number", "Date", "Block", "IUCR", "Primary Type", "Description",
    "Location Description", "Arrest", "Domestic", "Beat", "District", "Ward",
    "Community Area", "FBI Code", "Latitude", "Longitude",
]
CATEGORY_COLS = [
    "Block", "IUCR", "Primary Type", "Description", "Location Description", "FBI Code",
]
SEARCH_COLS = ["Primary Type", "Description", "Location Description", "Block"]

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Rough bounding box around the City of Chicago; points outside are treated as invalid.
CHI_LAT = (41.60, 42.10)
CHI_LON = (-87.95, -87.50)
CHI_CENTER = {"lat": 41.84, "lon": -87.68}

DEFAULT_TABLE_COLS = [
    "Date", "Primary Type", "Description", "Location Description",
    "Block", "District", "Arrest", "Domestic",
]


# ----------------------------------------------------------------------------
# 2. DATA LAYER
# ----------------------------------------------------------------------------
def _find_data_file() -> Path | None:
    here = Path(__file__).resolve().parent

    possible_paths = [
        here / "data" / DATA_FILENAME,
        here / DATA_FILENAME,
        here.parent / "data" / DATA_FILENAME,
        Path.cwd() / "data" / DATA_FILENAME,
        Path.cwd() / DATA_FILENAME,
    ]

    for candidate in possible_paths:
        if candidate.is_file():
            return candidate

    return None


def _to_bool(series: pd.Series) -> pd.Series:
    """Robustly convert true/false-like columns to bool."""
    if series.dtype == bool:
        return series
    mapped = series.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    return mapped.fillna(False).astype(bool)


@st.cache_resource(show_spinner="Loading Chicago 2025 crime records ...")
def load_data(path_str: str, mtime: float):
    """
    Read and prepare the dataset ONCE per file version.

    Returns (DataFrame, meta).  The DataFrame is shared between sessions, so it
    must never be mutated elsewhere.  `mtime` only exists to invalidate the cache
    when the CSV changes.
    """
    raw = pd.read_csv(path_str, usecols=lambda c: c in USECOLS, low_memory=False)
    meta = {"raw_rows": len(raw)}

    # --- dates: explicit format is faster and unambiguous ---------------------
    parsed = pd.to_datetime(raw["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    if parsed.isna().mean() > 0.5:  # different export format -> fall back to inference
        parsed = pd.to_datetime(raw["Date"], errors="coerce")
    raw["Date"] = parsed

    # --- drop rows we cannot analyse at all -----------------------------------
    keep = raw["Date"].notna() & raw["Primary Type"].notna()
    meta["dropped_rows"] = int((~keep).sum())
    df = raw.loc[keep].reset_index(drop=True)
    del raw

    # --- booleans ---------------------------------------------------------------
    df["Arrest"] = _to_bool(df["Arrest"])
    df["Domestic"] = _to_bool(df["Domestic"])

    # --- numbers ------------------------------------------------------------------
    for col in ("Latitude", "Longitude", "Ward", "Community Area"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["District"] = pd.to_numeric(df["District"], errors="coerce").astype("Int16")
    df["Beat"] = pd.to_numeric(df["Beat"], errors="coerce").astype("Int32")

    # --- invalid coordinates -> NaN (in memory only) ---------------------------------
    lat, lon = df["Latitude"], df["Longitude"]
    bad = lat.notna() & lon.notna() & (
        ~lat.between(*CHI_LAT) | ~lon.between(*CHI_LON) | ((lat == 0) & (lon == 0))
    )
    half_missing = lat.isna() ^ lon.isna()
    meta["invalid_coords"] = int(bad.sum() + half_missing.sum())
    df.loc[bad | half_missing, ["Latitude", "Longitude"]] = np.nan

    # --- memory-friendly categories --------------------------------------------------
    for col in CATEGORY_COLS:
        df[col] = df[col].astype("category")
    df["Case Number"] = df["Case Number"].astype(str)

    # --- derived time features (used by many charts) -----------------------------------
    df["Date Only"] = df["Date"].dt.normalize()
    df["Month"] = df["Date"].dt.month.astype("int8")
    df["Hour"] = df["Date"].dt.hour.astype("int8")
    df["Day"] = pd.Categorical(df["Date"].dt.day_name(), categories=DAYS, ordered=True)
    df["Day Type"] = pd.Categorical(
        np.where(df["Date"].dt.dayofweek >= 5, "Weekend", "Weekday"),
        categories=["Weekday", "Weekend"],
    )
    return df, meta


@st.cache_data(show_spinner=False)
def dataset_profile(_df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Column profile for the FULL dataset (computed once)."""
    rows = []
    for col in _df.columns:
        s = _df[col]
        rows.append({
            "Column": col,
            "Type": str(s.dtype),
            "Non-null": int(s.notna().sum()),
            "Missing": int(s.isna().sum()),
            "Unique": int(s.nunique(dropna=True)),
        })
    return pd.DataFrame(rows)


def counts(series: pd.Series) -> pd.Series:
    """value_counts() that never returns unused categories (zero counts)."""
    vc = series.value_counts()
    return vc[vc > 0]


def apply_filters(df: pd.DataFrame, f: dict) -> pd.DataFrame:
    """Apply ALL sidebar filters together using one numpy boolean mask."""
    mask = np.array((df["Date Only"] >= f["start"]) & (df["Date Only"] <= f["end"]), dtype=bool)  # writable copy
    mask &= df["Hour"].between(f["hours"][0], f["hours"][1]).to_numpy()

    if f["cats"]:
        mask &= df["Primary Type"].isin(f["cats"]).to_numpy()
    if f["descs"]:
        mask &= df["Description"].isin(f["descs"]).to_numpy()
    if f["dists"]:
        mask &= df["District"].isin(f["dists"]).to_numpy()
    if f["locs"]:
        mask &= df["Location Description"].isin(f["locs"]).to_numpy()
    if f["days"] and len(f["days"]) < 7:
        mask &= df["Day"].isin(f["days"]).to_numpy()
    if f["arrest"] != "All":
        mask &= (df["Arrest"] == (f["arrest"] == "Arrest")).to_numpy()
    if f["domestic"] != "All":
        mask &= (df["Domestic"] == (f["domestic"] == "Domestic")).to_numpy()

    kw = f["search"].strip()
    if kw:
        hit = np.zeros(len(df), dtype=bool)
        for col in SEARCH_COLS:  # search the (small) category list, then map back to rows
            cats = df[col].cat.categories
            matched = cats[cats.astype(str).str.contains(kw, case=False, regex=False)]
            if len(matched):
                hit |= df[col].isin(matched).to_numpy()
        if len(kw) >= 4:  # case numbers / IDs
            hit |= df["Case Number"].str.contains(kw, case=False, regex=False, na=False).to_numpy()
        mask &= hit

    return df.loc[mask]


# ----------------------------------------------------------------------------
# 3. THEME & CSS
# ----------------------------------------------------------------------------
PALETTES = {
    "dark": {
        "bg": "#0A0F1C", "surface": "#0F1626", "card": "#141C30", "border": "#243049",
        "text": "#E8EEF9", "muted": "#8FA0BF", "accent": "#F5B841", "accent2": "#38BDF8",
        "good": "#34D399", "bad": "#F87171", "template": "plotly_dark",
        "grid": "rgba(143,160,191,0.15)", "map": "carto-darkmatter",
        "heat": ["#141C30", "#3B2F6B", "#B5486B", "#F5B841", "#FFF1C2"],
    },
    "light": {
        "bg": "#F4F6FB", "surface": "#FFFFFF", "card": "#FFFFFF", "border": "#DDE3EE",
        "text": "#0F172A", "muted": "#5B6B88", "accent": "#C77700", "accent2": "#0369A1",
        "good": "#059669", "bad": "#DC2626", "template": "plotly_white",
        "grid": "rgba(15,23,42,0.08)", "map": "carto-positron",
        "heat": ["#FFF7E0", "#FDD98A", "#F59E0B", "#C2410C", "#7C1D0A"],
    },
}
COLORWAY = ["#F5B841", "#38BDF8", "#A78BFA", "#34D399", "#F87171",
            "#F472B6", "#60A5FA", "#FB923C", "#2DD4BF", "#C084FC"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

html, body, .stApp { background: var(--bg) !important; color: var(--text);
  font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
[data-testid="stHeader"] { background: transparent; }
 .block-container { padding: 2rem 2.4rem 3rem 2.4rem; max-width: 1600px; }
/* Give every section room to breathe */
[data-testid="stVerticalBlock"] { gap: 1.15rem; }
[data-testid="stHorizontalBlock"] { gap: 1.2rem; }
[data-testid="stPlotlyChart"] { padding: 0.35rem 0.15rem; }
[data-testid="stVerticalBlockBorderWrapper"] { padding: 1.05rem 1.1rem; margin-bottom: 0.45rem; }
#MainMenu, footer { visibility: hidden; }

[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }

/* ---------- inputs ---------- */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"],
.stTextInput input, .stNumberInput input, .stDateInput input {
  background: var(--card) !important; color: var(--text) !important; border-color: var(--border) !important; }
[data-baseweb="tag"] { background: var(--accent) !important; }
[data-baseweb="tag"] span { color: #101010 !important; font-weight: 600; }
[data-baseweb="popover"] li, [data-baseweb="popover"] ul, [role="listbox"] {
  background: var(--card) !important; color: var(--text) !important; }
[data-baseweb="popover"] li:hover { background: var(--border) !important; }

/* ---------- buttons ---------- */
[data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-primary"],
button[kind="primaryFormSubmit"], button[kind="primary"] {
  background: var(--accent) !important; border: none !important; color: #111 !important; font-weight: 700; }
[data-testid="stBaseButton-secondaryFormSubmit"], [data-testid="stBaseButton-secondary"],
button[kind="secondaryFormSubmit"], button[kind="secondary"], .stDownloadButton button {
  background: transparent !important; border: 1px solid var(--border) !important; color: var(--text) !important; }
button { border-radius: 10px !important; transition: transform .15s ease, box-shadow .15s ease; }
button:hover { transform: translateY(-1px); }

/* ---------- tabs ---------- */
[data-testid="stTabs"] { margin-top: 1.5rem; }
[role="tablist"] { gap: 0.45rem; border-bottom: 1px solid var(--border); padding: 0.25rem 0 0.8rem 0; }
button[data-baseweb="tab"] { background: var(--surface) !important; color: var(--muted) !important;
  border: 1px solid var(--border) !important; border-radius: 11px !important;
  padding: 0.65rem 1.15rem !important; min-height: 2.8rem;
  font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 0.92rem; }
button[data-baseweb="tab"][aria-selected="true"] { color: #101010 !important;
  background: var(--accent) !important; border-color: var(--accent) !important; }
[data-baseweb="tab-highlight"] { display: none !important; }
[data-baseweb="tab-border"] { display: none !important; }

/* ---------- bordered containers = chart cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--border) !important;
  background: var(--card); border-radius: 14px; }

/* ---------- custom components ---------- */
.hero { background: linear-gradient(120deg, var(--card) 0%, var(--surface) 60%, var(--card) 100%);
  border: 1px solid var(--border); border-left: 5px solid var(--accent); border-radius: 16px;
  padding: 28px 34px; margin-bottom: 30px; animation: fadeIn .6s ease both; }
.hero h1 { font-family: 'Space Grotesk', sans-serif; font-size: 2.25rem; margin: 0 0 4px 0; letter-spacing: -0.5px; }
.hero p { margin: 0; color: var(--muted) !important; font-size: 0.95rem; }
.chip { display: inline-block; padding: 3px 11px; margin: 8px 6px 0 0; border-radius: 999px; font-size: 0.78rem;
  border: 1px solid var(--border); color: var(--muted); background: var(--surface); }
.chip b { color: var(--accent); font-weight: 600; }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px 20px;
  height: 100%; animation: fadeIn .5s ease both; transition: transform .2s ease, border-color .2s ease; }
.kpi:hover { transform: translateY(-3px); border-color: var(--accent); }
.kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1.1px; color: var(--muted); }
.kpi-value { font-family: 'Space Grotesk', sans-serif; font-size: 1.85rem; font-weight: 700; color: var(--text);
  line-height: 1.25; overflow-wrap: anywhere; }
.kpi-sub { font-size: 0.78rem; color: var(--muted); }
.sec-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.28rem; font-weight: 600; margin: 16px 0 4px 0; }
.sec-sub { font-size: 0.82rem; color: var(--muted); margin-bottom: 8px; }
.insight { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px;
  font-size: 0.9rem; height: 100%; animation: fadeIn .6s ease both; }
.rank { display: flex; align-items: center; gap: 10px; margin: 9px 0; }
.rank-n { width: 26px; height: 26px; border-radius: 8px; background: var(--accent); color: #111; font-weight: 700;
  display: flex; align-items: center; justify-content: center; font-size: 0.82rem; flex: none; }
.rank-body { flex: 1; min-width: 0; }
.rank-name { font-size: 0.85rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rank-bar { height: 6px; border-radius: 4px; background: var(--border); margin-top: 4px; overflow: hidden; }
.rank-fill { height: 100%; background: linear-gradient(90deg, var(--accent2), var(--accent)); }
.rank-val { font-size: 0.8rem; color: var(--muted); white-space: nowrap; }
.foot { text-align: center; color: var(--muted); font-size: 0.8rem; padding: 26px 0 10px 0;
  border-top: 1px solid var(--border); margin-top: 28px; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
</style>
"""


def inject_theme(name: str) -> dict:
    """Write CSS variables for the chosen theme and return its palette."""
    p = PALETTES[name]
    root = (
        "<style>:root{"
        f"--bg:{p['bg']};--surface:{p['surface']};--card:{p['card']};--border:{p['border']};"
        f"--text:{p['text']};--muted:{p['muted']};--accent:{p['accent']};--accent2:{p['accent2']};"
        "}</style>"
    )
    st.markdown(root + CSS, unsafe_allow_html=True)
    return p


# ----------------------------------------------------------------------------
# 4. UI + CHART HELPERS
# ----------------------------------------------------------------------------
_chart_counter = [0]  # reset on every script run; gives each chart a unique key
# Newer Streamlit uses width="stretch"; older versions use use_container_width=True.
_HAS_WIDTH = {
    "plotly_chart": "width" in inspect.signature(st.plotly_chart).parameters,
    "dataframe": "width" in inspect.signature(st.dataframe).parameters,
}


def esc(x) -> str:
    return html.escape(str(x))


def fmt_hour(h: int) -> str:
    h = int(h)
    return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"


def pct(a: float, b: float) -> float:
    return (a / b * 100.0) if b else 0.0


def show(fig: go.Figure, height: int = 380) -> None:
    """Style a figure for the active theme and render it (works across Streamlit versions)."""
    P = st.session_state["_palette"]
    fig.update_layout(
        template=P["template"], height=height, colorway=COLORWAY,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=P["text"], size=12),
        margin=dict(l=10, r=10, t=48, b=10),
        title=dict(font=dict(family="Space Grotesk, Inter, sans-serif", size=16)),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(gridcolor=P["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=P["grid"], zeroline=False)
    _chart_counter[0] += 1
    key = f"chart_{_chart_counter[0]}"
    if _HAS_WIDTH["plotly_chart"]:
        st.plotly_chart(fig, width="stretch", key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(data: pd.DataFrame, height: int = 420) -> None:
    if _HAS_WIDTH["dataframe"]:
        st.dataframe(data, width="stretch", height=height, hide_index=True)
    else:
        st.dataframe(data, use_container_width=True, height=height, hide_index=True)


def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{esc(value)}</div><div class="kpi-sub">{esc(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def section(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="sec-title">{esc(title)}</div><div class="sec-sub">{esc(sub)}</div>',
        unsafe_allow_html=True,
    )


def hbar(data: pd.DataFrame, x: str, y: str, title: str, color: str | None = None,
         hover: dict | None = None, height: int = 420, scale=None):
    """Horizontal ranking bar (largest on top)."""
    P = st.session_state["_palette"]
    fig = px.bar(
        data, x=x, y=y, orientation="h", title=title, color=color,
        color_continuous_scale=scale or [P["accent2"], P["accent"]],
        hover_data=hover,
    )
    fig.update_yaxes(categoryorder="total ascending", title=None)
    fig.update_layout(coloraxis_showscale=bool(color), showlegend=False)
    return fig


def donut(labels, values, title: str):
    fig = go.Figure(go.Pie(
        labels=list(labels), values=list(values), hole=0.58, sort=False,
        textinfo="percent", hovertemplate="%{label}<br>%{value:,} incidents (%{percent})<extra></extra>",
        marker=dict(line=dict(color="rgba(0,0,0,0)", width=0)),
    ))
    fig.update_layout(title=title)
    return fig


def monthly_counts(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Incidents per calendar month across the selected range (zeros included)."""
    periods = pd.period_range(start, end, freq="M")
    s = frame.groupby(frame["Date Only"].dt.to_period("M"), observed=True).size()
    return s.reindex(periods, fill_value=0)


def day_averages(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp):
    """Number of weekday / weekend calendar days inside the selected range."""
    days = pd.date_range(start, end, freq="D")
    n_weekend = int((days.dayofweek >= 5).sum())
    return len(days) - n_weekend, n_weekend


# ----------------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------------
data_path = _find_data_file()
if data_path is None:
    st.error(
        f"**`{DATA_FILENAME}` not found.** Put it in the same folder as `app.py` "
        "(the folder you run `streamlit run app.py` from) and refresh."
    )
    st.stop()

df, meta = load_data(str(data_path), data_path.stat().st_mtime)
DMIN, DMAX = df["Date Only"].min().date(), df["Date Only"].max().date()

# ----------------------------------------------------------------------------
# 5. SIDEBAR
# ----------------------------------------------------------------------------
ALL_CATS = sorted(df["Primary Type"].cat.categories.tolist())
ALL_DESCS = sorted(df["Description"].cat.categories.tolist())
ALL_LOCS = sorted(df["Location Description"].cat.categories.tolist())
ALL_DISTS = sorted(int(d) for d in df["District"].dropna().unique())

FILTER_DEFAULTS = {
    "f_dates": (DMIN, DMAX), "f_cats": [], "f_dists": [], "f_descs": [], "f_locs": [],
    "f_arrest": "All", "f_domestic": "All", "f_days": list(DAYS), "f_hours": (0, 23), "f_search": "",
}


def reset_filters() -> None:
    """Form callback: restore every filter widget to its default."""
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = list(value) if isinstance(value, list) else value


st.sidebar.markdown(
    '<div class="sec-title">🔎 Explore &amp; Filter</div>'
    '<div class="sec-sub">Choose filters, then press Apply. All dashboard sections update together.</div>',
    unsafe_allow_html=True,
)
light = st.sidebar.toggle("☀️ Light theme", value=False)
P = inject_theme("light" if light else "dark")
st.session_state["_palette"] = P

with st.sidebar.form("filter_form"):
    st.markdown("**Time**")
    dates = st.date_input("Date range", value=(DMIN, DMAX), min_value=DMIN, max_value=DMAX, key="f_dates")
    hours = st.slider("Hour range (24h)", 0, 23, (0, 23), key="f_hours")
    days_sel = st.multiselect("Day of week", DAYS, default=DAYS, key="f_days")

    st.markdown("**Crime**")
    cats = st.multiselect("Crime category", ALL_CATS, key="f_cats", placeholder="All categories")
    descs = st.multiselect("Crime description", ALL_DESCS, key="f_descs", placeholder="All descriptions")

    st.markdown("**Place**")
    dists = st.multiselect("Police district", ALL_DISTS, key="f_dists", placeholder="All districts")
    locs = st.multiselect("Location type", ALL_LOCS, key="f_locs", placeholder="All location types")

    st.markdown("**Outcome**")
    arrest_sel = st.selectbox("Arrest status", ["All", "Arrest", "No Arrest"], key="f_arrest")
    dom_sel = st.selectbox("Domestic status", ["All", "Domestic", "Non-Domestic"], key="f_domestic")

    st.markdown("**Search**")
    search = st.text_input("Search description, location, block, case no.", key="f_search")

    b1, b2 = st.columns(2)
    b1.form_submit_button("Apply", type="primary")
    b2.form_submit_button("Reset", on_click=reset_filters)

# Normalise the date widget (it returns 1 value while the user is mid-selection)
if isinstance(dates, (list, tuple)):
    d_start = dates[0] if len(dates) > 0 else DMIN
    d_end = dates[1] if len(dates) > 1 else d_start
else:
    d_start = d_end = dates

filters = {
    "start": pd.Timestamp(d_start), "end": pd.Timestamp(d_end), "hours": tuple(hours),
    "days": list(days_sel), "cats": list(cats), "descs": list(descs), "dists": list(dists),
    "locs": list(locs), "arrest": arrest_sel, "domestic": dom_sel, "search": search or "",
}
fdf = apply_filters(df, filters)
total = len(fdf)

st.sidebar.caption(f"Showing **{total:,}** of **{len(df):,}** records")

# ----------------------------------------------------------------------------
# 6. HEADER + FILTER SUMMARY
# ----------------------------------------------------------------------------
chips = [f"<span class='chip'>Dates <b>{filters['start']:%d %b %Y} – {filters['end']:%d %b %Y}</b></span>"]
if filters["hours"] != (0, 23):
    chips.append(f"<span class='chip'>Hours <b>{filters['hours'][0]:02d}:00–{filters['hours'][1]:02d}:59</b></span>")
if 0 < len(filters["days"]) < 7:
    chips.append(f"<span class='chip'>Days <b>{len(filters['days'])}/7</b></span>")
for label, vals in (("Categories", cats), ("Descriptions", descs), ("Districts", dists), ("Locations", locs)):
    if vals:
        chips.append(f"<span class='chip'>{label} <b>{len(vals)} selected</b></span>")
if arrest_sel != "All":
    chips.append(f"<span class='chip'>Arrest <b>{esc(arrest_sel)}</b></span>")
if dom_sel != "All":
    chips.append(f"<span class='chip'>Domestic <b>{esc(dom_sel)}</b></span>")
if filters["search"].strip():
    chips.append(f"<span class='chip'>Search <b>“{esc(filters['search'].strip())}”</b></span>")
if len(chips) == 1 and (filters["start"].date(), filters["end"].date()) == (DMIN, DMAX):
    chips.append("<span class='chip'><b>No extra filters</b> – showing the full dataset</span>")

st.markdown(
    "<div class='hero'><h1>Chicago Crime Pattern Analytics · 2025</h1>"
    f"<p>Interactive exploration of {len(df):,} reported incidents "
    f"({DMIN:%d %b %Y} – {DMAX:%d %b %Y}). Counts are <i>reported incidents</i>, not all crime that occurred.</p>"
    + "".join(chips) + "</div>",
    unsafe_allow_html=True,
)

if fdf.empty:
    st.warning("No records match the current filters. Adjust them or press **Reset** in the sidebar.")
    st.stop()

# ----------------------------------------------------------------------------
# KPI CARDS
# ----------------------------------------------------------------------------
cat_counts = counts(fdf["Primary Type"])
day_counts = counts(fdf["Day"])
hour_counts = fdf["Hour"].value_counts()
arrest_rate = fdf["Arrest"].mean() * 100
domestic_rate = fdf["Domestic"].mean() * 100
top_crime = str(cat_counts.index[0])
top_day = str(day_counts.idxmax())
peak_hour = int(hour_counts.idxmax())
n_districts = int(fdf["District"].nunique())
mapped = int(fdf["Latitude"].notna().sum())

# Keep the first screen focused: only four headline metrics are shown.
row1 = st.columns(4)
kpi(row1[0], "Reported incidents", f"{total:,}", f"{pct(total, len(df)):.1f}% of all records")
kpi(row1[1], "Arrest rate", f"{arrest_rate:.1f}%", f"{int(fdf['Arrest'].sum()):,} incidents with arrest")
kpi(row1[2], "Domestic incident rate", f"{domestic_rate:.1f}%", f"{int(fdf['Domestic'].sum()):,} domestic-flagged")
kpi(row1[3], "Police districts", f"{n_districts}", f"{mapped:,} incidents with coordinates")

loc_counts = counts(fdf["Location Description"])

# ----------------------------------------------------------------------------
# AUTOMATIC INSIGHTS (all values computed from the filtered data)
# ----------------------------------------------------------------------------
def build_insights(frame: pd.DataFrame) -> list[str]:
    out = []
    n = len(frame)
    out.append(f"🔎 <b>{esc(top_crime.title())}</b> is the most reported category, "
               f"{pct(cat_counts.iloc[0], n):.1f}% of the {n:,} incidents shown.")
    if len(cat_counts) >= 3:
        top3 = pct(cat_counts.iloc[:3].sum(), n)
        out.append(f"📊 The top 3 categories together account for <b>{top3:.1f}%</b> of incidents.")

    mc = monthly_counts(frame, filters["start"], filters["end"])
    if len(mc) >= 2 and mc.max() > 0:
        out.append(f"📅 Reports peak in <b>{mc.idxmax().strftime('%B %Y')}</b> ({int(mc.max()):,}) and are lowest in "
                   f"<b>{mc.idxmin().strftime('%B %Y')}</b> ({int(mc.min()):,}); edge months of a custom range may be partial.")

    out.append(f"🕒 The busiest hour is <b>{fmt_hour(peak_hour)}</b> and the busiest weekday is <b>{top_day}</b> "
               f"(by raw incident count).")

    wd_days, we_days = day_averages(frame, filters["start"], filters["end"])
    if wd_days and we_days:
        wd = int((frame["Day Type"] == "Weekday").sum()) / wd_days
        we = int((frame["Day Type"] == "Weekend").sum()) / we_days
        if wd > 0:
            diff = (we - wd) / wd * 100
            word = "higher" if diff >= 0 else "lower"
            out.append(f"📆 Weekend days average <b>{we:,.0f}</b> incidents vs <b>{wd:,.0f}</b> on weekdays "
                       f"(<b>{abs(diff):.1f}% {word}</b> per day).")

    g = fdf.groupby("Primary Type", observed=True)["Arrest"].agg(["size", "mean"])
    g = g[g["size"] >= 100]
    if len(g):
        best = g["mean"].idxmax()
        out.append(f"🚔 Overall arrest rate is <b>{arrest_rate:.1f}%</b>. Among categories with 100+ incidents, "
                   f"<b>{esc(str(best).title())}</b> has the highest ({g.loc[best, 'mean'] * 100:.1f}%).")

    dc = counts(frame["District"].astype(str))
    if len(dc):
        out.append(f"🗺️ District <b>{esc(dc.index[0])}</b> records the most incidents "
                   f"({int(dc.iloc[0]):,}, {pct(dc.iloc[0], n):.1f}%).")
    return out


with st.expander("💡 Explore key insights for the selected data", expanded=False):
    items = build_insights(fdf)
    for i in range(0, len(items), 3):
        cols = st.columns(3)
        for col, text in zip(cols, items[i:i + 3]):
            col.markdown(f"<div class='insight'>{text}</div>", unsafe_allow_html=True)
        st.write("")

# ----------------------------------------------------------------------------
# 7. TABS
# ----------------------------------------------------------------------------
tab_over, tab_pat, tab_geo, tab_arr, tab_data = st.tabs(
    ["📊 Overview", "📈 Crime Patterns", "🗺️ Geographic", "🚔 Arrest & Domestic", "📋 Data Explorer"]
)

# ============================== OVERVIEW =====================================
with tab_over:
    section("At a glance", "A focused summary of the most reported crime categories and how reports change over time.")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            n_top = st.select_slider("Categories to show", options=[5, 10, 15, 20, 25], value=10, key="ov_n")
            top = cat_counts.head(n_top).rename_axis("Crime").reset_index(name="Incidents")
            top["Share %"] = (top["Incidents"] / total * 100).round(2)
            fig = hbar(top, "Incidents", "Crime", f"Top {len(top)} crime categories",
                       color="Incidents", hover={"Share %": True, "Incidents": ":,"}, height=max(360, 26 * len(top) + 90))
            show(fig, height=max(360, 26 * len(top) + 90))
    with right:
        with st.container(border=True):
            head = cat_counts.head(5)
            other = cat_counts.iloc[5:].sum()
            labels = list(head.index.astype(str)) + (["All other"] if other > 0 else [])
            values = list(head.values) + ([int(other)] if other > 0 else [])
            show(donut(labels, values, "Share of incidents · top 5 vs rest"), height=360)

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            mc = monthly_counts(fdf, filters["start"], filters["end"])
            mdf = pd.DataFrame({"Month": [p.strftime("%b %Y") for p in mc.index], "Incidents": mc.values})
            fig = px.area(mdf, x="Month", y="Incidents", title="Monthly crime overview")
            fig.update_traces(line_color=P["accent"], fillcolor="rgba(245,184,65,0.15)")
            fig.update_xaxes(title=None)
            show(fig, height=360)
    with right:
        with st.container(border=True):
            st.markdown("**Top 5 crime categories**")
            biggest = int(cat_counts.iloc[0])
            body = ""
            for i, (name, val) in enumerate(cat_counts.head(5).items(), start=1):
                body += (
                    f"<div class='rank'><div class='rank-n'>{i}</div><div class='rank-body'>"
                    f"<div class='rank-name'>{esc(str(name).title())}</div>"
                    f"<div class='rank-bar'><div class='rank-fill' style='width:{val / biggest * 100:.1f}%'></div></div>"
                    f"</div><div class='rank-val'>{int(val):,} · {pct(val, total):.1f}%</div></div>"
                )
            st.markdown(body, unsafe_allow_html=True)

# ============================== PATTERNS =====================================
with tab_pat:
    # --- category comparison over time -----------------------------------------
    with st.container(border=True):
        section("Crime category comparison over time", "Pick categories to compare month by month.")
        picks = st.multiselect("Categories", list(cat_counts.index.astype(str)),
                               default=list(cat_counts.index.astype(str)[:4]), key="pat_cats")
        if picks:
            sub = fdf[fdf["Primary Type"].isin(picks)]
            periods = pd.period_range(filters["start"], filters["end"], freq="M")
            g = (sub.groupby([sub["Date Only"].dt.to_period("M"), "Primary Type"], observed=True)
                 .size().unstack(fill_value=0).reindex(periods, fill_value=0))
            long = g.reset_index(names="Period").melt(id_vars="Period", var_name="Crime", value_name="Incidents")
            long["Month"] = long["Period"].dt.strftime("%b %Y")
            fig = px.line(long, x="Month", y="Incidents", color="Crime", markers=True,
                          title="Monthly incidents by category")
            fig.update_xaxes(title=None)
            fig.update_layout(legend_title_text="Click to hide / show")
            show(fig, height=400)
        else:
            st.info("Select at least one category.")

    section("When are incidents reported?", "Compare the distribution across weekdays and hours of the day.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            dd = pd.DataFrame({"Day": DAYS, "Incidents": [int(day_counts.get(d, 0)) for d in DAYS]})
            fig = px.bar(dd, x="Day", y="Incidents", title="Incidents by day of week",
                         color="Incidents", color_continuous_scale=[P["accent2"], P["accent"]])
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(title=None)
            show(fig)
    with c2:
        with st.container(border=True):
            hh = fdf["Hour"].value_counts().reindex(range(24), fill_value=0).rename_axis("Hour").reset_index(name="Incidents")
            hh["Label"] = hh["Hour"].map(fmt_hour)
            fig = px.line(hh, x="Hour", y="Incidents", markers=True, hover_data={"Label": True, "Hour": False},
                          title="Incidents by hour of day")
            fig.update_traces(line_color=P["accent"])
            fig.update_xaxes(dtick=2, title="Hour (24h)")
            show(fig)
            exact_midnight = pct(int((fdf["Date"].dt.hour.eq(0) & fdf["Date"].dt.minute.eq(0)
                                      & fdf["Date"].dt.second.eq(0)).sum()), total)
            st.caption(f"{exact_midnight:.1f}% of these records are timestamped exactly 00:00. A spike at 12 AM can "
                       "reflect rounded or default times in the source data, so read it with caution.")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            wd_days, we_days = day_averages(fdf, filters["start"], filters["end"])
            wk = (fdf.groupby(["Hour", "Day Type"], observed=True).size().rename("n").reset_index())
            wk["Avg incidents per day"] = np.where(
                wk["Day Type"] == "Weekend", wk["n"] / max(we_days, 1), wk["n"] / max(wd_days, 1))
            fig = px.line(wk, x="Hour", y="Avg incidents per day", color="Day Type", markers=True,
                          title="Weekday vs weekend · average incidents per day by hour",
                          color_discrete_map={"Weekday": P["accent2"], "Weekend": P["accent"]})
            fig.update_xaxes(dtick=2, title="Hour (24h)")
            show(fig)
            st.caption(f"Averages are normalised by the number of weekdays ({wd_days}) and weekend days ({we_days}) "
                       "in the selected date range, so the two groups are comparable.")
    with c2:
        with st.container(border=True):
            hm = pd.crosstab(fdf["Day"], fdf["Hour"]).reindex(index=DAYS, columns=range(24), fill_value=0)
            fig = px.imshow(hm.values, x=[f"{h}:00" for h in range(24)], y=DAYS, aspect="auto",
                            color_continuous_scale=P["heat"], title="Day × hour heatmap",
                            labels=dict(x="Hour", y="Day", color="Incidents"))
            fig.update_yaxes(autorange="reversed")
            show(fig)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            lc = loc_counts.head(15).rename_axis("Location").reset_index(name="Incidents")
            lc["Location"] = lc["Location"].astype(str)
            show(hbar(lc, "Incidents", "Location", "Top 15 location types", color="Incidents"), height=460)
    with c2:
        with st.container(border=True):
            dc = counts(fdf["Description"]).head(15).rename_axis("Description").reset_index(name="Incidents")
            dc["Description"] = dc["Description"].astype(str)
            show(hbar(dc, "Incidents", "Description", "Top 15 crime descriptions", color="Incidents"), height=460)

# ============================== GEOGRAPHIC ===================================
with tab_geo:
    with st.container(border=True):
        section("Map controls", "Applied on top of the sidebar filters.")
        g1, g2, g3, g4 = st.columns([2, 2, 1.4, 1.4])
        map_cats = g1.multiselect("Map: crime category", list(cat_counts.index.astype(str)),
                                  key="map_cats", placeholder="All (filtered) categories")
        dist_opts = sorted(int(d) for d in fdf["District"].dropna().unique())
        map_dists = g2.multiselect("Map: district", dist_opts, key="map_dists", placeholder="All districts")
        map_mode = g3.radio("Map type", ["Density", "Markers"], horizontal=True, key="map_mode")
        map_limit = g4.select_slider("Max points", options=[1000, 2500, 5000, 10000, 20000], value=5000,
                                     key="map_limit", disabled=(map_mode == "Density"))

    geo = fdf.loc[fdf["Latitude"].notna() & fdf["Longitude"].notna()]
    if map_cats:
        geo = geo[geo["Primary Type"].isin(map_cats)]
    if map_dists:
        geo = geo[geo["District"].isin(map_dists)]

    with st.container(border=True):
        if geo.empty:
            st.warning("No incidents with valid coordinates for this selection.")
        else:
            style = P["map"]
            use_new = hasattr(px, "scatter_map")  # Plotly >= 5.24 (MapLibre, no token needed)
            if map_mode == "Density":
                cap = 40000
                pts = geo.sample(min(cap, len(geo)), random_state=42)
                pts = pts.rename(columns={"Latitude": "lat", "Longitude": "lon"})
                kwargs = dict(lat="lat", lon="lon", radius=7, zoom=9.6, center=CHI_CENTER,
                              color_continuous_scale=P["heat"], title="Incident density")
                if use_new:
                    fig = px.density_map(pts, map_style=style, **kwargs)
                else:
                    fig = px.density_mapbox(pts, mapbox_style=style, **kwargs)
                fig.update_layout(coloraxis_showscale=False)
                note = (f"Density heatmap from a random sample of {len(pts):,} of {len(geo):,} mappable incidents."
                        if len(geo) > cap else f"Density heatmap of {len(geo):,} mappable incidents.")
            else:
                pts = geo.sample(min(map_limit, len(geo)), random_state=42).copy()
                top8 = list(counts(geo["Primary Type"]).index[:8].astype(str))
                pts["Crime"] = pts["Primary Type"].astype(str).where(pts["Primary Type"].astype(str).isin(top8), "OTHER")
                pts["When"] = pts["Date"].dt.strftime("%d %b %Y %I:%M %p")
                pts["Place"] = pts["Location Description"].astype(str).replace("nan", "Not recorded")
                pts["Detail"] = pts["Description"].astype(str)
                pts["Arrest?"] = np.where(pts["Arrest"], "Yes", "No")
                pts["Police district"] = pts["District"].astype(str)
                pts = pts.rename(columns={"Latitude": "lat", "Longitude": "lon"})
                kwargs = dict(lat="lat", lon="lon", color="Crime", hover_name="Crime",
                              hover_data={"Detail": True, "Place": True, "When": True, "Arrest?": True,
                                          "Police district": True, "lat": False, "lon": False, "Crime": False},
                              zoom=9.6, center=CHI_CENTER, opacity=0.75, title="Incident locations")
                if use_new:
                    fig = px.scatter_map(pts, map_style=style, **kwargs)
                else:
                    fig = px.scatter_mapbox(pts, mapbox_style=style, **kwargs)
                fig.update_traces(marker=dict(size=6))
                note = (f"Markers: random sample of {len(pts):,} of {len(geo):,} mappable incidents. "
                        "Click legend entries to isolate categories.")
            show(fig, height=620)
            st.caption(note + f" {len(fdf) - mapped:,} filtered incidents have no valid coordinates and are not mapped.")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            dcnt = counts(fdf["District"].astype(str)).rename_axis("District").reset_index(name="Incidents")
            fig = px.bar(dcnt, x="District", y="Incidents", title="Incidents by police district",
                         color="Incidents", color_continuous_scale=[P["accent2"], P["accent"]])
            fig.update_xaxes(type="category", categoryorder="total descending")
            fig.update_layout(coloraxis_showscale=False)
            show(fig, height=400)
    with c2:
        with st.container(border=True):
            lg = (fdf.groupby("Location Description", observed=True)["Arrest"].agg(["size", "mean"])
                  .sort_values("size", ascending=False).head(15).reset_index())
            lg.columns = ["Location", "Incidents", "Arrest rate"]
            lg["Location"] = lg["Location"].astype(str)
            lg["Arrest rate %"] = (lg["Arrest rate"] * 100).round(1)
            fig = hbar(lg, "Incidents", "Location", "Top locations · colour = arrest rate %",
                       color="Arrest rate %", hover={"Arrest rate %": True}, height=400)
            show(fig, height=400)

    with st.container(border=True):
        top10 = list(cat_counts.index[:10])
        dh = (fdf[fdf["Primary Type"].isin(top10)]
              .groupby(["District", "Primary Type"], observed=True).size().rename("n").reset_index())
        dh["District"] = dh["District"].astype(str)
        dh["Primary Type"] = dh["Primary Type"].astype(str)
        piv = dh.pivot_table(index="Primary Type", columns="District", values="n", fill_value=0)
        piv = piv.reindex(columns=sorted(piv.columns, key=int))
        fig = px.imshow(piv.values, x=list(piv.columns), y=list(piv.index), aspect="auto",
                        color_continuous_scale=P["heat"], title="District × top-10 category heatmap",
                        labels=dict(x="District", y="Category", color="Incidents"))
        fig.update_xaxes(type="category")
        show(fig, height=420)

# ========================== ARREST & DOMESTIC ================================
with tab_arr:
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            a = int(fdf["Arrest"].sum())
            fig = donut(["Arrest", "No arrest"], [a, total - a], "Arrest vs no arrest")
            fig.update_traces(marker=dict(colors=[P["good"], P["border"]]))
            show(fig, height=340)
    with c2:
        with st.container(border=True):
            d = int(fdf["Domestic"].sum())
            fig = donut(["Domestic", "Non-domestic"], [d, total - d], "Domestic vs non-domestic")
            fig.update_traces(marker=dict(colors=[P["accent"], P["border"]]))
            show(fig, height=340)

    with st.container(border=True):
        section("Rates by crime category", "Small categories give unstable percentages, so set a minimum size.")
        k1, k2 = st.columns([1, 3])
        min_n = k1.number_input("Minimum incidents per category", min_value=1, max_value=5000, value=100, step=50,
                                key="min_n")
        metric = k2.radio("Compare", ["Arrest rate", "Domestic share"], horizontal=True, key="rate_metric")
        flag = "Arrest" if metric == "Arrest rate" else "Domestic"
        cg = fdf.groupby("Primary Type", observed=True)[flag].agg(["size", "mean"]).reset_index()
        cg.columns = ["Category", "Incidents", "Rate"]
        cg = cg[cg["Incidents"] >= min_n].sort_values("Rate", ascending=False).head(20)
        if cg.empty:
            st.info("No category has that many incidents under the current filters. Lower the minimum.")
        else:
            cg["Category"] = cg["Category"].astype(str)
            cg["Rate %"] = (cg["Rate"] * 100).round(2)
            fig = hbar(cg, "Rate %", "Category", f"{metric} by category (top {len(cg)})",
                       color="Incidents", hover={"Incidents": ":,", "Rate %": ":.2f"},
                       height=max(380, 28 * len(cg) + 100))
            fig.update_layout(coloraxis_showscale=True, coloraxis_colorbar_title="Incidents")
            show(fig, height=max(380, 28 * len(cg) + 100))

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            dd = fdf.groupby(["District", "Arrest"], observed=True).size().rename("Incidents").reset_index()
            dd["District"] = dd["District"].astype(str)
            dd["Status"] = np.where(dd["Arrest"], "Arrest", "No arrest")
            fig = px.bar(dd, x="District", y="Incidents", color="Status", barmode="stack",
                         title="District-wise arrests (counts)",
                         color_discrete_map={"Arrest": P["good"], "No arrest": P["border"]})
            fig.update_xaxes(type="category", categoryorder="total descending")
            show(fig, height=400)
    with c2:
        with st.container(border=True):
            dr = fdf.groupby("District", observed=True)["Arrest"].agg(["size", "mean"]).reset_index()
            dr.columns = ["District", "Incidents", "Rate"]
            dr = dr[dr["Incidents"] >= 30]
            dr["District"] = dr["District"].astype(str)
            dr["Arrest rate %"] = (dr["Rate"] * 100).round(2)
            fig = px.bar(dr, x="District", y="Arrest rate %", color="Arrest rate %",
                         hover_data={"Incidents": ":,"}, title="District-wise arrest rate (districts with 30+ incidents)",
                         color_continuous_scale=[P["accent2"], P["accent"]])
            fig.update_xaxes(type="category", categoryorder="total descending")
            fig.update_layout(coloraxis_showscale=False)
            show(fig, height=400)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            hd = (fdf.groupby(["Hour", "Domestic"], observed=True).size().rename("Incidents").reset_index())
            hd["Type"] = np.where(hd["Domestic"], "Domestic", "Non-domestic")
            fig = px.line(hd, x="Hour", y="Incidents", color="Type", markers=True,
                          title="Domestic vs non-domestic by hour",
                          color_discrete_map={"Domestic": P["accent"], "Non-domestic": P["accent2"]})
            fig.update_xaxes(dtick=2, title="Hour (24h)")
            show(fig, height=380)
    with c2:
        with st.container(border=True):
            st.markdown("**Arrest × domestic cross-tab**")
            ct = pd.crosstab(fdf["Arrest"].map({True: "Arrest", False: "No arrest"}),
                             fdf["Domestic"].map({True: "Domestic", False: "Non-domestic"}))
            ct = ct.reindex(index=["Arrest", "No arrest"], columns=["Domestic", "Non-domestic"], fill_value=0)
            shares = (ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100).round(1)
            out = ct.copy()
            out.insert(0, "Outcome", out.index)
            out["Domestic share of row %"] = shares["Domestic"].fillna(0).values
            show_table(out.reset_index(drop=True), height=120)
            st.caption("Counts of incidents; last column shows the % of each row that is domestic-flagged.")

# ============================== DATA EXPLORER ================================
with tab_data:
    with st.container(border=True):
        section("Filtered records", f"{total:,} records match the current filters (use the sidebar search to look up text).")
        all_cols = [c for c in fdf.columns if c not in ("Date Only", "Day Type")]
        e1, e2, e3, e4 = st.columns([4, 2, 1.2, 1.2])
        sel_cols = e1.multiselect("Columns to display", all_cols,
                                  default=[c for c in DEFAULT_TABLE_COLS if c in all_cols], key="ex_cols")
        sort_col = e2.selectbox("Sort by", all_cols, index=all_cols.index("Date"), key="ex_sort")
        sort_dir = e3.radio("Order", ["Descending", "Ascending"], key="ex_dir")
        page_size = e4.selectbox("Rows / page", [25, 50, 100, 250, 500], index=1, key="ex_ps")

        if not sel_cols:
            st.info("Choose at least one column.")
        else:
            ordered = fdf.sort_values(sort_col, ascending=(sort_dir == "Ascending"), kind="stable")
            pages = max(1, math.ceil(total / page_size))
            page = st.number_input(f"Page (1 – {pages:,})", min_value=1, max_value=pages, value=1, step=1)
            lo = (int(page) - 1) * page_size
            view = ordered.iloc[lo:lo + page_size][sel_cols].copy()
            for c in view.columns:  # categories -> plain strings for display
                if str(view[c].dtype) == "category":
                    view[c] = view[c].astype(object)
            show_table(view, height=440)
            st.caption(f"Rows {lo + 1:,}–{min(lo + page_size, total):,} of {total:,}. "
                       "Click a column header to re-sort the rows on this page.")

            if st.toggle("Prepare CSV download of ALL filtered rows", value=False, key="ex_prep"):
                @st.cache_data(show_spinner="Building CSV ...", max_entries=3)
                def make_csv(_frame: pd.DataFrame, signature: str, cols: tuple) -> bytes:
                    return _frame[list(cols)].to_csv(index=False).encode("utf-8")

                sig = repr(sorted((k, str(v)) for k, v in filters.items()))
                st.download_button("⬇️ Download filtered CSV", make_csv(fdf, sig, tuple(sel_cols)),
                                   file_name="chicago_crime_filtered.csv", mime="text/csv")

    c1, c2 = st.columns([2, 3])
    with c1:
        with st.container(border=True):
            st.markdown("**Dataset statistics**")
            st.markdown(
                f"- Rows loaded: **{len(df):,}** (file had {meta['raw_rows']:,}; {meta['dropped_rows']:,} dropped for missing date/type)\n"
                f"- Rows after filters: **{total:,}**\n"
                f"- Columns used: **{len(USECOLS)}** (+ derived time fields)\n"
                f"- Date span: **{DMIN:%d %b %Y} → {DMAX:%d %b %Y}**\n"
                f"- Crime categories: **{df['Primary Type'].nunique()}** · descriptions: **{df['Description'].nunique()}** · "
                f"location types: **{df['Location Description'].nunique()}**\n"
                f"- Police districts: **{df['District'].nunique()}**\n"
                f"- Coordinates set to missing because invalid: **{meta['invalid_coords']:,}**"
            )
            st.caption("The original CSV is never changed; cleaning is done in memory only.")
    with c2:
        with st.container(border=True):
            st.markdown("**Missing-value analysis**")
            scope = st.radio("Scope", ["Filtered data", "Full dataset"], horizontal=True, key="miss_scope")
            base = fdf if scope == "Filtered data" else df
            cols_m = [c for c in USECOLS if c in base.columns]
            miss = base[cols_m].isna().sum()
            miss = miss[miss > 0].sort_values(ascending=False)
            if miss.empty:
                st.success("No missing values in the selected scope.")
            else:
                md = miss.rename_axis("Column").reset_index(name="Missing")
                md["% of rows"] = (md["Missing"] / len(base) * 100).round(2)
                fig = px.bar(md, x="Missing", y="Column", orientation="h", hover_data={"% of rows": True},
                             title=f"Missing values · {scope.lower()}")
                fig.update_traces(marker_color=P["accent"])
                fig.update_yaxes(categoryorder="total ascending", title=None)
                show(fig, height=max(220, 40 * len(md) + 90))

    with st.expander("Column profile (full dataset)"):
        show_table(dataset_profile(df, str(data_path)), height=420)

# ----------------------------------------------------------------------------
# 8. FOOTER
# ----------------------------------------------------------------------------
st.markdown(
    "<div class='foot'>Chicago Crime Pattern Analytics · Data Science project · "
    "Built with Python, Streamlit, Pandas, NumPy &amp; Plotly<br>"
    "Descriptive analysis of <i>reported</i> incidents — it shows patterns, not causes.</div>",
    unsafe_allow_html=True,
)
