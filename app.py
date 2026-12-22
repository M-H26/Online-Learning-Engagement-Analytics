import os
import html
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Page Config (Editorial Warm Paper — Zero Emojis)
# ---------------------------------------------------------
st.set_page_config(
    page_title="OULAD Engagement Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Theme 1 Palette — Editorial Warm Paper
# ---------------------------------------------------------
THEME = {
    "bg": "#F7F5F0",
    "sidebar": "#EFECE6",
    "card": "#FFFFFF",
    "border": "#DED8CE",
    "grid": "#ECE7DF",
    "text": "#1C1B19",
    "muted": "#6B665E",
    "accent": "#2B3A42",
    "accent_soft": "#E4E8EA",
}

RESULT_ORDER = ["Distinction", "Pass", "Fail", "Withdrawn"]
RESULT_COLORS = {
    "Distinction": "#1F5E5B",  # Deep editorial teal
    "Pass": "#5A8F91",         # Muted sage-teal
    "Fail": "#C88A3B",         # Warm ochre
    "Withdrawn": "#B85042",    # Muted terracotta
}

EDITORIAL_TEAL_SCALE = [
    [0.0, "#B7CECF"],
    [0.35, "#7CA6A8"],
    [0.7, "#3B7474"],
    [1.0, "#194846"],
]

EDITORIAL_HEATMAP_SCALE = [
    [0.0, "#EDE9E1"],
    [0.35, "#ADC6C5"],
    [0.7, "#508688"],
    [1.0, "#1F5E5B"],
]

AGE_ORDER = ["0-35", "35-55", "55<="]
EDU_ORDER = [
    "No Formal quals",
    "Lower Than A Level",
    "A Level or Equivalent",
    "HE Qualification",
    "Post Graduate Qualification",
]

# ---------------------------------------------------------
# Global Custom CSS (Editorial Warm Paper)
# ---------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {THEME["text"]};
    }}

    .stApp {{
        background-color: {THEME["bg"]};
        color: {THEME["text"]};
    }}

    header[data-testid="stHeader"] {{
        background-color: {THEME["bg"]};
        border-bottom: 1px solid {THEME["border"]};
    }}

    section[data-testid="stSidebar"] {{
        background-color: {THEME["sidebar"]};
        border-right: 1px solid {THEME["border"]};
        color: {THEME["text"]};
    }}
    section[data-testid="stSidebar"] label {{
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {THEME["muted"]} !important;
    }}

    span[data-baseweb="tag"],
    section[data-testid="stSidebar"] span[data-baseweb="tag"] {{
        background-color: {THEME["accent"]} !important;
        color: #FFFFFF !important;
        border-radius: 5px !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        padding: 2px 6px !important;
    }}
    span[data-baseweb="tag"] *,
    section[data-testid="stSidebar"] span[data-baseweb="tag"] * {{
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }}

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {{
        background-color: {THEME["card"]} !important;
        border: 1px solid {THEME["border"]} !important;
        border-radius: 7px !important;
        color: {THEME["text"]} !important;
    }}

    div.stButton > button {{
        background-color: {THEME["accent"]} !important;
        color: #FFFFFF !important;
        border: 1px solid {THEME["accent"]} !important;
        border-radius: 7px !important;
        font-weight: 500 !important;
        font-size: 0.84rem !important;
        padding: 0.42rem 0.9rem !important;
        transition: opacity 0.15s ease;
    }}
    div.stButton > button:hover {{
        opacity: 0.88 !important;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 24px;
        border-bottom: 1px solid {THEME["border"]};
        margin-bottom: 1.25rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent !important;
        color: {THEME["muted"]} !important;
        font-weight: 500 !important;
        font-size: 0.92rem !important;
        padding: 10px 2px !important;
        border: none !important;
    }}
    .stTabs [aria-selected="true"] {{
        color: {THEME["text"]} !important;
        font-weight: 600 !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        background-color: {THEME["accent"]} !important;
        height: 2.5px !important;
    }}

    input[type="checkbox"] {{
        accent-color: {THEME["accent"]} !important;
    }}

    .editorial-eyebrow {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {THEME["muted"]};
        margin-bottom: 4px;
    }}
    .editorial-title {{
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.15rem;
        font-weight: 600;
        color: {THEME["text"]};
        line-height: 1.15;
        margin: 0 0 6px 0;
        letter-spacing: -0.01em;
    }}
    .editorial-subtitle {{
        font-size: 0.94rem;
        color: {THEME["muted"]};
        margin: 0 0 18px 0;
        max-width: 820px;
    }}

    .sidebar-brand {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {THEME["muted"]};
        margin-bottom: 2px;
    }}
    .sidebar-heading {{
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.35rem;
        font-weight: 600;
        color: {THEME["text"]};
        margin-bottom: 4px;
    }}
    .sidebar-note {{
        font-size: 0.8rem;
        color: {THEME["muted"]};
        margin-bottom: 16px;
        padding-bottom: 12px;
        border-bottom: 1px solid {THEME["border"]};
    }}

    /* Active Cross-Filter Bar */
    .cf-bar {{
        background-color: {THEME["card"]};
        border: 1px solid {THEME["border"]};
        border-left: 4px solid {THEME["accent"]};
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 14px;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
        font-size: 0.84rem;
    }}
    .cf-label {{
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-size: 0.72rem;
        color: {THEME["muted"]};
        margin-right: 4px;
    }}
    .cf-chip {{
        background-color: {THEME["accent"]};
        color: #FFFFFF;
        padding: 3px 9px;
        border-radius: 5px;
        font-size: 0.78rem;
        font-weight: 500;
    }}
    .cf-hint {{
        font-size: 0.8rem;
        color: {THEME["muted"]};
        margin-bottom: 12px;
    }}

    .kpi-card {{
        background-color: {THEME["card"]};
        border: 1px solid {THEME["border"]};
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(28, 27, 25, 0.03);
    }}
    .kpi-label {{
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {THEME["muted"]};
        margin-bottom: 6px;
    }}
    .kpi-value {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {THEME["text"]};
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        font-weight: 500;
        margin-top: 6px;
        color: {THEME["muted"]};
    }}
    .kpi-pos {{ color: #1F5E5B; }}
    .kpi-neg {{ color: #B85042; }}

    div[data-testid="stPlotlyChart"] {{
        background-color: {THEME["card"]};
        border: 1px solid {THEME["border"]};
        border-radius: 10px;
        padding: 0 !important;
        overflow: hidden;
        box-shadow: 0 1px 2px rgba(28, 27, 25, 0.03);
        margin-bottom: 14px;
    }}

    .section-kicker {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: {THEME["muted"]};
        margin-top: 4px;
        margin-bottom: 2px;
    }}
    .section-heading {{
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.3rem;
        font-weight: 600;
        color: {THEME["text"]};
        margin: 0 0 10px 0;
    }}

    .callout {{
        background-color: {THEME["card"]};
        border: 1px solid {THEME["border"]};
        border-left: 4px solid {THEME["accent"]};
        border-radius: 8px;
        padding: 13px 16px;
        margin: 10px 0 14px 0;
        font-size: 0.9rem;
        line-height: 1.5;
        color: {THEME["text"]};
    }}
    .callout-title {{
        font-weight: 700;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 3px;
    }}
    .callout-low {{ border-left-color: #1F5E5B; background-color: #F4F9F8; }}
    .callout-low .callout-title {{ color: #1F5E5B; }}
    .callout-mid {{ border-left-color: #C88A3B; background-color: #FCF8F1; }}
    .callout-mid .callout-title {{ color: #9C6720; }}
    .callout-high {{ border-left-color: #B85042; background-color: #FBF4F3; }}
    .callout-high .callout-title {{ color: #A13D30; }}
    .callout-neutral {{ border-left-color: {THEME["accent"]}; background-color: #FFFFFF; }}
    .callout-neutral .callout-title {{ color: {THEME["accent"]}; }}

    hr {{
        border: none;
        border-top: 1px solid {THEME["border"]};
        margin: 1.2rem 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# UI & Cross-Filter Helper Functions
# ---------------------------------------------------------
def render_kpi_card(label, value, subtext="", sub_class="", value_color=None):
    val_style = f' style="color:{value_color};"' if value_color else ""
    sub_html = f'<div class="kpi-sub {sub_class}">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value"{val_style}>{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(title, body, variant="neutral"):
    st.markdown(
        f"""
        <div class="callout callout-{variant}">
            <div class="callout-title">{html.escape(title)}</div>
            <div>{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig, title=None, height=390, selectable=False):
    layout_kwargs = dict(
        font=dict(family="Inter, -apple-system, sans-serif", color=THEME["text"], size=12),
        paper_bgcolor=THEME["card"],
        plot_bgcolor=THEME["card"],
        height=height,
        margin=dict(l=58, r=28, t=62, b=52),
        xaxis=dict(
            gridcolor=THEME["grid"],
            linecolor=THEME["border"],
            zeroline=False,
            title_font=dict(size=12, color=THEME["muted"]),
            tickfont=dict(size=11, color=THEME["muted"]),
        ),
        yaxis=dict(
            gridcolor=THEME["grid"],
            linecolor=THEME["border"],
            zeroline=False,
            title_font=dict(size=12, color=THEME["muted"]),
            tickfont=dict(size=11, color=THEME["muted"]),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="",
            font=dict(size=11, color=THEME["text"]),
        ),
    )
    if selectable:
        layout_kwargs["clickmode"] = "event+select"
    if title is not None:
        layout_kwargs["title"] = dict(
            text=f"<b>{title}</b>",
            font=dict(family="Newsreader, Georgia, serif", size=17, color=THEME["text"]),
            x=0.0,
            xanchor="left",
            y=0.96,
        )
    fig.update_layout(**layout_kwargs)
    return fig


def point_get(point, key, default=None):
    """Read a field from a Plotly point payload using mapping or attribute access."""
    if point is None:
        return default
    if hasattr(point, "get"):
        return point.get(key, default)
    return getattr(point, key, default)


def extract_selected_points(chart_key):
    """Safely read Plotly selected points from Streamlit session_state (attribute or mapping)."""
    state = st.session_state.get(chart_key)
    if state is None:
        return []
    selection = getattr(state, "selection", None)
    if selection is None and hasattr(state, "get"):
        selection = state.get("selection")
    if selection is None:
        return []
    points = getattr(selection, "points", None)
    if points is None and hasattr(selection, "get"):
        points = selection.get("points")
    return list(points) if points else []


def apply_cross_filters(data, results=None, mods=None, cells=None):
    """Filter DataFrame by any combination of active Power BI-style chart selections."""
    out = data
    if results:
        out = out[out["final_result"].isin(results)]
    if mods:
        out = out[out["code_module"].isin(mods)]
    if cells:
        mask = pd.Series(False, index=out.index)
        for edu, age in cells:
            mask |= (out["highest_education"] == edu) & (out["age_band"] == age)
        out = out[mask]
    return out


# ---------------------------------------------------------
# Cached Data & PCA Loader
# ---------------------------------------------------------
@st.cache_data
def load_data():
    candidates = [
        os.path.join("Data", "Processed", "df_features_final.csv"),
        "df_features_final.csv",
    ]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        st.error(
            "File `df_features_final.csv` not found. Place it in `Data/Processed/df_features_final.csv`."
        )
        st.stop()

    df = pd.read_csv(path)
    df["presentation_type"] = df["code_presentation"].str[-1]
    df["clicks_plus_1"] = df["total_clicks"] + 1
    df["enrollment_label"] = (
        "ID " + df["id_student"].astype(str)
        + " | " + df["code_module"].astype(str)
        + " (" + df["code_presentation"].astype(str) + ")"
        + " — " + df["final_result"].astype(str)
    )
    return df


@st.cache_data
def compute_pca(df):
    """Exact Section 6 PCA pipeline: log1p on skewed clicks -> 1%-99% clip -> StandardScaler -> PCA."""
    pca_features = [
        "total_clicks",
        "active_days",
        "active_weeks",
        "avg_daily_clicks",
        "early_engagement",
        "late_engagement",
        "engagement_consistency",
        "avg_score",
    ]
    X = df[pca_features].copy()
    for col in ["total_clicks", "avg_daily_clicks", "early_engagement", "late_engagement"]:
        X[col] = np.log1p(X[col])
    for col in pca_features:
        low, high = X[col].quantile(0.01), X[col].quantile(0.99)
        X[col] = X[col].clip(lower=low, upper=high)

    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    pca_df = df[
        [
            "id_student",
            "code_module",
            "code_presentation",
            "final_result",
            "total_clicks",
            "avg_score",
            "active_weeks",
        ]
    ].copy()
    pca_df["PC1"] = coords[:, 0]
    pca_df["PC2"] = coords[:, 1]
    return pca_df, pca.explained_variance_ratio_


df = load_data()
pca_df, evr = compute_pca(df)

# Precompute Section 5 empirical thresholds & conditional probabilities
q25_clicks = df["total_clicks"].quantile(0.25)
q75_clicks = df["total_clicks"].quantile(0.75)
q25_early = df["early_engagement"].quantile(0.25)

p_pass_high = df.loc[df["total_clicks"] >= q75_clicks, "is_pass"].mean() * 100
p_pass_low = df.loc[df["total_clicks"] <= q25_clicks, "is_pass"].mean() * 100
p_pass_mid = df.loc[
    (df["total_clicks"] > q25_clicks) & (df["total_clicks"] < q75_clicks), "is_pass"
].mean() * 100
p_withdraw_low_early = (
    df.loc[df["early_engagement"] <= q25_early, "final_result"] == "Withdrawn"
).mean() * 100

# Dedicated cross-filter session state (persists across tabs and reruns)
if "cf_reset" not in st.session_state:
    st.session_state.cf_reset = 0
if "cf_results" not in st.session_state:
    st.session_state.cf_results = []
if "cf_modules" not in st.session_state:
    st.session_state.cf_modules = []
if "cf_cells" not in st.session_state:
    st.session_state.cf_cells = []

KEY_RES = f"cf_chart_res_{st.session_state.cf_reset}"
KEY_MOD = f"cf_chart_mod_{st.session_state.cf_reset}"
KEY_HM = f"cf_chart_hm_{st.session_state.cf_reset}"

all_modules = sorted(df["code_module"].unique())


def on_select_results():
    pts = extract_selected_points(KEY_RES)
    chosen = sorted(
        {point_get(p, "x") for p in pts if point_get(p, "x") in RESULT_ORDER},
        key=lambda r: RESULT_ORDER.index(r),
    )
    st.session_state.cf_results = chosen


def on_select_modules():
    pts = extract_selected_points(KEY_MOD)
    chosen = sorted(
        {point_get(p, "x") for p in pts if point_get(p, "x") in all_modules}
    )
    st.session_state.cf_modules = chosen


def on_select_heatmap():
    pts = extract_selected_points(KEY_HM)
    cells = []
    seen = set()
    for p in pts:
        cd = point_get(p, "customdata")
        if isinstance(cd, (list, tuple)) and len(cd) >= 2:
            edu, age = cd[0], cd[1]
        else:
            edu, age = point_get(p, "y"), point_get(p, "x")
        if edu in EDU_ORDER and age in AGE_ORDER and (edu, age) not in seen:
            seen.add((edu, age))
            cells.append((edu, age))
    st.session_state.cf_cells = cells


def clear_cross_filters():
    st.session_state.cf_results = []
    st.session_state.cf_modules = []
    st.session_state.cf_cells = []
    st.session_state.cf_reset += 1

# ---------------------------------------------------------
# Sidebar Filters
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">OULAD Cohort Controls</div>
        <div class="sidebar-heading">Filters</div>
        <div class="sidebar-note">Combine sidebar filters with direct chart clicks (Power BI-style cross-filtering).</div>
        """,
        unsafe_allow_html=True,
    )

    modules = sorted(df["code_module"].unique())
    selected_modules = st.multiselect("Course Module", modules, default=modules)

    pres_options = ["B", "J"]
    selected_pres = st.multiselect(
        "Presentation Intake (B = Feb, J = Oct)", pres_options, default=pres_options
    )

    selected_ages = st.multiselect("Age Band", AGE_ORDER, default=AGE_ORDER)
    selected_edus = st.multiselect("Highest Education", EDU_ORDER, default=EDU_ORDER)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        f"<div style='font-size:0.78rem; color:{THEME['muted']}; line-height:1.5;'>"
        f"<strong>Dataset:</strong> Open University Learning Analytics (OULAD)<br>"
        f"<strong>Unit:</strong> Student-Course Enrollment (n = {len(df):,})"
        f"</div>",
        unsafe_allow_html=True,
    )

base_filtered = df[
    df["code_module"].isin(selected_modules)
    & df["presentation_type"].isin(selected_pres)
    & df["age_band"].isin(selected_ages)
    & df["highest_education"].isin(selected_edus)
].copy()

if base_filtered.empty:
    st.warning("No records match the current sidebar filters. Please broaden your selection.")
    st.stop()

# ---------------------------------------------------------
# Read Active Cross-Filters from Persistent Session State
# ---------------------------------------------------------
cf_results = [r for r in st.session_state.cf_results if r in RESULT_ORDER]
cf_modules = [m for m in st.session_state.cf_modules if m in selected_modules]
cf_cells = [
    (edu, age)
    for edu, age in st.session_state.cf_cells
    if edu in selected_edus and age in selected_ages
]
st.session_state.cf_results = cf_results
st.session_state.cf_modules = cf_modules
st.session_state.cf_cells = cf_cells

has_cf = bool(cf_results or cf_modules or cf_cells)

# Fully cross-filtered dataset (used by KPIs and Tab 2)
cf_all = apply_cross_filters(base_filtered, results=cf_results, mods=cf_modules, cells=cf_cells)

# Per-chart datasets (Power BI rule: each chart filters OTHER charts, dims unselected bars on itself)
df_for_res_chart = apply_cross_filters(base_filtered, mods=cf_modules, cells=cf_cells)
df_for_mod_chart = apply_cross_filters(base_filtered, cells=cf_cells)
df_for_hm_chart = apply_cross_filters(base_filtered, mods=cf_modules)

# ---------------------------------------------------------
# Main Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="editorial-eyebrow">Open University Learning Analytics Dataset</div>
    <div class="editorial-title">Online Learning Engagement Analytics</div>
    <div class="editorial-subtitle">
        Interactive analytical report exploring student demographics, module performance,
        VLE clickstream engagement, PCA behavioral segmentation, and empirical retention risk.
    </div>
    """,
    unsafe_allow_html=True,
)

# Active Cross-Filter Banner + Clear Button
if has_cf:
    chips = []
    if cf_results:
        chips.append(f'<span class="cf-chip">Outcome: {", ".join(cf_results)}</span>')
    if cf_modules:
        chips.append(f'<span class="cf-chip">Module: {", ".join(cf_modules)}</span>')
    if cf_cells:
        cell_labels = [f"{edu} · {age}" for edu, age in cf_cells]
        chips.append(f'<span class="cf-chip">Cohort: {" | ".join(cell_labels)}</span>')

    bar_col, btn_col = st.columns([5.2, 1.0])
    with bar_col:
        st.markdown(
            f'<div class="cf-bar"><span class="cf-label">Active Cross-Filters</span>{"".join(chips)}</div>',
            unsafe_allow_html=True,
        )
    with btn_col:
        st.button("Clear Filters", width="stretch", on_click=clear_cross_filters)
else:
    st.markdown(
        '<div class="cf-hint">Tip: Click any bar or heatmap cell below to cross-filter KPIs and all other charts (hold Shift to multi-select, double-click empty space to clear).</div>',
        unsafe_allow_html=True,
    )

tab1, tab2, tab3 = st.tabs(
    [
        "Overview & Modules",
        "Engagement & PCA",
        "Student Inspector & Risk",
    ]
)

# =========================================================
# TAB 1: Overview & Modules (Power BI Cross-Filtering)
# =========================================================
with tab1:
    if cf_all.empty:
        render_callout(
            "Empty Cross-Filter Intersection",
            "No enrollments match the combined chart selections. Click 'Clear Filters' above to reset.",
            variant="mid",
        )
    else:
        total_n = len(cf_all)
        pass_rate = cf_all["is_pass"].mean() * 100
        withdraw_rate = (cf_all["final_result"] == "Withdrawn").mean() * 100
        inactive_rate = (cf_all["has_vle_activity"] == 0).mean() * 100
        avg_score = cf_all["avg_score"].mean()

        c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
        with c1:
            render_kpi_card("Enrollments", f"{total_n:,}", f"{total_n / len(df) * 100:.1f}% of full cohort")
        with c2:
            render_kpi_card("Success Rate", f"{pass_rate:.1f}%", "Pass + Distinction", "kpi-pos", value_color="#1F5E5B")
        with c3:
            render_kpi_card("Withdrawn Rate", f"{withdraw_rate:.1f}%", "Course attrition", "kpi-neg", value_color="#B85042")
        with c4:
            render_kpi_card("Zero-Click Rate", f"{inactive_rate:.1f}%", "No recorded VLE activity")
        with c5:
            render_kpi_card("Mean Avg Score", f"{avg_score:.1f}", "Across active selection")

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2, gap="medium")

    # Chart 1: Final Result Distribution (Clickable Cross-Filter)
    with col_left:
        res_base_n = max(len(df_for_res_chart), 1)
        res_counts = (
            df_for_res_chart["final_result"]
            .value_counts()
            .reindex(RESULT_ORDER, fill_value=0)
            .reset_index()
        )
        res_counts.columns = ["Final Result", "Count"]
        res_counts["Pct"] = res_counts["Count"] / res_base_n * 100
        max_cnt = max(int(res_counts["Count"].max()), 1)

        fig_res = go.Figure(
            data=[
                go.Bar(
                    x=res_counts["Final Result"],
                    y=res_counts["Count"],
                    text=res_counts.apply(
                        lambda r: f"{int(r['Count']):,}<br>({r['Pct']:.1f}%)", axis=1
                    ),
                    textposition="outside",
                    marker=dict(
                        color=[RESULT_COLORS[r] for r in res_counts["Final Result"]],
                        opacity=1.0,
                        line=dict(width=0),
                    ),
                    selected=dict(marker=dict(opacity=1.0)),
                    unselected=dict(marker=dict(opacity=0.25)),
                    hovertemplate="<b>%{x}</b><br>Enrollments: %{y:,}<extra></extra>",
                )
            ]
        )
        style_plotly(fig_res, title="Final Course Outcomes Distribution", height=400, selectable=True)
        fig_res.update_layout(
            showlegend=False,
            xaxis_title="Final Outcome (click bar to filter)",
            yaxis_title="Enrollments",
            yaxis_range=[0, max_cnt * 1.24],
        )
        st.plotly_chart(
            fig_res,
            width="stretch",
            key=KEY_RES,
            on_select=on_select_results,
            selection_mode="points",
            alt="Final course outcomes distribution by Distinction, Pass, Fail, and Withdrawn",
        )

    # Chart 2: Module Comparison (Adapts metric when an Outcome cross-filter is active)
    with col_right:
        if cf_results:
            metric_label = f"{' + '.join(cf_results)} Rate (%)"
            mod_title = f"{' + '.join(cf_results)} Rate by Module (Shaded by Median Clicks)"
            rate_fn = lambda s: s.isin(cf_results).mean() * 100
            active_for_clicks = df_for_mod_chart[
                (df_for_mod_chart["has_vle_activity"] == 1)
                & (df_for_mod_chart["final_result"].isin(cf_results))
            ]
        else:
            metric_label = "Pass Rate (%)"
            mod_title = "Pass Rate by Module (Shaded by Active Median Clicks)"
            rate_fn = lambda s: s.isin(["Pass", "Distinction"]).mean() * 100
            active_for_clicks = df_for_mod_chart[df_for_mod_chart["has_vle_activity"] == 1]

        mod_summary = (
            df_for_mod_chart.groupby("code_module", as_index=False)
            .agg(
                target_rate=("final_result", rate_fn),
                enrollments=("id_student", "size"),
            )
            .merge(
                active_for_clicks.groupby("code_module", as_index=False)["total_clicks"].median(),
                on="code_module",
                how="left",
            )
            .sort_values("code_module")
        )
        mod_summary["total_clicks"] = mod_summary["total_clicks"].fillna(0)

        fig_mod = go.Figure(
            data=[
                go.Bar(
                    x=mod_summary["code_module"],
                    y=mod_summary["target_rate"],
                    text=mod_summary["target_rate"].map(lambda x: f"{x:.1f}%"),
                    textposition="outside",
                    customdata=np.stack(
                        [mod_summary["enrollments"], mod_summary["total_clicks"]], axis=-1
                    ),
                    marker=dict(
                        color=mod_summary["total_clicks"],
                        colorscale=EDITORIAL_TEAL_SCALE,
                        opacity=1.0,
                        line=dict(width=0),
                        colorbar=dict(
                            title=dict(
                                text="Median Clicks",
                                side="right",
                                font=dict(size=11, color=THEME["muted"]),
                            ),
                            tickfont=dict(size=10, color=THEME["muted"]),
                            thickness=12,
                            len=0.78,
                            x=1.01,
                            xpad=8,
                        ),
                    ),
                    selected=dict(marker=dict(opacity=1.0)),
                    unselected=dict(marker=dict(opacity=0.25)),
                    hovertemplate=(
                        "<b>Module %{x}</b><br>"
                        f"{metric_label}: " + "%{y:.1f}%<br>"
                        "Module Enrollments: %{customdata[0]:,}<br>"
                        "Median Clicks: %{customdata[1]:,.0f}<extra></extra>"
                    ),
                )
            ]
        )
        style_plotly(fig_mod, title=mod_title, height=400, selectable=True)
        fig_mod.update_layout(
            showlegend=False,
            xaxis_title="Course Module (click bar to filter)",
            yaxis_title=metric_label,
            yaxis_range=[0, 112],
            margin=dict(l=58, r=92, t=62, b=52),
        )
        st.plotly_chart(
            fig_mod,
            width="stretch",
            key=KEY_MOD,
            on_select=on_select_modules,
            selection_mode="points",
            alt=mod_title,
        )

    # Chart 3: Education x Age Band Heatmap (Clickable Cross-Filter Matrix)
    hm_work = df_for_hm_chart.copy()
    if cf_results:
        hm_work["target_flag"] = hm_work["final_result"].isin(cf_results).astype(float)
        hm_metric_name = f"{' + '.join(cf_results)} Rate (%)"
        hm_title = f"{' + '.join(cf_results)} Rate (%) by Prior Education Level × Age Band"
    else:
        hm_work["target_flag"] = hm_work["is_pass"].astype(float)
        hm_metric_name = "Pass Rate (%)"
        hm_title = "Pass Rate (%) by Prior Education Level × Age Band"

    pivot_rate = (
        hm_work.pivot_table(
            index="highest_education",
            columns="age_band",
            values="target_flag",
            aggfunc="mean",
        ).reindex(index=EDU_ORDER, columns=AGE_ORDER)
        * 100
    )
    pivot_n = (
        hm_work.pivot_table(
            index="highest_education",
            columns="age_band",
            values="target_flag",
            aggfunc="size",
        )
        .reindex(index=EDU_ORDER, columns=AGE_ORDER)
        .fillna(0)
        .astype(int)
    )

    hm_x, hm_base, hm_y, hm_z, hm_text, hm_custom = [], [], [], [], [], []
    na_annotations = []
    for edu_idx, edu in enumerate(EDU_ORDER):
        for age in AGE_ORDER:
            rate_val = pivot_rate.loc[edu, age]
            n_val = int(pivot_n.loc[edu, age])
            if n_val > 0 and not pd.isna(rate_val):
                hm_x.append(age)
                hm_base.append(edu_idx + 0.04)
                hm_y.append(0.92)
                hm_z.append(float(rate_val))
                hm_text.append(f"{rate_val:.1f}%")
                hm_custom.append([edu, age, float(rate_val), n_val])
            else:
                na_annotations.append(
                    dict(
                        x=age,
                        y=edu_idx + 0.5,
                        text="N/A",
                        showarrow=False,
                        font=dict(size=12, color=THEME["muted"]),
                    )
                )

    fig_hm = go.Figure(
        data=[
            go.Bar(
                x=hm_x,
                y=hm_y,
                base=hm_base,
                text=hm_text,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(size=12),
                customdata=hm_custom,
                marker=dict(
                    color=hm_z,
                    colorscale=EDITORIAL_HEATMAP_SCALE,
                    cmin=0,
                    cmax=100,
                    opacity=1.0,
                    showscale=True,
                    line=dict(width=0),
                    colorbar=dict(
                        title=dict(
                            text=hm_metric_name,
                            side="right",
                            font=dict(size=11, color=THEME["muted"]),
                        ),
                        tickfont=dict(size=10, color=THEME["muted"]),
                        thickness=12,
                        len=0.88,
                        x=1.01,
                        xpad=8,
                    ),
                ),
                selected=dict(marker=dict(opacity=1.0)),
                unselected=dict(
                    marker=dict(opacity=0.35),
                    textfont=dict(color=THEME["muted"]),
                ),
                hovertemplate=(
                    "Education: %{customdata[0]}<br>Age Band: %{customdata[1]}<br>"
                    f"{hm_metric_name}: " + "%{customdata[2]:.1f}%<br>"
                    "Enrollments (n): %{customdata[3]:,}<extra></extra>"
                ),
            )
        ]
    )
    style_plotly(fig_hm, title=hm_title, height=420, selectable=True)
    fig_hm.update_layout(
        showlegend=False,
        barmode="overlay",
        bargap=0.025,
        xaxis_title="Age Band (click cell to filter)",
        yaxis_title="Highest Education",
        xaxis=dict(
            categoryorder="array",
            categoryarray=AGE_ORDER,
            showgrid=False,
            zeroline=False,
            fixedrange=True,
        ),
        yaxis=dict(
            tickmode="array",
            tickvals=[i + 0.5 for i in range(len(EDU_ORDER))],
            ticktext=EDU_ORDER,
            range=[0, len(EDU_ORDER)],
            showgrid=False,
            zeroline=False,
            fixedrange=True,
        ),
        annotations=na_annotations,
        margin=dict(l=58, r=96, t=62, b=52),
    )
    st.plotly_chart(
        fig_hm,
        width="stretch",
        key=KEY_HM,
        on_select=on_select_heatmap,
        selection_mode="points",
        alt=hm_title,
    )

# =========================================================
# TAB 2: Engagement, Stats & PCA (Respects Cross-Filters!)
# =========================================================
with tab2:
    if cf_all.empty:
        render_callout(
            "Empty Cross-Filter Intersection",
            "No enrollments match the combined chart selections. Click 'Clear Filters' above to reset.",
            variant="mid",
        )
    else:
        col1, col2 = st.columns(2, gap="medium")

        with col1:
            st.markdown(
                '<div class="section-kicker">Section 3 · Multivariate Distribution</div>'
                '<div class="section-heading">VLE Activity Across Course Outcomes</div>',
                unsafe_allow_html=True,
            )
            active_f = cf_all[cf_all["has_vle_activity"] == 1]
            if active_f.empty:
                render_callout("No Active Enrollments", "No students with VLE clicks match the current filters.")
            else:
                fig_box = px.box(
                    active_f,
                    x="final_result",
                    y="total_clicks",
                    color="final_result",
                    category_orders={"final_result": RESULT_ORDER},
                    color_discrete_map=RESULT_COLORS,
                    log_y=True,
                    labels={"final_result": "Final Result", "total_clicks": "Total Clicks (Log Scale)"},
                )
                style_plotly(fig_box, title="Total VLE Clicks by Final Result (Active Students)", height=455)
                fig_box.update_layout(showlegend=False)
                st.plotly_chart(
                    fig_box,
                    width="stretch",
                    alt="Total VLE clicks distribution by final course result on a log scale",
                )

        with col2:
            st.markdown(
                '<div class="section-kicker">Sections 3 & 5 · Rank Correlation Check</div>'
                '<div class="section-heading">Total Clicks vs. Average Assessment Score</div>',
                unsafe_allow_html=True,
            )
            only_assessed = st.checkbox(
                "Exclude students with 0 submitted assessments (removes artificial zero scores)",
                value=True,
            )
            corr_df = (
                cf_all[cf_all["num_assessments_submitted"] > 0]
                if only_assessed
                else cf_all
            )

            if len(corr_df) < 3 or corr_df["total_clicks"].nunique() < 2 or corr_df["avg_score"].nunique() < 2:
                render_callout(
                    "Insufficient Variation",
                    "Not enough variation in the filtered subset to compute Spearman correlation.",
                    variant="mid",
                )
            else:
                rho, pval = stats.spearmanr(corr_df["total_clicks"], corr_df["avg_score"])
                p_text = "p-value &lt; 0.001" if pval < 0.001 else f"p-value = {pval:.4f}"
                note_text = (
                    "Excluding non-submitters isolates genuine academic performance from missing-submission zeros."
                    if only_assessed
                    else "Includes zero average scores assigned to students who submitted no assessments."
                )
                render_callout(
                    f"Spearman Rank Correlation: ρ = {rho:.3f} ({p_text} · n = {len(corr_df):,})",
                    note_text,
                    variant="neutral",
                )

                sample_corr = corr_df.sample(min(3000, len(corr_df)), random_state=42)
                fig_sc = px.scatter(
                    sample_corr,
                    x="clicks_plus_1",
                    y="avg_score",
                    color="final_result",
                    category_orders={"final_result": RESULT_ORDER},
                    color_discrete_map=RESULT_COLORS,
                    opacity=0.48,
                    log_x=True,
                    hover_data={"clicks_plus_1": False, "total_clicks": ":,.0f", "avg_score": ":.1f"},
                    labels={"clicks_plus_1": "Total Clicks + 1 (Log Scale)", "avg_score": "Average Score"},
                )
                fig_sc.update_traces(marker=dict(size=5.5))
                style_plotly(fig_sc, title="Total Clicks (Log) vs. Average Score (Sampled)", height=350)
                st.plotly_chart(
                    fig_sc,
                    width="stretch",
                    alt="Scatter plot of total VLE clicks on a log scale versus average assessment score",
                )

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-kicker">Section 6 · Dimensionality Reduction</div>'
            f'<div class="section-heading">PCA Behavioral Segmentation — {(evr[0] + evr[1]) * 100:.1f}% Total Variance Explained</div>',
            unsafe_allow_html=True,
        )

        pca_filt = pca_df.loc[cf_all.index]
        pca_sample = pca_filt.sample(min(4000, len(pca_filt)), random_state=42)

        fig_pca = px.scatter(
            pca_sample,
            x="PC1",
            y="PC2",
            color="final_result",
            category_orders={"final_result": RESULT_ORDER},
            color_discrete_map=RESULT_COLORS,
            opacity=0.45,
            hover_data=["id_student", "code_module", "total_clicks", "avg_score", "active_weeks"],
            labels={
                "PC1": f"PC1 — Overall Engagement & Score ({evr[0]*100:.1f}%)",
                "PC2": f"PC2 — Burstiness vs. Longevity ({evr[1]*100:.1f}%)",
            },
        )
        fig_pca.update_traces(marker=dict(size=5.5))
        style_plotly(fig_pca, title="Student Segmentation in 2D PCA Space (Sampled)", height=450)
        st.plotly_chart(
            fig_pca,
            width="stretch",
            alt="2D PCA behavioral segmentation of student enrollments colored by final outcome",
        )

# =========================================================
# TAB 3: Student Inspector & Empirical Risk (Sections 5 & 6)
# =========================================================
with tab3:
    st.markdown(
        '<div class="section-kicker">Sections 5 & 6 · Individual Enrollment Audit</div>'
        '<div class="section-heading">Student Inspector & Empirical Retention Risk</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-size:0.88rem; color:{THEME['muted']}; margin-bottom:16px;'>"
        "Inspect any real student-course record against passing peers in the same module. "
        "Risk tiers are derived directly from Section 5 empirical conditional probabilities (25th / 75th quartiles)."
        "</div>",
        unsafe_allow_html=True,
    )

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.2, 1.4, 1.1])
    with f_col1:
        insp_mod = st.selectbox("Filter Module", modules, index=0)
    with f_col2:
        insp_res = st.selectbox("Filter Outcome", ["All"] + RESULT_ORDER, index=0)
    with f_col3:
        id_search = st.text_input("Search Student ID (optional)", placeholder="e.g. 30268").strip()

    insp_pool = df[df["code_module"] == insp_mod]
    if insp_res != "All":
        insp_pool = insp_pool[insp_pool["final_result"] == insp_res]
    if id_search:
        insp_pool = df[df["id_student"].astype(str).str.contains(id_search, na=False)]

    if insp_pool.empty:
        render_callout(
            "No Matching Enrollments",
            "Clear the Student ID search or adjust the module/outcome filters.",
            variant="mid",
        )
        st.stop()

    pool_indices = insp_pool.index.tolist()
    if "insp_idx" not in st.session_state or st.session_state.insp_idx not in pool_indices:
        st.session_state.insp_idx = pool_indices[0]

    with f_col4:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("Pick Random Student", width="stretch"):
            st.session_state.insp_idx = int(np.random.choice(pool_indices))

    label_map = insp_pool["enrollment_label"].to_dict()
    selected_idx = st.selectbox(
        f"Select Enrollment ({len(pool_indices):,} matching)",
        options=pool_indices,
        index=pool_indices.index(st.session_state.insp_idx),
        format_func=lambda i: label_map[i],
    )
    st.session_state.insp_idx = selected_idx

    row = df.loc[selected_idx]
    row_pca = pca_df.loc[selected_idx]

    mod_pass = df[(df["code_module"] == row["code_module"]) & (df["is_pass"] == 1)]
    med_pass_clicks = mod_pass["total_clicks"].median()
    med_pass_early = mod_pass["early_engagement"].median()
    med_pass_weeks = mod_pass["active_weeks"].median()
    med_pass_score = mod_pass["avg_score"].median()

    diff_clicks = int(row["total_clicks"] - med_pass_clicks)
    diff_early = int(row["early_engagement"] - med_pass_early)
    diff_weeks = int(row["active_weeks"] - med_pass_weeks)
    diff_score = row["avg_score"] - med_pass_score

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5, gap="medium")
    with m1:
        render_kpi_card(
            "Actual Outcome",
            row["final_result"],
            f"Module {row['code_module']} ({row['code_presentation']})",
            value_color=RESULT_COLORS.get(row["final_result"], THEME["text"]),
        )
    with m2:
        render_kpi_card(
            "Total Clicks",
            f"{int(row['total_clicks']):,}",
            f"{diff_clicks:+,} vs Pass Median ({int(med_pass_clicks):,})",
            "kpi-pos" if diff_clicks >= 0 else "kpi-neg",
        )
    with m3:
        render_kpi_card(
            "Early Clicks (≤28d)",
            f"{int(row['early_engagement']):,}",
            f"{diff_early:+,} vs Pass Median ({int(med_pass_early):,})",
            "kpi-pos" if diff_early >= 0 else "kpi-neg",
        )
    with m4:
        render_kpi_card(
            "Active Weeks",
            f"{int(row['active_weeks'])}",
            f"{diff_weeks:+d} vs Pass Median ({int(med_pass_weeks)})",
            "kpi-pos" if diff_weeks >= 0 else "kpi-neg",
        )
    with m5:
        render_kpi_card(
            "Average Score",
            f"{row['avg_score']:.1f}",
            f"{diff_score:+.1f} vs Pass Median ({med_pass_score:.1f})",
            "kpi-pos" if diff_score >= 0 else "kpi-neg",
        )

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

    if row["total_clicks"] <= q25_clicks:
        render_callout(
            f"High Attrition Risk — Bottom 25% Engagement (≤ {int(q25_clicks)} clicks)",
            f"Historical <strong>P(Pass | Low Engagement) = {p_pass_low:.2f}%</strong>. "
            "Recommended action: prioritize immediate tutor outreach and onboarding check-in.",
            variant="high",
        )
    elif row["total_clicks"] >= q75_clicks:
        render_callout(
            f"Low Risk — Top 25% Engagement (≥ {int(q75_clicks):,} clicks)",
            f"Historical <strong>P(Pass | High Engagement) = {p_pass_high:.2f}%</strong>. "
            "Recommended action: student is tracking well; encourage peer-forum participation.",
            variant="low",
        )
    else:
        render_callout(
            "Moderate Risk — Middle 50% Engagement",
            f"Historical <strong>P(Pass | Medium Engagement) = {p_pass_mid:.2f}%</strong>. "
            "Recommended action: trigger automated milestone nudges ahead of upcoming assessments.",
            variant="mid",
        )

    if row["early_engagement"] <= q25_early:
        render_callout(
            f"Early-Warning Flag (Weeks 1–4 ≤ {int(q25_early)} clicks)",
            f"Recorded early engagement is <strong>{int(row['early_engagement'])} clicks</strong> (bottom quartile). "
            f"Historical <strong>P(Withdrawn | Low Early Engagement) = {p_withdraw_low_early:.2f}%</strong>.",
            variant="neutral",
        )

    bg_sample = pca_df.sample(min(3000, len(pca_df)), random_state=42)
    fig_loc = px.scatter(
        bg_sample,
        x="PC1",
        y="PC2",
        color="final_result",
        category_orders={"final_result": RESULT_ORDER},
        color_discrete_map=RESULT_COLORS,
        opacity=0.26,
        labels={
            "PC1": f"PC1 — Overall Engagement & Score ({evr[0]*100:.1f}%)",
            "PC2": f"PC2 — Burstiness vs. Longevity ({evr[1]*100:.1f}%)",
        },
    )
    fig_loc.update_traces(marker=dict(size=5))
    fig_loc.add_trace(
        go.Scatter(
            x=[row_pca["PC1"]],
            y=[row_pca["PC2"]],
            mode="markers+text",
            marker=dict(
                size=18,
                color=THEME["text"],
                symbol="star",
                line=dict(width=2, color="#FFFFFF"),
            ),
            text=[f"ID {int(row['id_student'])}"],
            textposition="top center",
            textfont=dict(size=12, color=THEME["text"], family="Inter, sans-serif"),
            name="Selected Student",
        )
    )
    style_plotly(
        fig_loc,
        title=f"Student {int(row['id_student'])} Position in 2D PCA Space",
        height=440,
    )
    st.plotly_chart(
        fig_loc,
        width="stretch",
        alt=f"Selected student {int(row['id_student'])} position in 2D PCA engagement space",
    )