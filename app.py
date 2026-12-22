"""Interactive Streamlit UI for the Housing Price Prediction model."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from model import (
    BINARY_COLS,
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DATA_PATH,
    FEATURE_COLS,
    FEATURE_LABELS,
    FURNISHING_OPTIONS,
    NUMERIC_COLS,
    TARGET_COL,
    compute_area_sensitivity,
    compute_local_drivers,
    encode_features,
    find_comparable_homes,
    format_inr,
    format_inr_short,
    load_bundle,
    load_data,
    predict_batch,
    predict_single,
    save_bundle,
    train_and_evaluate,
)

# -----------------------------------------------------------------------------
# Page setup & styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
TEAL_MID = "#14B8A6"
SLATE = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
CORAL = "#DC2626"
AMBER = "#D97706"
BG_SOFT = "#F1F5F9"

PLOTLY_LAYOUT = dict(
    font=dict(family="Inter, system-ui, -apple-system, sans-serif", color=SLATE),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,1)",
    margin=dict(l=20, r=20, t=42, b=24),
    hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        border-right: 1px solid #E2E8F0;
    }
    /* Hero header */
    .app-header {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 1.1rem;
        padding-bottom: 0.9rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .app-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.15;
    }
    .app-subtitle {
        font-size: 0.95rem;
        color: #64748B;
        margin: 0.25rem 0 0 0;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        background: #F0FDFA;
        border: 1px solid #99F6E4;
        color: #0F766E;
        font-size: 0.78rem;
        font-weight: 600;
    }
    /* KPI strip */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1.25rem;
    }
    @media (max-width: 900px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.28rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #0F766E;
        margin-top: 0.2rem;
        font-weight: 500;
    }
    /* Prediction spotlight card */
    .pred-card {
        background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 1.55rem 1.65rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        margin-bottom: 1rem;
    }
    .pred-eyebrow {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #99F6E4;
        font-weight: 600;
        margin-bottom: 0.45rem;
    }
    .pred-main {
        font-size: 2.5rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.08;
        margin: 0;
    }
    .pred-short {
        font-size: 1.05rem;
        color: #CBD5E1;
        font-weight: 500;
        margin-top: 0.2rem;
    }
    .pred-pills {
        display: flex;
        flex-wrap: nowrap;
        gap: 0.35rem;
        margin-top: 0.9rem;
        overflow-x: auto;
    }
    .pred-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 999px;
        padding: 0.2rem 0.52rem;
        font-size: 0.72rem;
        color: #F8FAFC;
        font-weight: 500;
        white-space: nowrap;
    }
    .range-wrap {
        margin-top: 1.25rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(255, 255, 255, 0.16);
    }
    .range-label-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #CBD5E1;
        margin-bottom: 0.45rem;
    }
    .range-bar {
        position: relative;
        height: 8px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.18);
    }
    .range-fill {
        position: absolute;
        left: 0%;
        right: 0%;
        top: 0;
        bottom: 0;
        border-radius: 999px;
        background: linear-gradient(90deg, #5EEAD4 0%, #2DD4BF 50%, #5EEAD4 100%);
    }
    .range-dot {
        position: absolute;
        top: -4px;
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: #FFFFFF;
        border: 3px solid #0F766E;
        transform: translateX(-50%);
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.28);
    }
    .range-vals {
        display: flex;
        justify-content: space-between;
        font-size: 0.86rem;
        font-weight: 600;
        color: #FFFFFF;
        margin-top: 0.45rem;
    }
    /* Mini comparison cards */
    .mini-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .mini-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 0.9rem;
    }
    .mini-title {
        font-size: 0.73rem;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 0.25rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .mini-val {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
    }
    .mini-delta-pos {
        font-size: 0.76rem;
        color: #0F766E;
        font-weight: 600;
        margin-top: 0.15rem;
    }
    .mini-delta-neg {
        font-size: 0.76rem;
        color: #DC2626;
        font-weight: 600;
        margin-top: 0.15rem;
    }
    /* Section card wrapper */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px;
        border-color: #E2E8F0;
        background: #FFFFFF;
    }
    .section-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.2rem 0;
    }
    .section-sub {
        font-size: 0.83rem;
        color: #64748B;
        margin: 0 0 0.8rem 0;
    }
    /* Tabs polish */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding: 0.55rem 0.9rem;
    }
    /* Subtle footer */
    .app-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
        font-size: 0.8rem;
        color: #64748B;
        text-align: center;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PRESETS: dict[str, dict[str, Any]] = {
    "Typical Home": {
        "area": 4600,
        "bedrooms": 3,
        "bathrooms": 1,
        "stories": 2,
        "parking": 0,
        "mainroad": True,
        "guestroom": False,
        "basement": False,
        "hotwaterheating": False,
        "airconditioning": False,
        "prefarea": False,
        "furnishingstatus": "semi-furnished",
    },
    "Starter Flat": {
        "area": 3000,
        "bedrooms": 2,
        "bathrooms": 1,
        "stories": 1,
        "parking": 0,
        "mainroad": True,
        "guestroom": False,
        "basement": False,
        "hotwaterheating": False,
        "airconditioning": False,
        "prefarea": False,
        "furnishingstatus": "unfurnished",
    },
    "Family Residence": {
        "area": 6000,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "parking": 2,
        "mainroad": True,
        "guestroom": True,
        "basement": True,
        "hotwaterheating": False,
        "airconditioning": True,
        "prefarea": True,
        "furnishingstatus": "semi-furnished",
    },
    "Luxury Villa": {
        "area": 9500,
        "bedrooms": 4,
        "bathrooms": 3,
        "stories": 3,
        "parking": 3,
        "mainroad": True,
        "guestroom": True,
        "basement": True,
        "hotwaterheating": False,
        "airconditioning": True,
        "prefarea": True,
        "furnishingstatus": "furnished",
    },
}


# -----------------------------------------------------------------------------
# Cached data & model loading
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_default_data() -> pd.DataFrame:
    return load_data(DEFAULT_DATA_PATH)


@st.cache_resource(show_spinner="Loading trained prediction models...")
def get_default_bundle() -> dict[str, Any]:
    if DEFAULT_BUNDLE_PATH.exists():
        return load_bundle(DEFAULT_BUNDLE_PATH)
    df = load_data(DEFAULT_DATA_PATH)
    bundle = train_and_evaluate(df)
    save_bundle(bundle, DEFAULT_BUNDLE_PATH)
    return bundle


@st.cache_resource(show_spinner="Training models on uploaded dataset...")
def train_on_custom_bytes(csv_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = load_data(io.BytesIO(csv_bytes))
    if len(df) < 30:
        raise ValueError("Uploaded dataset must contain at least 30 rows for reliable cross-validation.")
    bundle = train_and_evaluate(df)
    return df, bundle


def apply_preset(preset_values: dict[str, Any]) -> None:
    for k, v in preset_values.items():
        st.session_state[f"inp_{k}"] = v


def init_input_state(baseline: dict[str, Any]) -> None:
    for col in FEATURE_COLS:
        key = f"inp_{col}"
        if key not in st.session_state:
            val = baseline[col]
            if col in BINARY_COLS:
                st.session_state[key] = str(val).lower() == "yes"
            else:
                st.session_state[key] = val


def apply_chart_style(fig: go.Figure, height: int = 340, **kwargs: Any) -> go.Figure:
    layout = dict(PLOTLY_LAYOUT)
    if "margin" in kwargs:
        layout["margin"] = kwargs.pop("margin")
    fig.update_layout(**layout, height=height, **kwargs)
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", showline=True, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1", showline=False)
    return fig


# -----------------------------------------------------------------------------
# Sidebar configuration
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏠 Housing Price Predictor")
    st.caption("ML valuation workspace built on `Housing.csv`")
    st.divider()

    data_mode = st.radio(
        "Dataset source",
        options=["Bundled Housing.csv", "Upload custom CSV"],
        index=0,
    )

    custom_upload = None
    if data_mode == "Upload custom CSV":
        custom_upload = st.file_uploader(
            "Upload training CSV",
            type=["csv"],
            help="Must contain price and all 12 property feature columns.",
        )

    try:
        if custom_upload is not None:
            raw_bytes = custom_upload.getvalue()
            df, bundle = train_on_custom_bytes(raw_bytes)
            dataset_label = f"Custom ({custom_upload.name})"
        else:
            df = get_default_data()
            bundle = get_default_bundle()
            dataset_label = "Bundled Housing.csv"
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    st.divider()

    model_names = list(bundle["comparison_df"]["Model"].tolist())
    best_name = bundle["best_model_name"]
    selected_model_name = st.selectbox(
        "Prediction model",
        options=model_names,
        index=model_names.index(best_name),
        format_func=lambda n: f"★ {n}" if n == best_name else n,
        help="★ marks the top model ranked by 5-fold cross-validated R² on the training split.",
    )
    active_model = bundle["models"][selected_model_name]
    st.caption(active_model["description"])

    st.divider()
    stats = bundle["dataset_stats"]
    st.markdown("#### Dataset snapshot")
    c1, c2 = st.columns(2)
    c1.metric("Properties", f"{stats['n_rows']:,}")
    c2.metric("Features", f"{len(FEATURE_COLS)}")
    st.caption(
        f"Price range: **{format_inr_short(stats['price_min'])}** – **{format_inr_short(stats['price_max'])}**\n\n"
        f"Split: {stats['n_train']} train / {stats['n_test']} test (5-fold CV)"
    )

    if data_mode == "Bundled Housing.csv":
        if st.button("↻ Retrain models", width="stretch"):
            get_default_bundle.clear()
            new_bundle = train_and_evaluate(df)
            save_bundle(new_bundle, DEFAULT_BUNDLE_PATH)
            st.toast("Models retrained and saved.", icon="✅")
            st.rerun()

# Initialize input defaults to Family Residence so drivers chart is populated on first load
init_input_state(PRESETS["Family Residence"])

# -----------------------------------------------------------------------------
# Header & KPI strip
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="app-header">
        <div>
            <h1 class="app-title">Housing Price Prediction</h1>
            <p class="app-subtitle">Estimate residential property values, inspect price drivers, compare ML models, and explore market data.</p>
        </div>
        <span class="badge-pill">Source: {dataset_label} · {stats['n_rows']} listings</span>
    </div>
    """,
    unsafe_allow_html=True,
)

am = active_model["metrics"]
st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Active Model</div>
            <div class="kpi-value" style="font-size:1.05rem; margin-top:0.15rem;">{selected_model_name}</div>
            <div class="kpi-sub">{"Top CV-ranked model" if selected_model_name == best_name else "Alternative model selected"}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">5-Fold CV R²</div>
            <div class="kpi-value">{am['cv_r2']:.3f}</div>
            <div class="kpi-sub">Test R²: {am['test_r2']:.3f} (±{am['cv_r2_std']:.3f})</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Holdout Error (MAE)</div>
            <div class="kpi-value">{format_inr_short(am['test_mae'])}</div>
            <div class="kpi-sub">RMSE: {format_inr_short(am['test_rmse'])} · MAPE: {am['test_mape']:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Median Market Price</div>
            <div class="kpi-value">{format_inr_short(stats['price_median'])}</div>
            <div class="kpi-sub">Mean: {format_inr_short(stats['price_mean'])}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_batch, tab_perf, tab_explore = st.tabs(
    ["Predict Price", "Batch Prediction", "Model Performance", "Explore Dataset"]
)

# =============================================================================
# TAB 1: PREDICT PRICE
# =============================================================================
with tab_predict:
    # Preset bar
    p_cols = st.columns([1.1, 1, 1, 1, 1])
    p_cols[0].markdown(
        "<div style='padding-top:0.45rem; font-size:0.84rem; font-weight:600; color:#475569;'>Quick profiles:</div>",
        unsafe_allow_html=True,
    )
    for idx, (preset_name, preset_vals) in enumerate(PRESETS.items(), start=1):
        if p_cols[idx].button(preset_name, width="stretch", key=f"preset_{idx}"):
            apply_preset(preset_vals)
            st.rerun()

    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">Property Specifications</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Adjust property attributes below — estimates update instantly.</div>',
                unsafe_allow_html=True,
            )

            area_min_ui = 1000
            area_max_ui = int(max(18000, stats["area_max"] + 1000))
            area = st.slider(
                "Lot Area (sq. ft.)",
                min_value=area_min_ui,
                max_value=area_max_ui,
                step=50,
                key="inp_area",
                help=f"Dataset range: {int(stats['area_min']):,} – {int(stats['area_max']):,} sq. ft.",
            )

            r1, r2 = st.columns(2)
            with r1:
                bedrooms = st.number_input(
                    "Bedrooms", min_value=1, max_value=8, step=1, key="inp_bedrooms"
                )
                stories = st.number_input(
                    "Stories", min_value=1, max_value=5, step=1, key="inp_stories"
                )
            with r2:
                bathrooms = st.number_input(
                    "Bathrooms", min_value=1, max_value=6, step=1, key="inp_bathrooms"
                )
                parking = st.number_input(
                    "Parking Spaces", min_value=0, max_value=5, step=1, key="inp_parking"
                )

            furnishing = st.segmented_control(
                "Furnishing Status",
                options=FURNISHING_OPTIONS,
                format_func=lambda s: s.replace("-", " ").title(),
                key="inp_furnishingstatus",
            )
            if not furnishing:
                furnishing = bundle["baseline_property"]["furnishingstatus"]

            st.markdown(
                "<div style='font-size:0.86rem; font-weight:600; color:#334155; margin:0.75rem 0 0.35rem 0;'>Amenities & Location</div>",
                unsafe_allow_html=True,
            )
            a1, a2 = st.columns(2)
            with a1:
                mainroad = st.toggle("Main road access", key="inp_mainroad")
                guestroom = st.toggle("Guest room", key="inp_guestroom")
                basement = st.toggle("Basement", key="inp_basement")
            with a2:
                airconditioning = st.toggle("Air conditioning", key="inp_airconditioning")
                prefarea = st.toggle("Preferred area", key="inp_prefarea")
                hotwaterheating = st.toggle("Hot water heating", key="inp_hotwaterheating")

    input_dict = {
        "area": int(area),
        "bedrooms": int(bedrooms),
        "bathrooms": int(bathrooms),
        "stories": int(stories),
        "parking": int(parking),
        "mainroad": "yes" if mainroad else "no",
        "guestroom": "yes" if guestroom else "no",
        "basement": "yes" if basement else "no",
        "hotwaterheating": "yes" if hotwaterheating else "no",
        "airconditioning": "yes" if airconditioning else "no",
        "prefarea": "yes" if prefarea else "no",
        "furnishingstatus": furnishing,
    }

    result = predict_single(active_model, input_dict)
    pred = result["prediction"]
    low = result["low"]
    high = result["high"]
    ppsf = pred / max(area, 1)

    vs_median_pct = ((pred - stats["price_median"]) / max(stats["price_median"], 1.0)) * 100.0
    same_bed_df = df[df["bedrooms"] == bedrooms]
    same_bed_avg = float(same_bed_df["price"].mean()) if not same_bed_df.empty else stats["price_mean"]
    vs_bed_pct = ((pred - same_bed_avg) / max(same_bed_avg, 1.0)) * 100.0

    comps = find_comparable_homes(df, input_dict, k=5)
    comp_median = float(comps["price"].median())
    vs_comp_pct = ((pred - comp_median) / max(comp_median, 1.0)) * 100.0

    dot_pct = 50.0
    if high > low:
        dot_pct = float(np.clip(((pred - low) / (high - low)) * 100.0, 4.0, 96.0))

    with right_col:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-eyebrow">Estimated Market Value · {selected_model_name}</div>
                <div class="pred-main">{format_inr(pred)}</div>
                <div class="pred-short">{format_inr_short(pred)} · approx. {format_inr(ppsf)} / sq. ft.</div>
                <div class="pred-pills">
                    <span class="pred-pill">{area:,} sq. ft.</span>
                    <span class="pred-pill">{bedrooms} bed · {bathrooms} bath</span>
                    <span class="pred-pill">{stories} {"story" if stories == 1 else "stories"}</span>
                    <span class="pred-pill">{furnishing.title()}</span>
                </div>
                <div class="range-wrap">
                    <div class="range-label-row">
                        <span>Low (10th pct)</span>
                        <span>Empirical 80% Range</span>
                        <span>High (90th pct)</span>
                    </div>
                    <div class="range-bar">
                        <div class="range-fill"></div>
                        <div class="range-dot" style="left:{dot_pct:.1f}%;"></div>
                    </div>
                    <div class="range-vals">
                        <span>{format_inr_short(low)}</span>
                        <span>{format_inr_short(high)}</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        def _delta_cls(val: float) -> str:
            return "mini-delta-pos" if val >= 0 else "mini-delta-neg"

        st.markdown(
            f"""
            <div class="mini-grid">
                <div class="mini-card">
                    <div class="mini-title">vs Median Price</div>
                    <div class="mini-val">{format_inr_short(stats['price_median'])}</div>
                    <div class="{_delta_cls(vs_median_pct)}">{vs_median_pct:+.1f}% {"above" if vs_median_pct >= 0 else "below"}</div>
                </div>
                <div class="mini-card">
                    <div class="mini-title">vs {bedrooms}-Bed Avg</div>
                    <div class="mini-val">{format_inr_short(same_bed_avg)}</div>
                    <div class="{_delta_cls(vs_bed_pct)}">{vs_bed_pct:+.1f}% {"above" if vs_bed_pct >= 0 else "below"}</div>
                </div>
                <div class="mini-card">
                    <div class="mini-title">vs Top 5 Comps</div>
                    <div class="mini-val">{format_inr_short(comp_median)}</div>
                    <div class="{_delta_cls(vs_comp_pct)}">{vs_comp_pct:+.1f}% {"above" if vs_comp_pct >= 0 else "below"}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick summary sentence
        amenities_on = [
            name
            for flag, name in [
                (airconditioning, "air conditioning"),
                (prefarea, "preferred location"),
                (guestroom, "guest room"),
                (basement, "basement"),
                (mainroad, "main road access"),
                (hotwaterheating, "hot water heating"),
            ]
            if flag
        ]
        amen_str = ", ".join(amenities_on) if amenities_on else "no extra amenities selected"
        st.info(
            f"**Valuation note:** Range is derived from holdout residuals on {stats['n_test']} unseen properties "
            f"(80% empirical coverage). Active selection includes {parking} parking "
            f"{'space' if parking == 1 else 'spaces'} and {amen_str}.",
            icon="ℹ️",
        )

    # Local drivers + Area sensitivity row
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    d_col, s_col = st.columns(2, gap="large")

    with d_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">What Drives This Price?</div>', unsafe_allow_html=True)
            base_pred, _, drivers_df = compute_local_drivers(
                active_model, input_dict, bundle["baseline_property"]
            )
            st.markdown(
                f'<div class="section-sub">Feature impact relative to a typical home ({format_inr_short(base_pred)}).</div>',
                unsafe_allow_html=True,
            )
            if drivers_df.empty:
                st.markdown(
                    "<div style='height:340px; display:flex; align-items:center; justify-content:center; "
                    "text-align:center; color:#64748B; font-size:0.9rem; padding:1.5rem; "
                    "background:#F8FAFC; border:1px dashed #CBD5E1; border-radius:10px;'>"
                    "Current inputs match the typical baseline property across all features.<br>"
                    "Adjust any control or pick a preset above to see feature-by-feature price shifts.</div>",
                    unsafe_allow_html=True,
                )
            else:
                plot_df = drivers_df.head(10).iloc[::-1].copy()
                plot_df["color"] = np.where(plot_df["impact"] >= 0, TEAL, CORAL)
                plot_df["text"] = plot_df["impact"].map(
                    lambda v: f"+{format_inr_short(v)}" if v >= 0 else format_inr_short(v)
                )
                fig_drv = go.Figure(
                    go.Bar(
                        x=plot_df["impact"],
                        y=plot_df["label"],
                        orientation="h",
                        marker_color=plot_df["color"],
                        text=plot_df["text"],
                        textposition="outside",
                        cliponaxis=False,
                        customdata=np.stack(
                            [plot_df["baseline_value"], plot_df["input_value"], plot_df["impact_pct"]],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Baseline: %{customdata[0]} → Yours: %{customdata[1]}<br>"
                            "Impact: %{x:+,.0f} INR (%{customdata[2]:+.1f}%)<extra></extra>"
                        ),
                    )
                )
                max_abs = float(plot_df["impact"].abs().max()) or 1.0
                fig_drv.update_xaxes(range=[-max_abs * 1.55, max_abs * 1.58], title_text="Estimated Price Shift (₹)")
                apply_chart_style(fig_drv, height=340, margin=dict(l=16, r=58, t=36, b=28))
                st.plotly_chart(fig_drv, width="stretch")

    with s_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">Lot Area Sensitivity</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">How predicted price changes with area while keeping all other features fixed.</div>',
                unsafe_allow_html=True,
            )
            sens_df = compute_area_sensitivity(
                active_model,
                input_dict,
                area_min=max(1200.0, float(stats["area_min"])),
                area_max=float(stats["area_max"]),
                n_points=45,
            )
            fig_sens = go.Figure()
            fig_sens.add_trace(
                go.Scatter(
                    x=sens_df["area"],
                    y=sens_df["high"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_sens.add_trace(
                go.Scatter(
                    x=sens_df["area"],
                    y=sens_df["low"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(15, 118, 110, 0.12)",
                    name="80% Range",
                    hoverinfo="skip",
                )
            )
            fig_sens.add_trace(
                go.Scatter(
                    x=sens_df["area"],
                    y=sens_df["predicted"],
                    mode="lines",
                    line=dict(color=TEAL, width=3),
                    name="Predicted Price",
                    hovertemplate="Area: %{x:,.0f} sq. ft.<br>Predicted: ₹%{y:,.0f}<extra></extra>",
                )
            )
            fig_sens.add_trace(
                go.Scatter(
                    x=[area],
                    y=[pred],
                    mode="markers",
                    marker=dict(color=SLATE, size=12, line=dict(color="#FFFFFF", width=2.5)),
                    name="Your Property",
                    hovertemplate="<b>Your Property</b><br>Area: %{x:,.0f} sq. ft.<br>Predicted: ₹%{y:,.0f}<extra></extra>",
                )
            )
            fig_sens.update_xaxes(title_text="Lot Area (sq. ft.)")
            fig_sens.update_yaxes(title_text="Predicted Price (₹)")
            apply_chart_style(
                fig_sens,
                height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_sens, width="stretch")

    # Comparable homes table
    with st.container(border=True):
        st.markdown('<div class="section-title">Closest Comparable Listings</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">5 most similar real properties from the dataset ranked by standardized feature distance.</div>',
            unsafe_allow_html=True,
        )
        comp_display = pd.DataFrame(
            {
                "Match": comps["similarity"].map(lambda v: f"{v:.0f}%"),
                "Price": comps["price"].map(format_inr_short),
                "₹/sq.ft": comps["price_per_sqft"].map(lambda v: f"₹{v:,.0f}"),
                "Area": comps["area"].map(lambda v: f"{int(v):,}"),
                "B/B": comps.apply(lambda r: f"{int(r['bedrooms'])}/{int(r['bathrooms'])}", axis=1),
                "Stories": comps["stories"].astype(int),
                "Park": comps["parking"].astype(int),
                "AC": comps["airconditioning"].str.title(),
                "Pref.": comps["prefarea"].str.title(),
                "Furnishing": comps["furnishingstatus"].str.title(),
            }
        )
        st.dataframe(comp_display, width="stretch", hide_index=True)

# =============================================================================
# TAB 2: BATCH PREDICTION
# =============================================================================
with tab_batch:
    with st.container(border=True):
        st.markdown('<div class="section-title">Bulk Property Valuation</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Upload a CSV file with property features to score multiple listings at once. '
            'If a <code>price</code> column is included, error metrics will be computed automatically.</div>',
            unsafe_allow_html=True,
        )

        bc1, bc2 = st.columns([2, 1])
        with bc1:
            batch_file = st.file_uploader(
                "Upload properties CSV for prediction",
                type=["csv"],
                key="batch_uploader",
            )
        with bc2:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            template_df = df[FEATURE_COLS].head(10).copy()
            st.download_button(
                label="⬇ Download sample CSV template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="housing_batch_template.csv",
                mime="text/csv",
                width="stretch",
            )

        if batch_file is not None:
            try:
                batch_raw = pd.read_csv(batch_file)
                scored = predict_batch(active_model, batch_raw)
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")
            else:
                has_actual = TARGET_COL in [c.strip().lower() for c in batch_raw.columns]
                st.success(f"Generated predictions for **{len(scored):,}** properties using **{selected_model_name}**.")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Properties Scored", f"{len(scored):,}")
                m2.metric("Mean Predicted", format_inr_short(scored["predicted_price"].mean()))
                m3.metric("Median Predicted", format_inr_short(scored["predicted_price"].median()))
                if has_actual:
                    actual_col = [c for c in batch_raw.columns if c.strip().lower() == TARGET_COL][0]
                    y_act = pd.to_numeric(scored[actual_col], errors="coerce")
                    valid_mask = y_act.notna()
                    if valid_mask.any():
                        batch_mae = float(np.mean(np.abs(y_act[valid_mask] - scored.loc[valid_mask, "predicted_price"])))
                        scored["error"] = scored["predicted_price"] - y_act
                        m4.metric("Batch MAE", format_inr_short(batch_mae))
                    else:
                        m4.metric("Avg ₹ / sq. ft.", f"₹{scored['price_per_sqft'].mean():,.0f}")
                else:
                    m4.metric("Avg ₹ / sq. ft.", f"₹{scored['price_per_sqft'].mean():,.0f}")

                fig_batch = px.histogram(
                    scored,
                    x="predicted_price",
                    nbins=min(30, max(8, len(scored) // 2)),
                    color_discrete_sequence=[TEAL],
                    labels={"predicted_price": "Predicted Price (₹)"},
                    title="Distribution of Predicted Prices",
                )
                apply_chart_style(fig_batch, height=280)
                st.plotly_chart(fig_batch, width="stretch")

                st.dataframe(scored, width="stretch", hide_index=True)

                st.download_button(
                    label="⬇ Download predictions CSV",
                    data=scored.to_csv(index=False).encode("utf-8"),
                    file_name="housing_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )
        else:
            st.caption("Required columns: " + ", ".join(f"`{c}`" for c in FEATURE_COLS))

# =============================================================================
# TAB 3: MODEL PERFORMANCE
# =============================================================================
with tab_perf:
    comp_df = bundle["comparison_df"].copy()

    with st.container(border=True):
        st.markdown('<div class="section-title">Model Benchmark Comparison</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="section-sub">Evaluated with 5-fold cross-validation on {stats["n_train"]} training listings '
            f'and tested on {stats["n_test"]} holdout listings.</div>',
            unsafe_allow_html=True,
        )

        comp_display = pd.DataFrame(
            {
                "Model": comp_df["Model"].map(lambda n: f"★ {n}" if n == best_name else n),
                "CV R²": comp_df["CV R²"].map(lambda v: f"{v:.4f}"),
                "Test R²": comp_df["Test R²"].map(lambda v: f"{v:.4f}"),
                "Test MAE": comp_df["Test MAE"].map(format_inr),
                "Test RMSE": comp_df["Test RMSE"].map(format_inr),
                "MAPE": comp_df["Test MAPE (%)"].map(lambda v: f"{v:.1f}%"),
            }
        )
        st.dataframe(comp_display, width="stretch", hide_index=True)

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        metric_choice = st.radio(
            "Compare metric",
            options=["CV R²", "Test R²", "Test RMSE", "Test MAE"],
            horizontal=True,
        )
        bar_df = comp_df.sort_values(
            metric_choice, ascending=(metric_choice in {"Test RMSE", "Test MAE"})
        )
        colors = [TEAL if m == selected_model_name else "#94A3B8" for m in bar_df["Model"]]
        fig_cmp = go.Figure(
            go.Bar(
                x=bar_df[metric_choice],
                y=bar_df["Model"],
                orientation="h",
                marker_color=colors,
                text=bar_df[metric_choice].map(
                    lambda v: f"{v:.3f}" if "R²" in metric_choice else format_inr_short(v)
                ),
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>" + metric_choice + ": %{x:,.3f}<extra></extra>",
            )
        )
        max_v = float(bar_df[metric_choice].max())
        fig_cmp.update_xaxes(range=[0, max_v * 1.18], title_text=metric_choice)
        apply_chart_style(fig_cmp, height=240, margin=dict(l=16, r=60, t=24, b=28))
        st.plotly_chart(fig_cmp, width="stretch")

    eval_df = active_model["eval_df"]
    g1, g2 = st.columns(2, gap="large")

    with g1:
        with st.container(border=True):
            st.markdown(
                f'<div class="section-title">Actual vs Predicted · {selected_model_name}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="section-sub">Points close to the dashed diagonal indicate accurate predictions.</div>',
                unsafe_allow_html=True,
            )
            lo_ax = float(min(eval_df["actual"].min(), eval_df["predicted"].min())) * 0.92
            hi_ax = float(max(eval_df["actual"].max(), eval_df["predicted"].max())) * 1.06
            fig_avp = px.scatter(
                eval_df,
                x="actual",
                y="predicted",
                color="abs_error",
                color_continuous_scale=[[0, TEAL_MID], [0.5, AMBER], [1, CORAL]],
                labels={
                    "actual": "Actual Price (₹)",
                    "predicted": "Predicted Price (₹)",
                    "abs_error": "Abs Error (₹)",
                },
                hover_data={"area": ":,", "bedrooms": True, "bathrooms": True, "furnishingstatus": True},
            )
            fig_avp.add_shape(
                type="line",
                x0=lo_ax,
                y0=lo_ax,
                x1=hi_ax,
                y1=hi_ax,
                line=dict(color=SLATE, width=1.8, dash="dash"),
            )
            fig_avp.update_xaxes(range=[lo_ax, hi_ax])
            fig_avp.update_yaxes(range=[lo_ax, hi_ax])
            apply_chart_style(fig_avp, height=340)
            st.plotly_chart(fig_avp, width="stretch")

    with g2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Residual Distribution</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Actual − Predicted error distribution across holdout properties.</div>',
                unsafe_allow_html=True,
            )
            fig_res = px.histogram(
                eval_df,
                x="residual",
                nbins=22,
                color_discrete_sequence=[TEAL],
                labels={"residual": "Residual: Actual − Predicted (₹)"},
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color=SLATE, line_width=1.8)
            apply_chart_style(fig_res, height=340)
            st.plotly_chart(fig_res, width="stretch")

    with st.container(border=True):
        st.markdown('<div class="section-title">Global Feature Importance</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Permutation importance measuring drop in holdout R² when each feature is shuffled.</div>',
            unsafe_allow_html=True,
        )
        imp_mode_opts = ["Permutation Importance"]
        if active_model["coef_df"] is not None:
            imp_mode_opts.append("Standardized Coefficients")
        imp_mode = st.radio("View", options=imp_mode_opts, horizontal=True, key="imp_mode")

        if imp_mode == "Permutation Importance":
            perm_plot = active_model["perm_importance"].iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=perm_plot["importance"],
                    y=perm_plot["label"],
                    orientation="h",
                    marker_color=TEAL,
                    error_x=dict(type="data", array=perm_plot["std"], color="#475569", thickness=1.2),
                    hovertemplate="<b>%{y}</b><br>ΔR²: %{x:.4f} ± %{error_x.array:.4f}<extra></extra>",
                )
            )
            fig_fi.update_xaxes(title_text="Mean Decrease in Holdout R²")
        else:
            cdf = active_model["coef_df"].iloc[::-1]
            fig_fi = go.Figure(
                go.Bar(
                    x=cdf["coefficient"],
                    y=cdf["label"],
                    orientation="h",
                    marker_color=np.where(cdf["coefficient"] >= 0, TEAL, CORAL),
                    hovertemplate="<b>%{y}</b><br>Coefficient: %{x:.4f}<extra></extra>",
                )
            )
            title_txt = "Log-Space Coefficient" if active_model["is_log_target"] else "Rupee Coefficient (per scaled unit)"
            fig_fi.update_xaxes(title_text=title_txt)

        apply_chart_style(fig_fi, height=360)
        st.plotly_chart(fig_fi, width="stretch")

    with st.container(border=True):
        st.markdown('<div class="section-title">Largest Holdout Errors</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Properties where actual sale price diverged most from the estimate.</div>',
            unsafe_allow_html=True,
        )
        worst = eval_df.sort_values("abs_error", ascending=False).head(8)
        worst_disp = pd.DataFrame(
            {
                "Actual": worst["actual"].map(format_inr_short),
                "Predicted": worst["predicted"].map(format_inr_short),
                "Error": worst["residual"].map(
                    lambda v: f"+{format_inr_short(v)}" if v >= 0 else format_inr_short(v)
                ),
                "Area (sq. ft.)": worst["area"].map(lambda v: f"{int(v):,}"),
                "Bed / Bath": worst.apply(lambda r: f"{int(r['bedrooms'])} / {int(r['bathrooms'])}", axis=1),
                "AC": worst["airconditioning"].str.title(),
                "Pref. Area": worst["prefarea"].str.title(),
                "Furnishing": worst["furnishingstatus"].str.title(),
            }
        )
        st.dataframe(worst_disp, width="stretch", hide_index=True)

# =============================================================================
# TAB 4: EXPLORE DATASET
# =============================================================================
with tab_explore:
    short_select_labels = {
        "furnishingstatus": "Furnishing",
        "airconditioning": "AC",
        "prefarea": "Pref. Area",
        "bedrooms": "Bedrooms",
        "bathrooms": "Bathrooms",
        "stories": "Stories",
        "parking": "Parking",
    }

    with st.container(border=True):
        st.markdown('<div class="section-title">Filter Market Listings</div>', unsafe_allow_html=True)
        fc1, fc2, fc3, fc4 = st.columns([1.1, 1.2, 0.85, 0.85])
        with fc1:
            bed_opts = sorted(df["bedrooms"].unique().astype(int).tolist())
            f_beds = st.multiselect("Bedrooms", options=bed_opts, default=bed_opts)
        with fc2:
            f_furn = st.multiselect(
                "Furnishing",
                options=FURNISHING_OPTIONS,
                default=FURNISHING_OPTIONS,
                format_func=lambda s: s.title(),
            )
        with fc3:
            f_ac = st.selectbox("Air Conditioning", ["All", "Yes", "No"])
        with fc4:
            f_pref = st.selectbox("Preferred Area", ["All", "Yes", "No"])

        f_area = st.slider(
            "Lot Area Range (sq. ft.)",
            min_value=int(df["area"].min()),
            max_value=int(df["area"].max()),
            value=(int(df["area"].min()), int(df["area"].max())),
            step=100,
        )

    filt = df[
        df["bedrooms"].isin(f_beds)
        & df["furnishingstatus"].isin(f_furn)
        & df["area"].between(f_area[0], f_area[1])
    ].copy()
    if f_ac != "All":
        filt = filt[filt["airconditioning"] == f_ac.lower()]
    if f_pref != "All":
        filt = filt[filt["prefarea"] == f_pref.lower()]

    if filt.empty:
        st.warning("No listings match the active filters. Try widening your filter criteria.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Matching Listings", f"{len(filt):,}", f"{len(filt)/len(df)*100:.0f}% of total")
        k2.metric("Median Price", format_inr_short(filt["price"].median()))
        k3.metric("Average Area", f"{filt['area'].mean():,.0f} sq. ft.")
        k4.metric("Median ₹ / sq. ft.", f"₹{(filt['price']/filt['area']).median():,.0f}")

        # Precompute correlation matrix once for both price-correlation bars and heatmap
        corr_df = encode_features(filt).copy()
        furn_ord = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}
        corr_df["furnishingstatus"] = corr_df["furnishingstatus"].map(furn_ord).fillna(1)
        corr_df.insert(0, "price", filt["price"].to_numpy())
        corr = corr_df.corr(numeric_only=True)
        short_names = {
            "price": "Price",
            "area": "Area",
            "bedrooms": "Beds",
            "bathrooms": "Baths",
            "stories": "Stories",
            "parking": "Parking",
            "mainroad": "Main Rd",
            "guestroom": "Guest Rm",
            "basement": "Basement",
            "hotwaterheating": "Hot Water",
            "airconditioning": "AC",
            "prefarea": "Pref Area",
            "furnishingstatus": "Furnish",
        }

        ec1, ec2 = st.columns(2, gap="large")
        with ec1:
            with st.container(border=True):
                st.markdown('<div class="section-title">Price Distribution</div>', unsafe_allow_html=True)
                fig_hist = px.histogram(
                    filt,
                    x="price",
                    nbins=26,
                    color_discrete_sequence=[TEAL],
                    labels={"price": "Sale Price (₹)"},
                )
                med_val = float(filt["price"].median())
                fig_hist.add_vline(
                    x=med_val,
                    line_dash="dash",
                    line_color=SLATE,
                    annotation_text=f"Median: {format_inr_short(med_val)}",
                    annotation_position="top right",
                )
                apply_chart_style(fig_hist, height=320)
                st.plotly_chart(fig_hist, width="stretch")

        with ec2:
            with st.container(border=True):
                head_l, head_r = st.columns([1.2, 1])
                head_l.markdown('<div class="section-title">Price vs Lot Area</div>', unsafe_allow_html=True)
                color_by = head_r.selectbox(
                    "Color by",
                    options=["furnishingstatus", "airconditioning", "prefarea", "bedrooms", "stories"],
                    format_func=lambda c: short_select_labels.get(c, c),
                    label_visibility="collapsed",
                )
                fig_sc = px.scatter(
                    filt,
                    x="area",
                    y="price",
                    color=color_by,
                    labels={"area": "Lot Area (sq. ft.)", "price": "Sale Price (₹)", color_by: short_select_labels.get(color_by, color_by)},
                    opacity=0.82,
                    color_discrete_sequence=[TEAL, AMBER, "#3B82F6", "#8B5CF6", CORAL],
                    hover_data={"bedrooms": True, "bathrooms": True, "parking": True},
                )
                apply_chart_style(
                    fig_sc,
                    height=320,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_sc, width="stretch")

        ec3, ec4 = st.columns(2, gap="large")
        with ec3:
            with st.container(border=True):
                bh_l, bh_r = st.columns([1.2, 1])
                bh_l.markdown('<div class="section-title">Price by Category</div>', unsafe_allow_html=True)
                box_col = bh_r.selectbox(
                    "Group by",
                    options=["furnishingstatus", "bedrooms", "bathrooms", "stories", "parking", "airconditioning", "prefarea"],
                    format_func=lambda c: short_select_labels.get(c, c),
                    label_visibility="collapsed",
                    key="box_col",
                )
                box_df = filt.copy()
                box_df[box_col] = box_df[box_col].astype(str)
                fig_box = px.box(
                    box_df,
                    x=box_col,
                    y="price",
                    color=box_col,
                    color_discrete_sequence=[TEAL, "#0D9488", "#14B8A6", "#2DD4BF", "#5EEAD4", "#99F6E4"],
                    labels={box_col: short_select_labels.get(box_col, box_col), "price": "Sale Price (₹)"},
                )
                apply_chart_style(fig_box, height=340, showlegend=False)
                st.plotly_chart(fig_box, width="stretch")

        with ec4:
            with st.container(border=True):
                st.markdown('<div class="section-title">Correlation with Sale Price</div>', unsafe_allow_html=True)
                price_corr = (
                    corr["price"]
                    .drop(labels=["price"])
                    .fillna(0.0)
                    .sort_values(ascending=True)
                )
                fig_pc = go.Figure(
                    go.Bar(
                        x=price_corr.to_numpy(),
                        y=[short_names.get(c, c) for c in price_corr.index],
                        orientation="h",
                        marker_color=np.where(price_corr.to_numpy() >= 0, TEAL, CORAL),
                        text=[f"{v:+.2f}" for v in price_corr.to_numpy()],
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="<b>%{y}</b><br>Pearson r: %{x:+.3f}<extra></extra>",
                    )
                )
                max_r = max(0.3, float(np.abs(price_corr.to_numpy()).max()))
                fig_pc.update_xaxes(range=[-0.15 if price_corr.min() >= 0 else -max_r * 1.25, max_r * 1.25], title_text="Pearson Correlation (r)")
                apply_chart_style(fig_pc, height=340, margin=dict(l=16, r=48, t=28, b=28))
                st.plotly_chart(fig_pc, width="stretch")

        with st.container(border=True):
            st.markdown('<div class="section-title">Feature Correlation Matrix</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Pairwise Pearson correlations across numeric and encoded categorical features (full-width view for readability).</div>',
                unsafe_allow_html=True,
            )
            corr_labels = [short_names.get(c, c) for c in corr.columns]
            fig_hm = go.Figure(
                go.Heatmap(
                    z=corr.to_numpy(),
                    x=corr_labels,
                    y=corr_labels,
                    zmin=-1,
                    zmax=1,
                    colorscale=[[0, "#DC2626"], [0.5, "#F8FAFC"], [1, TEAL]],
                    text=np.round(corr.to_numpy(), 2),
                    texttemplate="%{text:.2f}",
                    textfont=dict(size=11),
                    hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
                    colorbar=dict(title="r", thickness=14),
                )
            )
            apply_chart_style(fig_hm, height=460, margin=dict(l=24, r=24, t=20, b=28))
            fig_hm.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_hm, width="stretch")

        with st.container(border=True):
            dl_l, dl_r = st.columns([3, 1])
            dl_l.markdown(f'<div class="section-title">Filtered Listings ({len(filt):,} rows)</div>', unsafe_allow_html=True)
            dl_r.download_button(
                "⬇ Export filtered CSV",
                data=filt.to_csv(index=False).encode("utf-8"),
                file_name="housing_filtered.csv",
                mime="text/csv",
                width="stretch",
            )
            st.dataframe(filt, width="stretch", hide_index=True, height=320)

st.markdown(
    '<div class="app-footer">Housing Price Predictor · Built with Streamlit, scikit-learn & Plotly · '
    'Model estimates are for analytical exploration and not formal real-estate appraisals.</div>',
    unsafe_allow_html=True,
)
