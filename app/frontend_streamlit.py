"""Owner: Garis — Frontend Streamlit MVP untuk Censoring-Aware Inventory & Demand Planner.

Desain visual:
- Tipografi terpadu: Plus Jakarta Sans (UI & judul) + IBM Plex Mono (angka & metrik tabular).
- Palet harmonis Botanical-Slate berkontras tinggi (#F4F6F2 canvas, #FFFFFF card, #17523B, #A9491B).
- Grafik interaktif Altair dengan hover tooltip dan legenda bersih.
- Ikon SVG geometris sederhana tanpa emoji/ikon AI generik.

Fitur sesuai Blueprint v4.3 Bagian 9:
1. Ringkasan Riset & Evaluasi (RQ1, RQ2, Selection 70-79, Calibration 80-90, Test 91-97, SHAP).
2. Audit Permintaan Hilang (berlabel estimasi) beserta strip timeline per jam 06-21.
3. Planner 7 Hari, Slider Risiko (P15/P50/P85/Newsvendor), & Simulasi What-If.
4. Kalkulator & Ekspor Purchase Order (PO) berbasis MOQ/pack-size.
5. Unggahan Per Jam (2-Stage) vs Harian (Model Tersensor Tersendiri) & Fine-Tuning Holdout Waktu.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.calibration import apply_conformal_intervals, compute_order_quantity
from src.config import ARTIFACTS_DIR, CONFORMAL_SCALE_EPS, RECONSTRUCTION_HOURS
from src.daily_censored import fine_tune_store_with_holdout
from src.features import build_features
from src.forecasting import Stage2Model, _prepare_xy
from src.recovery import predict_and_reconstruct_dataset

FINAL_EVAL_DIR = ARTIFACTS_DIR / "final_eval"
EXAMPLES_DIR = ROOT / "examples"

# Palet warna terpadu (kontras tinggi WCAG AA/AAA)
PALETTE = {
    "bg": "#F4F6F2",
    "surface": "#FFFFFF",
    "surface_alt": "#EEF2EC",
    "border": "#CBD3C8",
    "border_hover": "#95A89C",
    "ink": "#111915",
    "muted": "#3D4942",
    "forest": "#17523B",
    "forest_soft": "#D4E7DD",
    "terracotta": "#A9491B",
    "terracotta_soft": "#FBECE4",
    "slate": "#334155",
}

# Ikon SVG geometris minimalis (16x16)
SVG_ICONS = {
    "grid": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "activity": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "sliders": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    "clipboard": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><rect x="8" y="2" width="8" height="4" rx="1" ry="1"/></svg>',
    "upload": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>',
    "clock": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
}


def _configure_altair(chart: alt.Chart, height: int = 290) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure(background=PALETTE["surface"], font="Plus Jakarta Sans")
        .configure_view(strokeWidth=0, fill=PALETTE["surface"])
        .configure_axis(
            labelColor=PALETTE["ink"],
            titleColor=PALETTE["muted"],
            gridColor=PALETTE["surface_alt"],
            domainColor=PALETTE["border"],
            tickColor=PALETTE["border"],
            labelFont="IBM Plex Mono",
            labelFontSize=11,
            titleFont="Plus Jakarta Sans",
            titleFontSize=12,
            titleFontWeight=600,
        )
        .configure_legend(
            labelColor=PALETTE["ink"],
            titleColor=PALETTE["muted"],
            labelFont="Plus Jakarta Sans",
            labelFontSize=12,
            orient="top",
        )
        .configure_title(
            color=PALETTE["ink"],
            font="Plus Jakarta Sans",
            fontSize=14,
            fontWeight=700,
            anchor="start",
        )
    )


def inject_theme() -> None:
    st.set_page_config(
        page_title="FreshRetail Inventory & Demand Planner",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        html, body, .stApp, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {PALETTE['ink']} !important;
            background-color: {PALETTE['bg']} !important;
        }}
        .stApp p, .stApp label, .stApp span, .stApp li, .stApp div {{
            color: {PALETTE['ink']};
        }}
        .stApp small, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{
            color: {PALETTE['muted']} !important;
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3.5rem;
            max-width: 1280px;
        }}
        h1, h2, h3, h4 {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: {PALETTE['ink']} !important;
            letter-spacing: -0.02em;
            font-weight: 700;
        }}
        code, pre, .mono, [data-testid="stMetricValue"] {{
            font-family: 'IBM Plex Mono', monospace !important;
            font-variant-numeric: tabular-nums;
            color: {PALETTE['ink']} !important;
        }}
        code {{
            background-color: {PALETTE['surface_alt']} !important;
            padding: 0.12rem 0.36rem;
            border-radius: 4px;
            font-size: 0.84em;
        }}
        header[data-testid="stHeader"] {{
            background-color: {PALETTE['bg']} !important;
        }}
        [data-testid="stMetricLabel"] * {{
            color: {PALETTE['muted']} !important;
            font-weight: 600 !important;
        }}
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"] > input,
        [data-testid="stFileUploaderDropzone"] {{
            background-color: {PALETTE['surface']} !important;
            border-color: {PALETTE['border']} !important;
            color: {PALETTE['ink']} !important;
        }}
        [data-baseweb="select"] *,
        [data-baseweb="input"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSlider"] *,
        [data-testid="stRadio"] * {{
            color: {PALETTE['ink']} !important;
        }}
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [role="listbox"],
        [role="option"] {{
            background-color: {PALETTE['surface']} !important;
            color: {PALETTE['ink']} !important;
        }}
        [role="option"]:hover {{
            background-color: {PALETTE['forest_soft']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stNumberInput"] button {{
            background-color: {PALETTE['surface_alt']} !important;
            color: {PALETTE['ink']} !important;
            border: 1px solid {PALETTE['border']} !important;
        }}
        [data-testid="stFileUploaderDropzone"] button *,
        [data-testid="stNumberInput"] button * {{
            color: {PALETTE['ink']} !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {PALETTE['surface']} !important;
            border: 1px solid {PALETTE['border']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
            color: {PALETTE['ink']} !important;
            font-weight: 600 !important;
        }}

        /* Masthead Banner */
        .masthead {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-top: 3px solid {PALETTE['forest']};
            border-radius: 12px;
            padding: 1.25rem 1.45rem;
            margin-bottom: 1.25rem;
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1.2rem;
            flex-wrap: wrap;
        }}
        .masthead-kicker {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.74rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {PALETTE['forest']};
            font-weight: 600;
            margin-bottom: 0.3rem;
        }}
        .masthead-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {PALETTE['ink']};
            margin: 0;
            line-height: 1.2;
        }}
        .masthead-sub {{
            font-size: 0.9rem;
            color: {PALETTE['muted']};
            margin-top: 0.35rem;
            max-width: 720px;
        }}
        .meta-strip {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.75rem;
        }}
        .meta-chip {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.75rem;
            padding: 0.25rem 0.6rem;
            border-radius: 6px;
            background: {PALETTE['surface_alt']};
            border: 1px solid {PALETTE['border']};
            color: {PALETTE['ink']};
        }}
        .status-pill {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.77rem;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            background: {PALETTE['surface_alt']};
            border: 1px solid {PALETTE['border']};
            color: {PALETTE['ink']};
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            font-weight: 500;
        }}
        .dot-live {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: {PALETTE['forest']};
            display: inline-block;
        }}
        .dot-warn {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: {PALETTE['terracotta']};
            display: inline-block;
        }}

        /* KPI Cards */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 0.95rem;
            margin-bottom: 1.25rem;
        }}
        .kpi-card {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-top: 3px solid {PALETTE['forest']};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            transition: border-color 0.15s ease;
        }}
        .kpi-card.warn {{
            border-top-color: {PALETTE['terracotta']};
        }}
        .kpi-card.slate {{
            border-top-color: {PALETTE['slate']};
        }}
        .kpi-card:hover {{
            border-color: {PALETTE['border_hover']};
        }}
        .kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.4rem;
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 700;
            color: {PALETTE['muted']};
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .kpi-badge {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            font-weight: 600;
            padding: 0.14rem 0.45rem;
            border-radius: 4px;
            background: {PALETTE['forest_soft']};
            color: {PALETTE['forest']};
        }}
        .kpi-badge.warn {{
            background: {PALETTE['terracotta_soft']};
            color: {PALETTE['terracotta']};
        }}
        .kpi-badge.slate {{
            background: {PALETTE['surface_alt']};
            color: {PALETTE['slate']};
        }}
        .kpi-val {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.45rem;
            font-weight: 600;
            color: {PALETTE['ink']};
            line-height: 1.2;
        }}
        .kpi-note {{
            font-size: 0.8rem;
            color: {PALETTE['muted']};
            margin-top: 0.35rem;
        }}

        /* Section headers & Callouts */
        .section-head {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 1.02rem;
            font-weight: 700;
            color: {PALETTE['ink']};
            margin: 1.15rem 0 0.7rem 0;
            padding-bottom: 0.4rem;
            border-bottom: 1px solid {PALETTE['surface_alt']};
        }}
        .section-head svg {{
            color: {PALETTE['forest']};
            flex-shrink: 0;
        }}
        .callout-neutral {{
            background: {PALETTE['surface']};
            border: 1px solid {PALETTE['border']};
            border-left: 3px solid {PALETTE['forest']};
            border-radius: 8px;
            padding: 0.8rem 1rem;
            font-size: 0.86rem;
            color: {PALETTE['ink']};
            margin: 0.65rem 0 1rem 0;
        }}
        .callout-warn {{
            background: {PALETTE['terracotta_soft']};
            border: 1px solid #E5C2AF;
            border-left: 3px solid {PALETTE['terracotta']};
            border-radius: 8px;
            padding: 0.8rem 1rem;
            font-size: 0.86rem;
            color: {PALETTE['ink']};
            margin: 0.65rem 0 1rem 0;
        }}

        /* 16-hour strip */
        .hour-strip {{
            display: grid;
            grid-template-columns: repeat(16, minmax(0, 1fr));
            gap: 4px;
            margin: 0.5rem 0 1rem 0;
        }}
        .hour-cell {{
            border-radius: 6px;
            padding: 0.45rem 0.2rem;
            text-align: center;
            border: 1px solid {PALETTE['border']};
            background: {PALETTE['forest_soft']};
        }}
        .hour-cell.oos {{
            background: {PALETTE['terracotta_soft']};
            border-color: #DFB59E;
        }}
        .hour-t {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.68rem;
            font-weight: 600;
            color: {PALETTE['ink']};
        }}
        .hour-v {{
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.7rem;
            color: {PALETTE['muted']};
            margin-top: 2px;
        }}

        /* Tabs & Buttons */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.5rem;
            border-bottom: 1px solid {PALETTE['border']};
            background: transparent;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 600;
            font-size: 0.92rem;
            color: {PALETTE['muted']} !important;
            padding: 0.65rem 0.2rem;
            background: transparent;
        }}
        .stTabs [aria-selected="true"] {{
            color: {PALETTE['forest']} !important;
            border-bottom: 2px solid {PALETTE['forest']} !important;
        }}
        .stButton > button, .stDownloadButton > button {{
            background-color: {PALETTE['forest']} !important;
            color: #FFFFFF !important;
            border: 1px solid {PALETTE['forest']} !important;
            border-radius: 7px;
            font-weight: 600;
            font-size: 0.86rem;
            padding: 0.48rem 1.05rem;
        }}
        .stButton > button *, .stDownloadButton > button * {{
            color: #FFFFFF !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            background-color: #103D2B !important;
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, icon_key: str) -> None:
    svg = SVG_ICONS.get(icon_key, "")
    st.markdown(f'<div class="section-head">{svg}<span>{title}</span></div>', unsafe_allow_html=True)


def kpi_card(label: str, value: str, note: str = "", badge: str = "", tone: str = "forest") -> str:
    tone_cls = f" {tone}" if tone in ("warn", "slate") else ""
    badge_html = f'<span class="kpi-badge{tone_cls}">{badge}</span>' if badge else ""
    return (
        f'<div class="kpi-card{tone_cls}">'
        f'<div class="kpi-top"><span class="kpi-label">{label}</span>{badge_html}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f'</div>'
    )


@st.cache_resource(show_spinner=False)
def load_runtime_bundle() -> Dict[str, Any]:
    def _read_json(p: Path) -> Optional[dict]:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _read_csv(p: Path) -> Optional[pd.DataFrame]:
        return pd.read_csv(p) if p.exists() else None

    champ_path = FINAL_EVAL_DIR / "champion_model_le79.joblib"
    conf_path = FINAL_EVAL_DIR / "conformal_quantiles_80_90.joblib"
    daily_path = FINAL_EVAL_DIR / "daily_censored_model_le79.joblib"
    s1_imp_path = ARTIFACTS_DIR / "stage1_imputer_cutoff_90.joblib"
    if not s1_imp_path.exists():
        s1_imp_path = ARTIFACTS_DIR / "stage1_imputer_cutoff_79.joblib"

    data_path = None
    for cand in (
        ARTIFACTS_DIR / "sample_5000.parquet",
        ARTIFACTS_DIR / "sample_2000.parquet",
        ARTIFACTS_DIR / "mini_sample_200.parquet",
    ):
        if cand.exists():
            data_path = cand
            break

    rec_path = None
    for cand in (
        ARTIFACTS_DIR / "recovered_daily_cutoff_90.parquet",
        ARTIFACTS_DIR / "recovered_daily_cutoff_79.parquet",
    ):
        if cand.exists():
            rec_path = cand
            break

    return {
        "champion": joblib.load(champ_path) if champ_path.exists() else None,
        "conformal": joblib.load(conf_path) if conf_path.exists() else None,
        "daily_model": joblib.load(daily_path) if daily_path.exists() else None,
        "stage1_imputer": joblib.load(s1_imp_path) if s1_imp_path.exists() else None,
        "stage1_summary": _read_json(ARTIFACTS_DIR / "stage1_summary.json"),
        "stage1_metrics": _read_csv(ARTIFACTS_DIR / "stage1_synthetic_metrics.csv"),
        "final_summary": _read_json(FINAL_EVAL_DIR / "final_eval_summary.json"),
        "selection_df": _read_csv(FINAL_EVAL_DIR / "selection_70_79_metrics.csv"),
        "horizon_df": _read_csv(FINAL_EVAL_DIR / "test_91_97_by_horizon.csv"),
        "volume_df": _read_csv(FINAL_EVAL_DIR / "test_91_97_by_volume_tier.csv"),
        "stockout_df": _read_csv(FINAL_EVAL_DIR / "test_91_97_by_stockout_tier.csv"),
        "feat_imp_df": _read_csv(FINAL_EVAL_DIR / "champion_feature_importance.csv"),
        "sim_df": _read_csv(FINAL_EVAL_DIR / "business_simulation_91_97.csv"),
        "data_path": data_path,
        "rec_path": rec_path,
    }


@st.cache_data(show_spinner=False)
def load_sample_df(data_path_str: str, rec_path_str: Optional[str]) -> pd.DataFrame:
    df = pd.read_parquet(data_path_str)
    if rec_path_str and Path(rec_path_str).exists():
        rec = pd.read_parquet(rec_path_str)[["series_id", "day", "recovered_sales"]]
        df = df.merge(rec, on=["series_id", "day"], how="left")
        df["recovered_sales"] = df["recovered_sales"].fillna(df["sale_amount"])
    else:
        df["recovered_sales"] = df["sale_amount"]
    return df


def _local_drivers(model: Stage2Model, feat_row: pd.DataFrame, top_k: int = 8) -> pd.DataFrame:
    X_raw = _prepare_xy(feat_row, model.columns)
    try:
        if model.algorithm == "ridge":
            pre = model.model.named_steps["preprocess"]
            est = model.model.named_steps["model"]
            names = list(pre.get_feature_names_out())
            Xt = pre.transform(X_raw)
            if hasattr(Xt, "toarray"):
                Xt = Xt.toarray()
            contrib = np.asarray(Xt[0], dtype=float) * np.asarray(est.coef_, dtype=float).ravel()
        elif model.algorithm in ("xgboost", "random_forest"):
            import shap

            if model.algorithm == "xgboost":
                for c, levels in model.category_levels.items():
                    X_raw[c] = pd.Categorical(X_raw[c], categories=levels)
                names = list(X_raw.columns)
                sv = shap.TreeExplainer(model.model).shap_values(X_raw)
            else:
                pre = model.model.named_steps["preprocess"]
                est = model.model.named_steps["model"]
                names = list(pre.get_feature_names_out())
                Xt = pre.transform(X_raw)
                if hasattr(Xt, "toarray"):
                    Xt = Xt.toarray()
                sv = shap.TreeExplainer(est).shap_values(Xt)
            contrib = np.asarray(sv[0], dtype=float).ravel()
        else:
            return pd.DataFrame()
    except Exception:
        return pd.DataFrame()

    rows = [{"Fitur": str(n), "Kontribusi": float(v)} for n, v in zip(names, contrib)]
    return (
        pd.DataFrame(rows)
        .assign(_abs=lambda d: d["Kontribusi"].abs())
        .sort_values("_abs", ascending=False)
        .head(top_k)
        .drop(columns="_abs")
    )


def _compute_risk_curve(intervals: Dict[float, np.ndarray], risk_mode: str, critical_ratio: float) -> np.ndarray:
    if risk_mode == "P15 (Konservatif)":
        return intervals[0.15]
    if risk_mode == "P50 (Median)":
        return intervals[0.50]
    if risk_mode == "P85 (Proteksi Stok)":
        return intervals[0.85]
    if critical_ratio >= 0.5:
        w = min(1.0, (critical_ratio - 0.5) / 0.35)
        return (1.0 - w) * intervals[0.50] + w * intervals[0.85]
    w = max(0.0, (critical_ratio - 0.15) / 0.35)
    return (1.0 - w) * intervals[0.15] + w * intervals[0.50]


def render_research_tab(bundle: Dict[str, Any]) -> None:
    final_sum = bundle["final_summary"]
    if not final_sum:
        st.markdown(
            '<div class="callout-warn">Artefak evaluasi final belum tersedia. Jalankan <code>scripts/run_stage1.py</code>, <code>scripts/run_stage2.py</code>, dan <code>scripts/run_stage3_eval.py</code> terlebih dahulu.</div>',
            unsafe_allow_html=True,
        )
        return

    champ_m = final_sum.get("test_91_97_champion_metrics", {})
    iv_m = final_sum.get("test_91_97_interval_metrics", {})
    boot_store = final_sum.get("rq2_block_bootstrap_store", {})
    raw_m = final_sum.get("test_91_97_raw_same_algo_metrics", {})
    ts_m = final_sum.get("test_91_97_two_stage_same_algo_metrics", {})

    diff_val = boot_store.get("rmse_diff_two_stage_minus_raw", 0.0)
    ci_lo = boot_store.get("ci95_low", 0.0)
    ci_hi = boot_store.get("ci95_high", 0.0)
    sig = bool(boot_store.get("significant_improvement"))

    cards = [
        kpi_card("Model Champion", str(final_sum.get("selection_champion", "-")), "Terbaik pada jendela seleksi 70-79", badge="Seleksi", tone="forest"),
        kpi_card("RMSE Test Final (91-97)", f"{champ_m.get('rmse', 0):.4f}", f"WAPE pooled: {champ_m.get('wape_pooled', 0)*100:.2f}% | R2: {champ_m.get('r2', 0):.3f}", badge="Test 1x", tone="slate"),
        kpi_card("Cakupan Interval (PICP)", f"{iv_m.get('picp_p15_p85', 0)*100:.1f}%", "Target nominal P15-P85: 70.0%", badge="Conformal", tone="forest"),
        kpi_card(
            "RQ2 Selisih RMSE (TS - Raw)",
            f"{diff_val:+.4f}",
            f"CI 95% per toko: [{ci_lo:+.4f}, {ci_hi:+.4f}]",
            badge="Signifikan" if sig else "Negatif",
            tone="forest" if sig else "warn",
        ),
    ]
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        section_header("RQ1: Pemulihan Permintaan (Synthetic Censoring)", "activity")
        s1_df = bundle["stage1_metrics"]
        if s1_df is not None and not s1_df.empty:
            plot_s1 = s1_df.copy()
            plot_s1["Kandidat"] = [f"{r.algo} (r={int(r.pseudo_rounds)})" for _, r in plot_s1.iterrows()]
            plot_s1["Status"] = np.where(plot_s1["passes_wpe_guard"], "Lolos |WPE| <= 3%", "Melebihi 3%")
            plot_s1["WPE_pct"] = plot_s1["wpe"] * 100.0
            chart_s1 = (
                alt.Chart(plot_s1)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Kandidat:N", sort=None, title="Kandidat & Putaran Pseudo-Label"),
                    y=alt.Y("rmse:Q", title="RMSE Synthetic Censoring", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(domain=["Lolos |WPE| <= 3%", "Melebihi 3%"], range=[PALETTE["forest"], PALETTE["terracotta"]]),
                        title="",
                    ),
                    tooltip=[
                        alt.Tooltip("algo:N", title="Algoritma"),
                        alt.Tooltip("pseudo_rounds:Q", title="Pseudo Rounds"),
                        alt.Tooltip("rmse:Q", title="RMSE", format=".5f"),
                        alt.Tooltip("WPE_pct:Q", title="WPE (%)", format="+.2f"),
                        alt.Tooltip("Status:N", title="Status Guard"),
                    ],
                )
            )
            st.altair_chart(_configure_altair(chart_s1, height=280), use_container_width=True)
            st.dataframe(s1_df[["algo", "pseudo_rounds", "rmse", "mae", "wpe", "passes_wpe_guard"]], use_container_width=True, hide_index=True)

    with col_right:
        section_header("RQ2: Error Forecast per Horizon (Test 91-97)", "grid")
        h_df = bundle["horizon_df"]
        if h_df is not None and not h_df.empty:
            long_h = h_df.melt(
                id_vars=["horizon_day", "wape_champion", "picp_p15_p85"],
                value_vars=["rmse_raw", "rmse_two_stage"],
                var_name="Metode",
                value_name="RMSE",
            )
            long_h["Metode"] = long_h["Metode"].replace({"rmse_raw": "Raw (Algoritma Sama)", "rmse_two_stage": "Two-Stage (Pulihan)"})
            chart_h = (
                alt.Chart(long_h)
                .mark_line(point=alt.OverlayMarkDef(size=65), strokeWidth=2.4)
                .encode(
                    x=alt.X("horizon_day:O", title="Horizon Prediksi (T+h)"),
                    y=alt.Y("RMSE:Q", title="RMSE Hari Bersih", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Metode:N",
                        scale=alt.Scale(domain=["Two-Stage (Pulihan)", "Raw (Algoritma Sama)"], range=[PALETTE["forest"], PALETTE["terracotta"]]),
                        title="",
                    ),
                    tooltip=[
                        alt.Tooltip("horizon_day:O", title="Horizon"),
                        alt.Tooltip("Metode:N", title="Metode"),
                        alt.Tooltip("RMSE:Q", title="RMSE", format=".4f"),
                        alt.Tooltip("picp_p15_p85:Q", title="PICP", format=".3f"),
                    ],
                )
            )
            st.altair_chart(_configure_altair(chart_h, height=280), use_container_width=True)
            st.dataframe(
                h_df[["horizon_day", "rmse_raw", "rmse_two_stage", "wape_champion", "picp_p15_p85", "wilcoxon_p_holm"]],
                use_container_width=True,
                hide_index=True,
            )

    col_a, col_b = st.columns(2)
    with col_a:
        section_header("Ablation & Seleksi Kandidat (Hari 70-79)", "sliders")
        sel_df = bundle["selection_df"]
        if sel_df is not None and not sel_df.empty:
            st.dataframe(
                sel_df[["candidate", "mode", "algorithm", "rmse", "mae", "wape_pooled", "wpe", "inference_ms"]],
                use_container_width=True,
                hide_index=True,
            )
    with col_b:
        section_header("Penggerak Utama Model (SHAP / Koefisien)", "activity")
        imp_df = bundle["feat_imp_df"]
        if imp_df is not None and not imp_df.empty:
            top = imp_df.head(10).copy()
            top["feature"] = top["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
            chart_imp = (
                alt.Chart(top)
                .mark_bar(color=PALETTE["forest"], cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("importance:Q", title="Mean |SHAP| atau |Koefisien|"),
                    y=alt.Y("feature:N", sort="-x", title=""),
                    tooltip=[
                        alt.Tooltip("feature:N", title="Fitur"),
                        alt.Tooltip("importance:Q", title="Importance", format=".4f"),
                    ],
                )
            )
            st.altair_chart(_configure_altair(chart_imp, height=300), use_container_width=True)

    with st.expander("Detail Kalibrasi Conformal, Breakdown Segmen (Volume & Stockout), Model Harian, & Simulasi Bisnis"):
        c1, c2 = st.columns(2)
        with c1:
            if bundle["volume_df"] is not None:
                st.markdown("**Breakdown Test 91-97 per Volume Tier**")
                st.dataframe(bundle["volume_df"], use_container_width=True, hide_index=True)
            st.markdown("**Validasi Model Tersensor Harian (vs Agregasi Per Jam, Hari 80-90)**")
            st.json(final_sum.get("daily_censored_model_val_80_90", {}))
        with c2:
            if bundle["stockout_df"] is not None:
                st.markdown("**Breakdown Test 91-97 per Stockout Tier**")
                st.dataframe(bundle["stockout_df"], use_container_width=True, hide_index=True)
            if bundle["sim_df"] is not None and not bundle["sim_df"].empty:
                st.markdown("**Simulasi Skenario Order 91-97 (Cu=Rp15.000, Co=Rp5.000, MOQ=6)**")
                st.dataframe(bundle["sim_df"], use_container_width=True, hide_index=True)
        if raw_m and ts_m:
            st.caption(
                f"Perbandingan Test 91-97 (algoritma sama): Raw RMSE={raw_m.get('rmse', 0):.4f} "
                f"(WAPE={raw_m.get('wape_pooled', 0)*100:.2f}%) vs Two-Stage RMSE={ts_m.get('rmse', 0):.4f} "
                f"(WAPE={ts_m.get('wape_pooled', 0)*100:.2f}%)."
            )


def render_audit_tab(df: pd.DataFrame) -> None:
    section_header("Audit Permintaan Hilang (Estimasi Pemulihan Tahap 1)", "activity")
    st.markdown(
        '<div class="callout-neutral"><strong>Label Estimasi:</strong> Permintaan laten pada jam stockout merupakan <em>estimasi model regresi tersensor</em> (bukan angka penjualan aktual yang terukur).</div>',
        unsafe_allow_html=True,
    )

    series_stats = (
        df.groupby("series_id", as_index=False)
        .agg(
            store_id=("store_id", "first"),
            category=("first_category_id", "first"),
            stockout_days=("stock_hour6_22_cnt", lambda s: int((s > 0).sum())),
            total_obs=("sale_amount", "sum"),
            total_rec=("recovered_sales", "sum"),
        )
        .assign(est_lost=lambda d: np.maximum(0.0, d["total_rec"] - d["total_obs"]))
        .sort_values("est_lost", ascending=False)
    )

    top_ids = series_stats["series_id"].tolist()
    c_sel, c_meta = st.columns([1.3, 2.7])
    with c_sel:
        selected_sid = st.selectbox("Pilih Series ID (urut dari estimasi kehilangan tertinggi)", top_ids)

    sub = df.loc[df["series_id"] == selected_sid].sort_values("day").copy()
    sub["est_lost_sales"] = np.maximum(0.0, sub["recovered_sales"] - sub["sale_amount"])
    row_stat = series_stats.loc[series_stats["series_id"] == selected_sid].iloc[0]

    with c_meta:
        cards = [
            kpi_card("Store / Kategori", f"{int(row_stat['store_id'])} / {int(row_stat['category'])}", f"Hari stockout: {int(row_stat['stockout_days'])} dari {len(sub)} hari", badge="Profil SKU", tone="slate"),
            kpi_card("Penjualan Tercatat", f"{row_stat['total_obs']:.2f}", "Total observed_sales (hari 1-90)", badge="Aktual", tone="forest"),
            kpi_card("Estimasi Permintaan Hilang", f"+{row_stat['est_lost']:.2f}", "Selisih pulihan vs penjualan kasir", badge="Estimasi", tone="warn"),
        ]
        st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

    base = alt.Chart(sub).encode(x=alt.X("day:Q", title="Hari ke-", axis=alt.Axis(tickMinStep=5)))
    area_gap = base.mark_area(color=PALETTE["terracotta_soft"], opacity=0.85).encode(
        y=alt.Y("sale_amount:Q", title="Permintaan Harian (Ternormalisasi)"),
        y2="recovered_sales:Q",
    )
    line_obs = base.mark_line(color=PALETTE["slate"], strokeWidth=1.8).encode(
        y="sale_amount:Q",
        tooltip=[
            alt.Tooltip("day:Q", title="Hari"),
            alt.Tooltip("sale_amount:Q", title="Tercatat", format=".3f"),
            alt.Tooltip("recovered_sales:Q", title="Pulihan (Estimasi)", format=".3f"),
            alt.Tooltip("est_lost_sales:Q", title="Est. Hilang", format=".3f"),
            alt.Tooltip("stock_hour6_22_cnt:Q", title="Jam Habis (06-21)"),
        ],
    )
    line_rec = base.mark_line(color=PALETTE["forest"], strokeWidth=2.0, strokeDash=[5, 3]).encode(y="recovered_sales:Q")
    st.altair_chart(_configure_altair(area_gap + line_obs + line_rec, height=310), use_container_width=True)
    st.caption("Garis abu-abu: penjualan tercatat. Garis hijau putus-putus: permintaan pulihan (Estimasi). Area merah muda: gap stockout.")

    so_days = sub.loc[sub["stock_hour6_22_cnt"] > 0, "day"].tolist()
    if so_days and "hours_sale" in sub.columns and "hours_stock_status" in sub.columns:
        section_header("Inspeksi Strip Stok Per Jam (06:00 - 21:00)", "clock")
        chosen_day = st.selectbox("Pilih Hari Stockout", so_days)
        drow = sub.loc[sub["day"] == chosen_day].iloc[0]
        h_sale = np.asarray(drow["hours_sale"], dtype=float)[RECONSTRUCTION_HOURS[0]:RECONSTRUCTION_HOURS[-1] + 1]
        h_oos = np.asarray(drow["hours_stock_status"], dtype=int)[RECONSTRUCTION_HOURS[0]:RECONSTRUCTION_HOURS[-1] + 1]

        cells_html = []
        for h_idx, sale_v, oos_v in zip(RECONSTRUCTION_HOURS, h_sale, h_oos):
            cls = "hour-cell oos" if oos_v == 1 else "hour-cell"
            lbl = "OOS" if oos_v == 1 else "OK"
            cells_html.append(
                f'<div class="{cls}"><div class="hour-t">{h_idx:02d}:00</div>'
                f'<div class="hour-v">{lbl} &middot; {sale_v:.2f}</div></div>'
            )
        st.markdown(f'<div class="hour-strip">{"".join(cells_html)}</div>', unsafe_allow_html=True)


def render_planner_tab(bundle: Dict[str, Any], df: pd.DataFrame) -> None:
    section_header("Planner 7 Hari, Slider Risiko & Simulasi What-If", "sliders")
    champ_bundle = bundle["champion"]
    conformal_map = bundle["conformal"]
    if champ_bundle is None:
        st.warning("Model champion belum tersedia di artifacts/final_eval/.")
        return

    model: Stage2Model = champ_bundle["model"]
    hist_col = str(champ_bundle["history_col"])
    if hist_col not in df.columns:
        hist_col = "sale_amount"

    col_ctrl, col_viz = st.columns([1.15, 2.25])
    with col_ctrl:
        series_ids = sorted(df["series_id"].unique().tolist())
        sid = st.selectbox("Series ID Target", series_ids, key="planner_sid")
        risk_mode = st.radio(
            "Profil Risiko Persediaan",
            ["P85 (Proteksi Stok)", "P50 (Median)", "P15 (Konservatif)", "Newsvendor Kritis"],
            index=0,
        )
        cu_idr = st.number_input("Margin per Unit Cu (Rp)", min_value=100.0, value=15000.0, step=1000.0)
        co_idr = st.number_input("Biaya Sisa / Spoilage Co (Rp)", min_value=100.0, value=5000.0, step=1000.0)
        on_hand = st.number_input("Stok On-Hand Saat Ini", min_value=0.0, value=0.0, step=1.0)
        in_transit = st.number_input("Stok In-Transit", min_value=0.0, value=0.0, step=1.0)
        moq = st.number_input("MOQ / Pack-Size", min_value=1, value=6, step=1)
        what_if_disc = st.slider("What-If Rencana Diskon (0 = Normal)", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    sub = df.loc[df["series_id"] == sid].sort_values("day").copy()
    origin = int(min(90, sub["day"].max()))
    if what_if_disc > 0:
        sub.loc[sub["day"] == origin, "planned_discount"] = float(what_if_disc)

    feats = build_features(
        sub.loc[sub["day"] <= origin],
        cutoff=origin,
        history_col=hist_col,
        include_substitution=bool(champ_bundle["include_substitution"]),
    )
    point_preds = model.predict(feats)
    q_map = (conformal_map or {}).get("__global__", {0.15: -0.5, 0.50: 0.0, 0.85: 0.8})
    intervals = apply_conformal_intervals(point_preds, q_map, c=CONFORMAL_SCALE_EPS)
    cr = float(cu_idr / (cu_idr + co_idr))
    selected_curve = _compute_risk_curve(intervals, risk_mode, cr)
    cum_target = float(np.sum(selected_curve))
    rec_order = compute_order_quantity(cum_target, on_hand=on_hand, in_transit=in_transit, moq_pack_size=int(moq))

    with col_viz:
        cards = [
            kpi_card("Rasio Kritis Newsvendor", f"{cr*100:.1f}%", "Cu / (Cu + Co)", badge="Newsvendor", tone="slate"),
            kpi_card("Permintaan 7 Hari (Risiko)", f"{cum_target:.2f}", f"Profil: {risk_mode}", badge="Forecast", tone="forest"),
            kpi_card("Rekomendasi Order (PO)", f"{rec_order} unit", f"Dibulatkan ke MOQ {int(moq)}", badge="Order", tone="warn" if rec_order > 0 else "forest"),
        ]
        st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

        f_plot = pd.DataFrame(
            {
                "target_day": feats["target_day"].to_numpy(),
                "p15": intervals[0.15],
                "p50": intervals[0.50],
                "p85": intervals[0.85],
                "risk_selected": selected_curve,
            }
        )
        f_base = alt.Chart(f_plot).encode(x=alt.X("target_day:O", title=f"Target Hari (Origin = Hari {origin})"))
        band = f_base.mark_area(color=PALETTE["forest_soft"], opacity=0.85).encode(
            y=alt.Y("p15:Q", title="Prediksi Permintaan"),
            y2="p85:Q",
        )
        med = f_base.mark_line(color=PALETTE["forest"], strokeWidth=2.3, point=alt.OverlayMarkDef(size=60)).encode(
            y="p50:Q",
            tooltip=[
                alt.Tooltip("target_day:O", title="Target Hari"),
                alt.Tooltip("p15:Q", title="P15", format=".3f"),
                alt.Tooltip("p50:Q", title="P50 Median", format=".3f"),
                alt.Tooltip("p85:Q", title="P85", format=".3f"),
                alt.Tooltip("risk_selected:Q", title="Target Risiko", format=".3f"),
            ],
        )
        risk_line = f_base.mark_line(color=PALETTE["terracotta"], strokeWidth=2.2, strokeDash=[5, 3], point=alt.OverlayMarkDef(size=55)).encode(
            y="risk_selected:Q"
        )
        st.altair_chart(_configure_altair(band + med + risk_line, height=300), use_container_width=True)
        st.caption("Area hijau muda: interval conformal P15-P85. Garis hijau: median P50. Garis oranye putus-putus: target risiko terpilih.")

        st.markdown(
            '<div class="callout-neutral"><strong>Catatan Metodologis:</strong> Simulasi What-If dan kontribusi fitur mencerminkan <em>prediksi model dari pola historis</em>, bukan efek kausal dari perubahan diskon atau cuaca.</div>',
            unsafe_allow_html=True,
        )
        drivers = _local_drivers(model, feats.iloc[[0]])
        if not drivers.empty:
            drivers["Fitur"] = drivers["Fitur"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
            drivers["Arah"] = np.where(drivers["Kontribusi"] >= 0, "Positif", "Negatif")
            d_chart = (
                alt.Chart(drivers)
                .mark_bar(cornerRadiusTopRight=3, cornerRadiusBottomRight=3)
                .encode(
                    x=alt.X("Kontribusi:Q", title="Kontribusi terhadap Prediksi T+1"),
                    y=alt.Y("Fitur:N", sort="-x", title=""),
                    color=alt.Color(
                        "Arah:N",
                        scale=alt.Scale(domain=["Positif", "Negatif"], range=[PALETTE["forest"], PALETTE["terracotta"]]),
                        title="",
                    ),
                    tooltip=[alt.Tooltip("Fitur:N"), alt.Tooltip("Kontribusi:Q", format="+.4f")],
                )
            )
            st.altair_chart(_configure_altair(d_chart, height=230), use_container_width=True)


def render_po_tab(bundle: Dict[str, Any], df: pd.DataFrame) -> None:
    section_header("Generator Purchase Order (PO) Multi-SKU", "clipboard")
    champ_bundle = bundle["champion"]
    conformal_map = bundle["conformal"]
    if champ_bundle is None:
        st.warning("Model champion belum tersedia.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_skus = st.slider("Jumlah SKU Diproses", min_value=5, max_value=100, value=25, step=5)
    with c2:
        risk_mode = st.selectbox("Basis Kuantil Risiko", ["P85 (Proteksi Stok)", "P50 (Median)", "Newsvendor Kritis"])
    with c3:
        moq_default = st.number_input("MOQ / Pack-Size Default", min_value=1, value=6, step=1, key="po_moq")
    with c4:
        on_hand_default = st.number_input("Asumsi On-Hand Awal", min_value=0.0, value=0.0, step=1.0, key="po_oh")

    model: Stage2Model = champ_bundle["model"]
    hist_col = str(champ_bundle["history_col"])
    if hist_col not in df.columns:
        hist_col = "sale_amount"

    origin = int(min(90, df["day"].max()))
    top_sids = sorted(df["series_id"].unique().tolist())[:max_skus]
    sub = df.loc[df["series_id"].isin(top_sids) & (df["day"] <= origin)].copy()
    feats = build_features(sub, cutoff=origin, history_col=hist_col, include_substitution=bool(champ_bundle["include_substitution"]))
    feats["point_pred"] = model.predict(feats)

    q_map = (conformal_map or {}).get("__global__", {0.15: -0.5, 0.50: 0.0, 0.85: 0.8})
    iv = apply_conformal_intervals(feats["point_pred"].to_numpy(), q_map, c=CONFORMAL_SCALE_EPS)
    feats["p15"] = iv[0.15]
    feats["p50"] = iv[0.50]
    feats["p85"] = iv[0.85]
    feats["risk_qty"] = _compute_risk_curve(iv, risk_mode, critical_ratio=0.75)

    po_df = (
        feats.groupby("series_id", as_index=False)
        .agg(
            pred_p50_7d=("p50", "sum"),
            pred_p85_7d=("p85", "sum"),
            target_risk_7d=("risk_qty", "sum"),
        )
    )
    meta = df.loc[df["series_id"].isin(top_sids), ["series_id", "store_id", "first_category_id"]].drop_duplicates("series_id")
    po_df = po_df.merge(meta, on="series_id", how="left")
    po_df["on_hand"] = float(on_hand_default)
    po_df["in_transit"] = 0.0
    po_df["moq_pack_size"] = int(moq_default)
    po_df["recommended_order_units"] = [
        compute_order_quantity(q, oh, it, int(moq_default))
        for q, oh, it in zip(po_df["target_risk_7d"], po_df["on_hand"], po_df["in_transit"])
    ]

    total_units = int(po_df["recommended_order_units"].sum())
    cards = [
        kpi_card("Total SKU dalam PO", f"{len(po_df)}", f"Origin hari ke-{origin}", badge="Batch", tone="slate"),
        kpi_card("Total Unit Order", f"{total_units:,}", f"Basis: {risk_mode}", badge="PO Siap", tone="forest"),
        kpi_card("Rata-rata Order / SKU", f"{total_units / max(1, len(po_df)):.1f}", f"Kelipatan pack-size: {int(moq_default)}", badge="MOQ", tone="slate"),
    ]
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    st.dataframe(po_df, use_container_width=True, hide_index=True)

    csv_bytes = po_df.to_csv(index=False).encode("utf-8")
    st.download_button("Ekspor Purchase Order (CSV)", data=csv_bytes, file_name=f"purchase_order_origin_{origin}.csv", mime="text/csv")


def render_upload_tab(bundle: Dict[str, Any]) -> None:
    section_header("Unggahan Data (Per Jam vs Harian) & Fine-Tuning Toko", "upload")
    mode_tab1, mode_tab2, mode_tab3 = st.tabs(["Unggahan Per Jam (2-Stage)", "Unggahan Harian (Model Tersendiri)", "Fine-Tuning Toko (Holdout Waktu)"])

    with mode_tab1:
        st.caption("Format wajib: `series_id`, `day`, `hours_sale`, `hours_stock_status`, `sale_amount`. Menjalankan pemulihan Tahap 1 + forecast Tahap 2.")
        c_up, c_demo = st.columns([3, 1])
        with c_up:
            up_h = st.file_uploader("Unggah file Per Jam (.parquet / .csv)", type=["parquet", "csv"], key="up_hourly")
        with c_demo:
            use_demo_h = st.button("Muat Contoh Per Jam", key="btn_demo_h")

        raw_h = None
        if up_h is not None:
            raw_h = pd.read_parquet(up_h) if up_h.name.endswith(".parquet") else pd.read_csv(up_h)
        elif use_demo_h and (EXAMPLES_DIR / "demo_hourly_2stage.parquet").exists():
            raw_h = pd.read_parquet(EXAMPLES_DIR / "demo_hourly_2stage.parquet")

        if raw_h is not None and bundle["champion"] is not None:
            cutoff = int(min(90, raw_h["day"].max()))
            if bundle["stage1_imputer"] is not None:
                rec_df, _ = predict_and_reconstruct_dataset(bundle["stage1_imputer"], raw_h, cutoff_day=cutoff)
                rec_col = "recovered_sales" if "recovered_sales" in rec_df.columns else "sale_amount_recovered"
                rec_sub = rec_df[["series_id", "day", rec_col]].rename(columns={rec_col: "recovered_sales"})
                raw_h = raw_h.merge(rec_sub, on=["series_id", "day"], how="left")
                raw_h["recovered_sales"] = raw_h["recovered_sales"].fillna(raw_h["sale_amount"])
                hist_col = "recovered_sales"
            else:
                raw_h["recovered_sales"] = raw_h["sale_amount"]
                hist_col = "sale_amount"
            feats = build_features(raw_h.loc[raw_h["day"] <= cutoff], cutoff=cutoff, history_col=hist_col, include_substitution=bool(bundle["champion"]["include_substitution"]))
            feats["prediction"] = bundle["champion"]["model"].predict(feats)
            est_lost = float(np.maximum(0.0, raw_h["recovered_sales"] - raw_h["sale_amount"]).sum())
            st.success(f"Selesai memproses {raw_h['series_id'].nunique()} seri. Estimasi permintaan hilang historis: {est_lost:.2f} unit (label estimasi).")
            st.dataframe(feats[["series_id", "origin_day", "horizon_day", "target_day", "prediction"]].head(50), use_container_width=True, hide_index=True)

    with mode_tab2:
        st.markdown(
            '<div class="callout-warn"><strong>Model Tersensor Harian Tersendiri:</strong> Kolom <code>stok_akhir == 0</code> hanya menjadi indikasi sensor harian karena jam habisnya tidak diketahui.</div>',
            unsafe_allow_html=True,
        )
        c_up, c_demo = st.columns([3, 1])
        with c_up:
            up_d = st.file_uploader("Unggah file Harian (.csv / .parquet)", type=["csv", "parquet"], key="up_daily")
        with c_demo:
            use_demo_d = st.button("Muat Contoh Harian", key="btn_demo_d")

        raw_d = None
        if up_d is not None:
            raw_d = pd.read_parquet(up_d) if up_d.name.endswith(".parquet") else pd.read_csv(up_d)
        elif use_demo_d and (EXAMPLES_DIR / "demo_daily_censored.csv").exists():
            raw_d = pd.read_csv(EXAMPLES_DIR / "demo_daily_censored.csv")

        if raw_d is not None and bundle["daily_model"] is not None:
            cutoff = int(min(90, raw_d["day"].max()))
            feats = build_features(raw_d.loc[raw_d["day"] <= cutoff], cutoff=cutoff, history_col="sale_amount", include_substitution=False)
            feats["prediction"] = bundle["daily_model"]["model"].predict(feats)
            st.dataframe(feats[["series_id", "origin_day", "horizon_day", "target_day", "prediction"]].head(50), use_container_width=True, hide_index=True)

    with mode_tab3:
        st.caption("Unggah data toko minimal > 21 hari (`series_id`, `day`, `sale_amount`). Model lokal hanya diaktifkan jika mengalahkan model global pada holdout waktu.")
        holdout_days = st.slider("Panjang Holdout Waktu (hari terakhir)", min_value=3, max_value=14, value=7)
        c_up, c_demo = st.columns([3, 1])
        with c_up:
            up_ft = st.file_uploader("Unggah data toko (.csv / .parquet)", type=["csv", "parquet"], key="up_finetune")
        with c_demo:
            use_demo_ft = st.button("Muat Contoh Fine-Tune", key="btn_demo_ft")

        raw_ft = None
        if up_ft is not None:
            raw_ft = pd.read_parquet(up_ft) if up_ft.name.endswith(".parquet") else pd.read_csv(up_ft)
        elif use_demo_ft and (EXAMPLES_DIR / "demo_store_finetune.csv").exists():
            raw_ft = pd.read_csv(EXAMPLES_DIR / "demo_store_finetune.csv")

        if raw_ft is not None and bundle["champion"] is not None:
            try:
                res = fine_tune_store_with_holdout(
                    raw_ft,
                    global_model=bundle["champion"]["model"],
                    holdout_days=holdout_days,
                    history_col="sale_amount",
                    include_substitution=bool(bundle["champion"]["include_substitution"]),
                )
                c1, c2, c3 = st.columns(3)
                c1.metric("RMSE Global (Holdout)", f"{res['rmse_global']:.4f}")
                c2.metric("RMSE Lokal (Holdout)", f"{res['rmse_local']:.4f}")
                c3.metric("Keputusan Model", "Pakai Lokal" if res["use_local"] else "Tetap Global")
            except ValueError as exc:
                st.error(str(exc))


def main() -> None:
    inject_theme()
    bundle = load_runtime_bundle()
    champ = bundle["champion"]
    status_cls = "dot-live" if champ else "dot-warn"
    status_txt = f"Champion aktif: {champ['champion_name']} ({champ['algorithm']})" if champ else "Artefak model belum siap"

    st.markdown(
        f"""
        <div class="masthead">
            <div>
                <div class="masthead-kicker">FreshRetailNet-50K &middot; Blueprint v4.3</div>
                <h1 class="masthead-title">Censoring-Aware Inventory &amp; Demand Planner</h1>
                <div class="masthead-sub">Pemulihan permintaan stockout per jam, forecasting 7 hari, interval conformal, dan rekomendasi Purchase Order.</div>
                <div class="meta-strip">
                    <span class="meta-chip">Sampel: 2.000 Seri / 292 Toko</span>
                    <span class="meta-chip">Split: Fold 39/49/59 &rarr; Sel 70-79 &rarr; Cal 80-90 &rarr; Test 91-97</span>
                    <span class="meta-chip">Cakupan Target: P15-P85 (70%)</span>
                </div>
            </div>
            <div class="status-pill"><span class="{status_cls}"></span><span>{status_txt}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["Ringkasan Riset", "Audit Permintaan", "Planner & What-If", "Purchase Order", "Upload & Fine-Tuning"])

    with tabs[0]:
        render_research_tab(bundle)

    if bundle["data_path"] is None:
        for idx in range(1, 5):
            with tabs[idx]:
                st.info("Dataset sampel belum ditemukan di `artifacts/`. Jalankan `python scripts/run_stage1.py --prepare` terlebih dahulu.")
        return

    df = load_sample_df(str(bundle["data_path"]), str(bundle["rec_path"]) if bundle["rec_path"] else None)
    with tabs[1]:
        render_audit_tab(df)
    with tabs[2]:
        render_planner_tab(bundle, df)
    with tabs[3]:
        render_po_tab(bundle, df)
    with tabs[4]:
        render_upload_tab(bundle)


if __name__ == "__main__":
    main()
