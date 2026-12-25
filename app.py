"""Zippto Night Owl — Responsive Executive Dashboard.

Balanced, fluid layout that adapts to laptop, desktop, and fullscreen widths
with guaranteed non-collapsing spacing, aligned 50/50 Economics columns,
matched Data Quality M1 height, chronological W40–W51 Forecast visuals,
and live-streaming 'Ask the Data' AI chat.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from chat_engine import (
    DEFAULT_GROQ_MODEL,
    build_verified_context,
    local_query_engine,
    stream_groq,
)
from data_pipeline import (
    DEFAULT_DATASET_URL,
    HOUR_BAND_ORDER,
    compute_bonus_halo,
    compute_experiment_analysis,
    economics_table, policy_contribution,
    compute_kpis,
    compute_night_forecast,
    compute_q1_to_q12,
    filter_delivered,
    load_and_prepare,
)

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Zippto Night Owl",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Ethereal Bento Palette ───────────────────────────────────────────────────
BG = "#090C15"
CARD = "#141926"
CARD_2 = "#192032"
BORDER = "rgba(255, 255, 255, 0.075)"
TEXT = "#F4F6FA"
MUTED = "#8B95AB"

MINT = "#9BF6C6"
VIOLET = "#B8A1F8"
CORAL = "#FF8A7A"
SKY = "#7DD3FC"
INK = "#090C15"

CITY_PALETTE = {
    "Bengaluru": MINT,
    "Mumbai": SKY,
    "Gurugram": VIOLET,
    "Hyderabad": CORAL,
}

CHART_CFG = {"displayModeBar": False, "responsive": True}

# Measure the actual browser viewport, including changes to fullscreen and zoom.
viewport = st.components.v2.component("zippto_viewport", js="""
export default function({setStateValue}) {
  let timer;
  const measure = () => {
    clearTimeout(timer);
    timer = setTimeout(() => setStateValue("size", [window.innerWidth, window.innerHeight]), 160);
  };
  measure();
  window.addEventListener("resize", measure);
  return () => { clearTimeout(timer); window.removeEventListener("resize", measure); };
}
""")
width_px, height_px = viewport(key="screen", on_size_change=lambda: None, default={"size":[1366, 700]}).size
desktop = width_px >= 1160
canvas = max(540, height_px - 86)
ECON_H = max(138, (canvas - 130) // 3) if desktop else 245
forecast_h = max(235, canvas - 265) if desktop else 310
audit_h = max(400, canvas - 146) if desktop else 445

# Calibrated chart presets (heights + margins) for clean row/column alignment.
CHART_PRESETS: dict[str, dict[str, Any]] = {
    "overview_pair": {"height": canvas - 214 if desktop else 315, "margin": dict(l=20, r=14, t=44, b=28)},
    "overview_donut": {"height": canvas - 214 if desktop else 315, "margin": dict(l=14, r=14, t=44, b=42)},
    "econ_bridge": {"height": ECON_H, "margin": dict(l=34, r=16, t=44, b=28)},
    "econ_row2": {"height": ECON_H, "margin": dict(l=34, r=18, t=44, b=28)},
    "exp_pair": {"height": max(204, canvas - 350) if desktop else 270, "margin": dict(l=36, r=16, t=44, b=30)},
    "dq_side": {"height": audit_h, "margin": dict(l=14, r=46, t=46, b=26)},
    "forecast_main": {"height": forecast_h, "margin": dict(l=54, r=24, t=50, b=54)},
    "halo_side": {"height": forecast_h, "margin": dict(l=48, r=18, t=48, b=34)},
}

# ── Fluid Responsive Layout CSS ──────────────────────────────────────────────
st.markdown(
    f"""
    <style>
      :root {{
        --bg: {BG};
        --card: {CARD};
        --card-2: {CARD_2};
        --border: {BORDER};
        --text: {TEXT};
        --muted: {MUTED};
        --page-pad-y: clamp(0.25rem, 0.35vw, 0.4rem);
        --page-pad-x: clamp(0.75rem, 1.5vw, 1.85rem);
        --gap: 10px;
        --gap-sm: 8px;
        --card-pad-y: clamp(0.5rem, 0.72vw, 0.72rem);
        --card-pad-x: clamp(0.82rem, 1.15vw, 1.15rem);
        --radius-lg: 20px;
        --radius-md: 18px;
        --radius-sm: 12px;
      }}

      #MainMenu {{ visibility: hidden; }}
      footer {{ visibility: hidden; }}
      header[data-testid="stHeader"] {{ display: none; }}

      .stApp {{
        background: radial-gradient(circle at 12% 0%, #161D33 0%, {BG} 46%, #070A12 100%);
        overflow-x: hidden;
      }}
      .block-container {{
        padding: var(--page-pad-y) var(--page-pad-x) var(--page-pad-y) var(--page-pad-x) !important;
        max-width: 100% !important;
        margin: 0 auto;
        width: 100%;
        box-sizing: border-box;
        container-type: inline-size;
        container-name: dashboard;
      }}

      /* Deterministic vertical spacing via explicit .zn-vgap blocks */
      div[data-testid="stVerticalBlock"] {{
        gap: 0px !important;
        row-gap: 0px !important;
        min-width: 0;
      }}
      div[data-testid="stElementContainer"],
      div[data-testid="stMarkdown"],
      div[data-testid="stMarkdownContainer"],
      div.stMarkdown,
      div[data-testid="stMarkdownContainer"] > p:last-child {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        min-width: 0;
      }}
      .zn-vgap {{
        display: block;
        width: 100%;
        height: var(--gap);
        min-height: var(--gap);
        flex-shrink: 0;
        line-height: 0;
        font-size: 0;
      }}
      .zn-vgap-sm {{
        display: block;
        width: 100%;
        height: var(--gap-sm);
        min-height: var(--gap-sm);
        flex-shrink: 0;
        line-height: 0;
        font-size: 0;
      }}

      /* Restore spacing inside interactive popovers & chat list */
      div[data-testid="stPopoverBody"] div[data-testid="stVerticalBlock"] {{
        gap: 0.72rem !important;
        row-gap: 0.72rem !important;
      }}
      .st-key-chat-box div[data-testid="stVerticalBlock"] {{
        gap: 0.5rem !important;
        row-gap: 0.5rem !important;
      }}

      /* Uniform horizontal spacing across columns */
      div[data-testid="stHorizontalBlock"] {{
        display: flex;
        flex-wrap: nowrap;
        gap: var(--gap) !important;
        column-gap: var(--gap) !important;
        align-items: stretch;
        min-width: 0;
        width: 100%;
      }}
      div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
        min-width: 0 !important;
        max-width: 100%;
        align-self: stretch;
      }}

      /* Top pill navigation bar */
      div[data-testid="stRadio"] {{
        display: flex;
        justify-content: center;
        width: 100%;
      }}
      div[data-testid="stRadio"] > div[role="radiogroup"] {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: 999px;
        padding: 4px;
        display: inline-flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 3px;
        max-width: 100%;
      }}
      div[data-testid="stRadio"] > div[role="radiogroup"] label {{
        margin: 0 !important;
        padding: 0.34rem clamp(0.6rem, 1.05vw, 1.15rem) !important;
        border-radius: 999px !important;
        background: transparent !important;
        color: {MUTED} !important;
        font-size: clamp(0.74rem, 0.85vw, 0.88rem) !important;
        font-weight: 600 !important;
        border: none !important;
        white-space: nowrap;
        cursor: pointer;
      }}
      div[data-testid="stRadio"] > div[role="radiogroup"] label[data-checked="true"],
      div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {{
        background: #FFFFFF !important;
        color: {INK} !important;
        box-shadow: 0 3px 12px rgba(255, 255, 255, 0.16);
      }}
      div[data-testid="stRadio"] input[type="radio"] {{
        display: none !important;
      }}

      .brand-bar {{
        display: flex;
        align-items: center;
        gap: 0.45rem;
        flex-wrap: nowrap;
        white-space: nowrap;
      }}

      /* Overview Top Grid */
      .ov-top-grid {{
        display: grid;
        grid-template-columns: minmax(0, 1.28fr) minmax(0, 1fr);
        gap: var(--gap);
        align-items: stretch;
        width: 100%;
        min-height: 204px;
        box-sizing: border-box;
      }}
      .ov-stack-col {{
        display: flex;
        flex-direction: column;
        gap: var(--gap);
        min-width: 0;
      }}

      /* Mint->Lime Hero Card */
      .hero-mint {{
        background: linear-gradient(125deg, #8FF2C8 0%, #B8FA9E 55%, #DCFE7E 100%);
        border-radius: var(--radius-lg);
        padding: clamp(0.95rem, 1.4vw, 1.35rem) clamp(1.05rem, 1.6vw, 1.5rem);
        color: {INK};
        height: 100%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 0.75rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 12px 28px rgba(155, 246, 198, 0.14);
      }}
      .hero-mint::after {{
        content: "";
        position: absolute;
        right: -40px;
        bottom: -52px;
        width: 210px;
        height: 210px;
        border-radius: 50%;
        background: rgba(255, 255, 255, 0.25);
        pointer-events: none;
      }}
      .hero-mint-label {{ font-size: clamp(0.75rem, 0.88vw, 0.9rem); font-weight: 700; opacity: 0.72; }}
      .hero-mint-num {{
        font-size: clamp(2rem, 3.2vw, 3.1rem);
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.05;
        color: {INK};
        margin: 0.18rem 0;
        word-break: break-word;
      }}
      .hero-mint-sub {{ font-size: clamp(0.75rem, 0.88vw, 0.9rem); font-weight: 600; opacity: 0.78; line-height: 1.35; }}
      .hero-chips {{ display: flex; flex-wrap: wrap; gap: 0.5rem; position: relative; z-index: 2; }}
      .chip-dark {{
        background: {INK}; color: #FFFFFF;
        padding: 0.36rem 0.88rem; border-radius: 999px; font-size: clamp(0.69rem, 0.76vw, 0.76rem); font-weight: 700;
      }}
      .chip-light {{
        background: rgba(255,255,255,0.88); color: {INK};
        padding: 0.36rem 0.88rem; border-radius: 999px; font-size: clamp(0.69rem, 0.76vw, 0.76rem); font-weight: 700;
      }}

      /* Dark Bento Metric Cards */
      .bento-card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: var(--radius-md);
        padding: var(--card-pad-y) var(--card-pad-x);
        height: 100%;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-width: 0;
      }}
      .bento-stack-card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: var(--radius-md);
        padding: var(--card-pad-y) var(--card-pad-x);
        flex: 1 1 0;
        box-sizing: border-box;
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-width: 0;
      }}
      .bento-label {{ font-size: clamp(0.71rem, 0.82vw, 0.84rem); color: {MUTED}; font-weight: 600; line-height: 1.25; }}
      .bento-row {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.14rem;
      }}
      .bento-val {{ font-size: clamp(1.18rem, 1.65vw, 1.65rem); font-weight: 800; color: {TEXT}; line-height: 1.12; }}
      .bento-sub {{ font-size: clamp(0.66rem, 0.74vw, 0.75rem); color: {MUTED}; margin-top: 0.18rem; line-height: 1.25; }}

      .pill {{ padding: 0.16rem 0.56rem; border-radius: 999px; font-size: 0.67rem; font-weight: 700; white-space: nowrap; }}
      .p-mint {{ background: rgba(155,246,198,0.2); color: {MINT}; }}
      .p-coral {{ background: rgba(255,138,122,0.2); color: {CORAL}; }}
      .p-violet {{ background: rgba(184,161,248,0.2); color: {VIOLET}; }}
      .p-sky {{ background: rgba(125,211,252,0.2); color: {SKY}; }}

      /* Auto-fitting KPI Strip */
      .kpi-strip {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(100%, 215px), 1fr));
        gap: var(--gap);
        align-items: stretch;
        width: 100%;
      }}

      /* Right-Rail City Deck & Key Signals */
      .ov-rail-stack {{
        display: flex;
        flex-direction: column;
        gap: var(--gap);
        height: 100%;
        min-width: 0;
      }}
      .deck-wrap {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: var(--radius-lg);
        padding: var(--card-pad-y) var(--card-pad-x);
        box-sizing: border-box;
        min-width: 0;
      }}
      .deck-title {{
        display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
        font-size: 0.88rem; font-weight: 700; color: {TEXT}; margin-bottom: 0.4rem;
      }}
      .stack-card {{
        border-radius: 13px; padding: 0.42rem 0.9rem; margin-bottom: 0.25rem;
        display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
        color: {INK}; flex-wrap: nowrap;
      }}
      .stack-card:last-child {{ margin-bottom: 0; }}
      .sc-ben {{ background: linear-gradient(120deg, #9BF6C6 0%, #CFFCA6 100%); }}
      .sc-mum {{ background: linear-gradient(120deg, #7DD3FC 0%, #BAE6FD 100%); }}
      .sc-gur {{ background: linear-gradient(120deg, #B8A1F8 0%, #DDD6FE 100%); }}
      .sc-hyd {{ background: linear-gradient(120deg, #FF9D8A 0%, #FECACA 100%); }}
      .sc-city {{ font-size: 0.84rem; font-weight: 800; line-height: 1.18; }}
      .sc-meta {{ font-size: 0.66rem; opacity: 0.78; font-weight: 600; line-height: 1.25; }}
      .sc-cm {{ font-size: 0.94rem; font-weight: 800; text-align: right; white-space: nowrap; }}

      .sig-row {{
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: var(--radius-sm);
        padding: 0.4rem 0.85rem;
        margin-bottom: 0.25rem;
        display: flex; justify-content: space-between; align-items: center; gap: 0.5rem;
      }}
      .sig-row:last-child {{ margin-bottom: 0; }}
      .sig-name {{ font-size: 0.8rem; font-weight: 700; color: {TEXT}; }}
      .sig-sub {{ font-size: 0.67rem; color: {MUTED}; }}
      .sig-val {{ font-size: 0.88rem; font-weight: 800; white-space: nowrap; }}

      /* 2x6 Equal-Height Responsive Q1-Q12 Grid */
      .q-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(100%, 390px), 1fr));
        gap: var(--gap);
        align-items: stretch;
        width: 100%;
      }}
      .q-card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: var(--radius-md);
        padding: clamp(1rem, 1.8vh, 1.4rem) clamp(1rem, 1.4vw, 1.35rem);
        min-height: clamp(108px, 15.8vh, 134px);
        display: flex;
        align-items: center;
        gap: 0.9rem;
        box-sizing: border-box;
        min-width: 0;
        transition: border-color 0.2s ease;
      }}
      .q-card:hover {{ border-color: rgba(184,161,248,0.4); }}
      .q-id {{
        background: rgba(184, 161, 248, 0.2);
        color: {VIOLET};
        font-size: 0.82rem;
        font-weight: 800;
        padding: 0.36rem 0.66rem;
        border-radius: 10px;
        flex-shrink: 0;
      }}
      .q-body {{ min-width: 0; }}
      .q-text {{ font-size: clamp(0.78rem, 0.88vw, 0.88rem); color: {MUTED}; line-height: 1.34; overflow-wrap: anywhere; }}
      .q-ans {{
        font-size: clamp(0.94rem, 1.08vw, 1.08rem); font-weight: 800; color: {TEXT};
        line-height: 1.38; margin-top: 0.28rem; overflow-wrap: anywhere;
      }}

      /* Responsive Table Wrapper */
      .tbl-wrap {{
        width: 100%;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: var(--radius-md);
        box-sizing: border-box;
      }}
      .dq-tbl-wrap {{
        height: 410px;
        overflow-y: auto;
        display: flex;
        flex-direction: column;
      }}
      .dq-tbl-wrap .clean-tbl {{
        height: 100%;
      }}
      .fc-tbl-wrap {{
        min-height: 178px;
      }}
      .fc-tbl-wrap .clean-tbl th {{ padding: 0.5rem 0.65rem; }}
      .fc-tbl-wrap .clean-tbl td {{ padding: 0.46rem 0.65rem; }}
      .clean-tbl {{
        width: 100%;
        min-width: 500px;
        border-collapse: collapse;
        font-size: clamp(0.75rem, 0.84vw, 0.85rem);
      }}
      .clean-tbl.compact-tbl {{
        min-width: 0;
      }}
      .clean-tbl th {{
        text-align: left; color: {MUTED}; font-weight: 700; font-size: 0.69rem;
        text-transform: uppercase; letter-spacing: 0.05em;
        padding: 0.62rem 0.85rem; border-bottom: 1px solid {BORDER};
        background: rgba(255,255,255,0.025);
        white-space: nowrap;
      }}
      .clean-tbl td {{
        padding: 0.54rem 0.85rem; color: {TEXT}; border-bottom: 1px solid rgba(255,255,255,0.045);
        line-height: 1.32;
      }}
      .clean-tbl tr:last-child td {{ border-bottom: none; }}

      /* Chat window chrome + circular thinking spinner */
      .chat-header {{
        background: linear-gradient(90deg, #171E31 0%, #202744 100%);
        border: 1px solid {BORDER};
        border-radius: var(--radius-lg) var(--radius-lg) 0 0;
        padding: 0.82rem 1.2rem;
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 0.5rem;
      }}
      .dot-live {{
        display: inline-block; width: 9px; height: 9px; border-radius: 50%;
        background: {MINT}; box-shadow: 0 0 10px {MINT}; margin-right: 0.45rem;
      }}
      .think-wrap {{
        display: inline-flex; align-items: center; gap: 0.6rem;
        color: {MUTED}; font-size: 0.86rem; font-weight: 600; padding: 0.15rem 0;
      }}
      .think-ring {{
        width: 17px; height: 17px;
        border: 2.5px solid rgba(155, 246, 198, 0.22);
        border-top-color: {MINT};
        border-radius: 50%;
        animation: zippto-spin 0.75s linear infinite;
      }}
      @keyframes zippto-spin {{
        to {{ transform: rotate(360deg); }}
      }}
      div[data-testid="stChatMessage"] {{
        background: {CARD_2};
        border: 1px solid {BORDER};
        border-radius: 16px;
        padding: 0.72rem 0.95rem;
        margin-bottom: 0.45rem;
        font-size: clamp(0.84rem, 0.92vw, 0.92rem);
        line-height: 1.5;
        overflow-wrap: anywhere;
      }}

      /* Equal-height Responsive Memo Grid */
      .memo-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(100%, 430px), 1fr));
        gap: var(--gap);
        align-items: stretch;
        width: 100%;
      }}
      .memo-card {{
        background: {CARD};
        border: 1px solid {BORDER};
        border-radius: var(--radius-lg);
        padding: clamp(0.75rem, 1.25vw, 1.2rem);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 1rem;
        box-sizing: border-box;
        min-width: 0;
        overflow-wrap: break-word;
      }}
      .memo-decision {{
        background: linear-gradient(125deg, rgba(155,246,198,0.13), rgba(212,252,121,0.08));
        border: 1px solid rgba(155,246,198,0.38);
        border-radius: 16px;
        padding: 0.7rem 0.9rem;
        margin: 0.6rem 0;
      }}

      div[data-testid="stPlotlyChart"] {{
        width: 100% !important;
        border-radius: var(--radius-lg);
        overflow: hidden;
        border: 1px solid {BORDER};
        background: {CARD};
        box-sizing: border-box;
      }}
      div[data-testid="stPlotlyChart"] > div {{
        width: 100% !important;
      }}

      .stButton > button {{
        border-radius: 999px !important;
        border: 1px solid {BORDER} !important;
        background: {CARD_2} !important;
        color: {TEXT} !important;
        font-weight: 600 !important;
        font-size: clamp(0.73rem, 0.8vw, 0.78rem) !important;
        padding: 0.42rem 0.9rem !important;
        white-space: normal;
        line-height: 1.25;
      }}
      .stButton > button:hover {{ border-color: {MINT} !important; color: {MINT} !important; }}

      @container dashboard (max-width: 1120px) {{
        .memo-grid {{ grid-template-columns: 1fr; }}
        .ov-top-grid {{ grid-template-columns: 1fr; }}
        .dq-tbl-wrap {{ height: auto; max-height: 470px; }}
        .st-key-overview-layout [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]:first-child {{
          flex-wrap: wrap !important;
        }}
        .st-key-overview-layout [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]:first-child > div[data-testid="stColumn"] {{
          flex: 1 1 100% !important;
          width: 100% !important;
        }}
        .st-key-topbar [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]:first-child {{
          flex-wrap: wrap !important;
        }}
        .st-key-topbar [data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"]:first-child > div[data-testid="stColumn"] {{
          flex: 1 1 100% !important;
          width: 100% !important;
        }}
      }}

      @container dashboard (max-width: 900px) {{
        .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        .q-grid {{ grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); }}
        div[data-testid="stHorizontalBlock"] {{
          flex-wrap: wrap !important;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
          flex: 1 1 calc(50% - var(--gap) / 2) !important;
          width: calc(50% - var(--gap) / 2) !important;
          max-width: calc(50% - var(--gap) / 2) !important;
        }}
        .st-key-chat-starters [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
          flex: 1 1 calc(33.333% - var(--gap) * 2 / 3) !important;
          width: calc(33.333% - var(--gap) * 2 / 3) !important;
          max-width: calc(33.333% - var(--gap) * 2 / 3) !important;
        }}
        div[data-testid="stRadio"] > div[role="radiogroup"] {{
          border-radius: 18px;
          width: 100%;
        }}
      }}

      @container dashboard (max-width: 620px) {{
        .kpi-strip {{ grid-template-columns: 1fr; }}
        .q-grid {{ grid-template-columns: 1fr; }}
        .hero-mint-num {{ font-size: 2rem; }}
        .stack-card {{ flex-wrap: wrap; }}
        .memo-card {{ padding: 1rem; }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
          flex: 1 1 100% !important;
          width: 100% !important;
          max-width: 100% !important;
        }}
        div[data-testid="stRadio"] > div[role="radiogroup"] label {{
          padding: 0.34rem 0.6rem !important;
          font-size: 0.74rem !important;
        }}
        .chat-header {{ align-items: flex-start; }}
      }}

      @media (max-width: 620px) {{
        .kpi-strip {{ grid-template-columns: 1fr; }}
        .q-grid {{ grid-template-columns: 1fr; }}
        .memo-grid {{ grid-template-columns: 1fr; }}
        div[data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{
          flex: 1 1 100% !important;
          width: 100% !important;
          max-width: 100% !important;
        }}
      }}

      .ov-rail-stack,.tbl-wrap,.memo-grid {{color:var(--text)}}
      .st-key-topbar [data-testid="stRadio"] label:not(:has(input:checked)) p {{color:var(--muted)!important}}
      .st-key-screen {{display:none}}
      .audit table {{table-layout:fixed}}
      .audit th:nth-child(1) {{width:21%}}
      .audit th:nth-child(3) {{width:44%}}
      .audit .clean-tbl :is(td,th) {{white-space:normal;overflow-wrap:anywhere;padding:4px 6px;text-align:left;font-size:12px}}
      .segment-note {{font-size:12px;padding:9px;color:var(--muted)}}
      .fc-tbl-wrap table {{text-align:left}}
      @media(min-width:1160px){{
        .ov-rail-stack,.memo-grid {{min-height:{canvas}px}}
        .ov-rail-stack .deck-wrap {{display:flex;flex-direction:column;flex:1 0 auto}}
        .deck-wrap :is(.stack-card,.sig-row) {{flex:1}}
        .ov-top-grid {{height:204px}}
        .audit {{height:{audit_h}px}}
        .audit table,.fc-tbl-wrap table {{height:100%}}
        .fc-tbl-wrap {{height:clamp(170px,calc(100dvh - 475px),193px);display:flex;flex-direction:column}}
        .fc-tbl-wrap table {{flex:1}}
        .q-grid {{grid-template-columns:repeat(3,minmax(0,1fr));grid-auto-rows:1fr;min-height:calc(100dvh - 146px)}}
        .q-card {{min-height:0;padding:10px}}
        .clean-tbl td,.clean-tbl th {{padding:6px 10px}}
        .memo-card h2 {{padding:4px 0}}
        .memo-card {{gap:6px}}
        .memo-card p {{margin:6px 0!important}}
        .memo-decision {{margin:8px 0;padding:10px}}
      }}
      @media(max-height:720px) and (min-width:1160px){{
        :root {{--card-pad-y:8px}}
        .memo-card {{padding:12px}}
        .memo-card p,.memo-card span,.memo-card .sig-sub {{line-height:1.35!important}}
        .clean-tbl td,.clean-tbl th {{padding:5px 8px}}
        .q-ans,.q-text {{font-size:12px;line-height:1.25}}
      }}
      @media(max-width:1159px){{
        .st-key-topbar [data-testid="stHorizontalBlock"] {{flex-wrap:wrap!important}}
        .st-key-topbar [data-testid="stColumn"] {{flex:1 0 100%!important;max-width:100%!important}}
        .st-key-topbar [role="radiogroup"] {{flex-wrap:wrap!important}}
        .st-key-overview-layout [data-testid="stHorizontalBlock"]:has(.ov-rail-stack) {{flex-wrap:wrap!important}}
        .st-key-overview-layout [data-testid="stHorizontalBlock"]:has(.ov-rail-stack) > [data-testid="stColumn"] {{flex:1 0 100%!important;max-width:100%!important}}
        .q-grid {{grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr))}}
        .audit table {{min-width:570px}}
        .q-card {{min-height:100px}}
        .ov-top-grid {{grid-template-columns:1fr}}
      }}
      @media(max-width:700px){{
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {{flex:1 0 100%!important;max-width:100%!important}}
        .st-key-chat-starters [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{min-width:100%!important}}
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def v_gap(small: bool = False) -> None:
    """Insert an explicit, non-collapsing vertical gap matching --gap (14px)."""
    cls = "zn-vgap-sm" if small else "zn-vgap"
    st.markdown(f'<div class="{cls}"></div>', unsafe_allow_html=True)


def style_fig(
    fig: go.Figure,
    preset: str = "econ_row2",
    title: str | None = None,
    height: int | None = None,
    legend_bottom: bool = False,
) -> go.Figure:
    cfg = CHART_PRESETS.get(preset, CHART_PRESETS["econ_row2"])
    legend_cfg = (
        dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=10.5, color=MUTED),
            orientation="h",
            yanchor="top",
            y=-0.13,
            xanchor="center",
            x=0.5,
        )
        if legend_bottom
        else dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=10.5, color=MUTED),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD,
        plot_bgcolor="rgba(0,0,0,0)",
        autosize=True,
        height=height if height is not None else cfg["height"],
        margin=dict(cfg["margin"]),
        font=dict(color=TEXT, size=11.5),
        title=dict(
            text=title,
            font=dict(size=13.5, color=TEXT),
            x=0.025,
            y=0.95,
            xanchor="left",
        )
        if title
        else None,
        legend=legend_cfg,
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            zerolinecolor="rgba(255,255,255,0.08)",
            automargin=True,
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.08)",
            automargin=True,
        ),
        hoverlabel=dict(bgcolor="#1C2338", bordercolor=MINT, font_color=TEXT),
        bargap=0.28,
    )
    return fig


def _sort_by_week(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    if "iso_week" in frame.columns:
        return frame.sort_values("iso_week").reset_index(drop=True)
    nums = frame["week_label"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    return frame.assign(_wk_ord=nums).sort_values("_wk_ord").drop(columns=["_wk_ord"]).reset_index(drop=True)


def fmt_inr(val: float, decimals: int = 2) -> str:
    sign = "−" if val < 0 else ""
    return f"{sign}₹{abs(val):,.{decimals}f}"


def fmt_compact(val: float) -> str:
    sign = "−" if val < 0 else ""
    av = abs(val)
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:.2f} Cr"
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:.1f} L"
    return f"{sign}₹{av:,.0f}"


def get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, default)).strip()
    except Exception:
        return default


def render_kpi_strip(items: list[dict[str, str]]) -> None:
    cards = []
    for it in items:
        pill = f'<span class="pill {it["pcls"]}">{it["pill"]}</span>' if it.get("pill") else ""
        cards.append(
            f'<div class="bento-card">'
            f'<div class="bento-label">{it["label"]}</div>'
            f'<div class="bento-row"><div class="bento-val">{it["value"]}</div>{pill}</div>'
            f'<div class="bento-sub">{it.get("sub", "")}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


# ── Cached Data Loading ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading Zippto Night Owl data...")
def get_all_data(dataset_url: str) -> dict[str, Any]:
    data = load_and_prepare(dataset_url)
    data["q_df"] = compute_q1_to_q12(data)
    data["exp_res"] = compute_experiment_analysis(data)
    data["halo_res"] = compute_bonus_halo(data)
    data["fc_res"] = compute_night_forecast(data, horizon_weeks=4)
    return data


DATA = get_all_data(get_secret("DATA_URL", DEFAULT_DATASET_URL))
delivered_all = DATA["delivered"]
meta = DATA["audit_meta"]
q_df = DATA["q_df"]
exp_res = DATA["exp_res"]
halo_res = DATA["halo_res"]
fc_res = DATA["fc_res"]
cost_cfg = DATA["cost_cfg"]

GROQ_API_KEY = get_secret("GROQ_API_KEY")
GROQ_MODEL = get_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)

# ── Single-Line Top Bar ──────────────────────────────────────────────────────
with st.container(key="topbar"):
    nav_l, nav_c, nav_r = st.columns([1.12, 4.4, 1.28], vertical_alignment="center")
    with nav_l:
        st.markdown(
            f'<div class="brand-bar">'
            f'<span style="font-size:1.4rem;">🦉</span>'
            f'<span style="font-size:1.18rem;font-weight:800;letter-spacing:-0.02em;color:{TEXT};">zippto</span>'
            f'<span style="font-size:0.65rem;font-weight:700;color:{MINT};background:rgba(155,246,198,0.12);padding:0.14rem 0.5rem;border-radius:999px;">Night Owl</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with nav_c:
        page = st.radio(
            "Nav",
            ["Overview", "Economics", "Experiment", "Data & Qs", "Ask the Data", "Memo"],
            horizontal=True,
            label_visibility="collapsed",
            key="main_nav",
        )

    all_cities = sorted(delivered_all["city_clean"].unique().tolist())
    present_bands = [b for b in HOUR_BAND_ORDER if b in delivered_all["hour_band"].unique()]
    all_groups = ["control", "free_delivery"]
    overview_default_weeks = sorted(
        delivered_all.loc[delivered_all["since_launch"], "week_label"].unique().tolist()
    )

    with nav_r:
        if page == "Overview":
            actions = st.container(horizontal=True, gap="small")
            with actions.popover("Filters"):
                period_choice = st.radio(
                    "Period",
                    ["Since Launch (W40–W47)", "All 16 Weeks (W32–W47)", "Pre-Launch (W32–W39)"],
                    index=0,
                )
                sel_cities = st.multiselect("City", all_cities, default=all_cities)
                sel_bands = st.multiselect("Hour Band", present_bands, default=present_bands)
                if period_choice == "Since Launch (W40–W47)":
                    avail_weeks = overview_default_weeks
                elif period_choice == "Pre-Launch (W32–W39)":
                    avail_weeks = sorted(
                        delivered_all.loc[~delivered_all["since_launch"], "week_label"].unique().tolist()
                    )
                else:
                    avail_weeks = sorted(delivered_all["week_label"].unique().tolist())
                sel_weeks = st.multiselect("Week", avail_weeks, default=avail_weeks)
                sel_groups = st.multiselect(
                    "Experiment Group",
                    all_groups,
                    default=all_groups,
                    format_func=lambda g: "Control (₹25)" if g == "control" else "Free Delivery (₹0)",
                )
        else:
            actions = st.empty()
            period_choice = "Since Launch (W40–W47)"
            sel_cities = all_cities
            sel_bands = present_bands
            sel_weeks = overview_default_weeks
            sel_groups = all_groups

v_gap()

# ── Apply Global Filters ─────────────────────────────────────────────────────
f_df = filter_delivered(
    delivered_all, period=period_choice, cities=sel_cities,
    hour_bands=sel_bands, weeks=sel_weeks, exp_groups=sel_groups,
)
kpis = compute_kpis(f_df, float(f_df.store_cost.sum()))
active_filters_desc = f"{period_choice.split(' (')[0]} · {len(sel_cities)} cities · {len(sel_weeks)} wks"

if len(f_df) == 0:
    st.warning("No orders match these filters. Open **⚙️ Filters** to widen selection.")
    st.stop()

post_all = delivered_all[delivered_all["since_launch"]]
night_all = post_all[post_all["is_night"]]
day_all = post_all[~post_all["is_night"]]
total_sc = meta["total_night_store_cost"]
night_cm_pre = float(night_all["cm_before_store"].mean())
night_sc_per_ord = total_sc / len(night_all)
night_cm_net = night_cm_pre - night_sc_per_ord
day_cm_net = float(day_all["cm_before_store"].mean())
if page == "Overview":
    nights = f_df.loc[f_df.is_night]
    days = f_df.loc[~f_df.is_night]

    def margin_label(frame):
        if frame.empty:
            return "—", "No orders", "p-violet", MUTED, "No matching orders"
        metrics = compute_kpis(frame, float(frame.store_cost.sum()))
        cm = metrics["cm_per_order"]
        status = "Profitable" if cm > 0 else "Break-even" if cm == 0 else "Loss-making"
        sub = f"AOV ₹{metrics['aov']:.0f} · Refund {metrics['refund_rate_pct']:.2f}%"
        return fmt_inr(cm), status, "p-mint" if cm >= 0 else "p-coral", MINT if cm >= 0 else CORAL, sub

    day_card, night_card = margin_label(days), margin_label(nights)
    with st.container(key="overview-layout"):
        main_col, rail_col = st.columns([2.28, 1], gap="medium")

        with main_col:
            st.markdown(
                f"""
                <div class="ov-top-grid">
                  <div class="hero-mint">
                    <div>
                      <div class="hero-mint-label">Net GMV · {active_filters_desc}</div>
                      <div class="hero-mint-num">{fmt_compact(kpis["net_gmv"])}</div>
                      <div class="hero-mint-sub">{kpis["orders"]:,} orders &nbsp;·&nbsp; AOV {fmt_inr(kpis["aov"], 0)} &nbsp;·&nbsp; {kpis["night_share_pct"]:.1f}% Night Share</div>
                    </div>
                    <div class="hero-chips">
                      <span class="chip-dark">Phase in ₹25 night delivery</span>
                      <span class="chip-light">Focus Bengaluru &amp; Mumbai</span>
                    </div>
                  </div>
                  <div class="ov-stack-col">
                    <div class="bento-stack-card">
                      <div class="bento-label">Day Margin / Order</div>
                      <div class="bento-row">
                        <div class="bento-val" style="color:{day_card[3]};">{day_card[0]}</div>
                        <span class="pill {day_card[2]}">{day_card[1]}</span>
                      </div>
                      <div class="bento-sub">{day_card[4]}</div>
                    </div>
                    <div class="bento-stack-card">
                      <div class="bento-label">Night Margin / Order</div>
                      <div class="bento-row">
                        <div class="bento-val" style="color:{night_card[3]};">{night_card[0]}</div>
                        <span class="pill {night_card[2]}">{night_card[1]}</span>
                      </div>
                      <div class="bento-sub">{night_card[4]}</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            v_gap()

            ch_l, ch_r = st.columns([1.28, 1], gap="medium")
            with ch_l:
                wk_src = f_df[f_df["is_night"]] if (f_df["is_night"]).any() else f_df
                wk_title = "Night Orders Flow (Weekly)" if (f_df["is_night"]).any() else "Weekly Orders Flow"
                wk_df = (
                    wk_src.groupby(["iso_week", "week_label"])["order_id"]
                    .count().reset_index(name="orders").sort_values("iso_week")
                )
                bar_colors = [VIOLET if i == len(wk_df) - 1 else "rgba(184,161,248,0.42)" for i in range(len(wk_df))]
                fig_bar = go.Figure(
                    go.Bar(
                        x=wk_df["week_label"], y=wk_df["orders"],
                        marker=dict(color=bar_colors, cornerradius=11),
                        text=[f"{v/1000:.1f}k" if v >= 1000 else str(v) for v in wk_df["orders"]],
                        textposition="inside", insidetextanchor="start",
                        textfont=dict(color=TEXT, size=11),
                        hovertemplate="%{x}: <b>%{y:,}</b> orders<extra></extra>",
                    )
                )
                fig_bar.update_yaxes(showticklabels=False, showgrid=False)
                fig_bar.update_xaxes(showgrid=False)
                st.plotly_chart(style_fig(fig_bar, preset="overview_pair", title=wk_title), width="stretch", config=CHART_CFG, key="ov_bar")

            with ch_r:
                c_split = f_df.groupby("city_clean")["net_gmv"].sum().sort_values(ascending=False).reset_index()
                fig_donut = go.Figure(
                    go.Pie(
                        labels=c_split["city_clean"], values=c_split["net_gmv"], hole=0.64,
                        marker=dict(colors=[CITY_PALETTE.get(c, VIOLET) for c in c_split["city_clean"]], line=dict(color=CARD, width=3)),
                        textinfo="percent", textfont=dict(size=11.5, color=INK),
                        hovertemplate="<b>%{label}</b><br>₹%{value:,.0f} (%{percent})<extra></extra>",
                    )
                )
                style_fig(fig_donut, preset="overview_donut", title="City Revenue Split")
                fig_donut.update_layout(
                    annotations=[dict(
                        text=f"<b>{fmt_compact(c_split['net_gmv'].sum())}</b><br><span style='font-size:10.5px;color:{MUTED}'>Net GMV</span>",
                        x=0.5, y=0.5, font=dict(size=14, color=TEXT), showarrow=False,
                    )],
                    legend=dict(orientation="h", yanchor="top", y=-0.03, xanchor="center", x=0.5, font=dict(size=10.5, color=MUTED)),
                )
                st.plotly_chart(fig_donut, width="stretch", config=CHART_CFG, key="ov_donut")

        with rail_col:
            deck_items = ""
            for city, cls in [("Bengaluru", "sc-ben"), ("Mumbai", "sc-mum"), ("Gurugram", "sc-gur"), ("Hyderabad", "sc-hyd")]:
                cn = nights[nights["city_clean"] == city]
                if cn.empty:
                    continue
                c_gmv = cn.net_gmv.sum()
                cm_val = (cn.cm_before_store - cn.store_cost).mean()
                deck_items += (
                    f'<div class="stack-card {cls}">'
                    f'<div><div class="sc-city">{city}</div><div class="sc-meta">{len(cn):,} night ord · {fmt_compact(c_gmv)}</div></div>'
                    f'<div><div class="sc-cm">{fmt_inr(cm_val)}</div><div class="sc-meta" style="text-align:right;">CM / ord</div></div>'
                    f"</div>"
                )
            st.markdown(
                f"""
                <div class="ov-rail-stack">
                  <div class="deck-wrap">
                    <div class="deck-title"><span>City Night Margin</span><span style="font-size:0.72rem;color:{MUTED};">Filtered</span></div>
                    {deck_items or "No night orders selected"}
                  </div>
                  <div class="deck-wrap">
                    <div class="deck-title"><span>Selected orders</span></div>
                    <div class="sig-row">Gross GMV<strong>{fmt_compact(kpis['gmv'])}</strong></div>
                    <div class="sig-row">Margin / order<strong>{fmt_inr(kpis['cm_per_order'])}</strong></div>
                    <div class="sig-row">Repeat customers<strong>{kpis['repeat_rate_pct']:.2f}%</strong></div>
                    <div class="sig-row">On time<strong>{kpis['on_time_pct']:.2f}%</strong></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# =============================================================================
# 2. ECONOMICS
# =============================================================================
    @st.dialog("Orders by city, store and hour", width="large")
    def explore_orders():
        st.caption("Amounts in ₹ per order. Repeat means at least two orders in the selection.")
        city = st.selectbox("Inspect city", sorted(f_df.city_clean.unique()))
        local = f_df.loc[f_df.city_clean == city]
        st.dataframe(economics_table(local, ["store_id", "hour_band"]), hide_index=True)
        store = st.selectbox("Inspect store", sorted(local.store_id.unique()))
        cols = ["created_at_ist", "hour_band", "gmv", "refund_gmv", "is_on_time", "experiment_group"]
        st.dataframe(local.loc[local.store_id == store, cols].sort_values("created_at_ist"), hide_index=True)

    if actions.button("Explore"):
        explore_orders()

elif page == "Economics":
    report = economics_table(post_all, ["city_clean", "hour_band"])
    @st.dialog("City × hour band", width="large")
    def economics_details():
        st.caption("₹ per order since launch. Store cost is divided among that store’s night orders on each date before filtering. Idle nights are pooled by city and week. Allocated costs may persist after cutting hours.")
        st.dataframe(report, hide_index=True)

    if actions.button("City × hour band", width="stretch"):
        economics_details()

    render_kpi_strip(
        [
            {"label": "Night Pre-Store CM", "value": f"+{fmt_inr(night_cm_pre)}", "pill": "Variable", "pcls": "p-mint", "sub": "Before dark-store overhead"},
            {"label": "Fixed Store Cost / Ord", "value": f"−{fmt_inr(night_sc_per_ord)}", "pill": "₹20.6L", "pcls": "p-violet", "sub": "16 stores × 56 nights × ₹2,300"},
            {"label": "Net Night CM / Ord", "value": fmt_inr(night_cm_net), "pill": "Q6 Night", "pcls": "p-coral", "sub": "vs +₹97.17 Day CM/order"},
            {"label": "Worst City (Q7)", "value": "Hyderabad", "pill": "−₹52.14", "pcls": "p-coral", "sub": "Gurugram: −₹50.65 / order"},
        ]
    )

    v_gap()

    def _wf(sub: pd.DataFrame, fixed_ord: float, title: str) -> go.Figure:
        gm = float(sub["goods_margin"].mean())
        fee = float(sub["delivery_fee"].mean())
        rider = float(sub["rider_cost_per_order"].mean())
        pkg = float(sub["packaging_cost"].mean())
        cm = gm + fee - rider - pkg - fixed_ord
        fig = go.Figure(
            go.Waterfall(
                cliponaxis=False,
                measure=["relative", "relative", "relative", "relative", "relative", "total"],
                x=["Goods 22%", "Fee", "Rider", "Pkg", "Store", "CM / Ord"],
                y=[gm, fee, -rider, -pkg, -fixed_ord, cm],
                text=[f"+₹{gm:.0f}", f"+₹{fee:.0f}", f"-₹{rider:.0f}", f"-₹{pkg:.0f}", f"-₹{fixed_ord:.0f}", f"₹{cm:+.1f}"],
                textposition="outside",
                textfont=dict(size=10.5),
                increasing=dict(marker=dict(color=MINT)),
                decreasing=dict(marker=dict(color=CORAL)),
                totals=dict(marker=dict(color=MINT if cm >= 0 else CORAL)),
                connector=dict(line=dict(color="rgba(255,255,255,0.12)")),
            )
        )
        fig.update_yaxes(range=[min(cm - 58, -82), max(gm + fee + 52, 170)])
        return style_fig(fig, preset="econ_bridge", title=title)

    wc1, wc2 = st.columns(2, gap="medium")
    with wc1:
        st.plotly_chart(_wf(night_all, night_sc_per_ord, "Night Order Margin Bridge (00:00–04:00)"), width="stretch", config=CHART_CFG, key="econ_wf_night")
    with wc2:
        st.plotly_chart(_wf(day_all, 0.0, "Day Order Margin Bridge (06:00–24:00)"), width="stretch", config=CHART_CFG, key="econ_wf_day")

    v_gap()

    ec1, ec2 = st.columns(2, gap="medium")
    with ec1:
        hr = post_all.groupby("hour_ist").agg(orders=("order_id", "count"), cm_pre=("cm_before_store", "mean")).reset_index()
        fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_hr.add_trace(
            go.Bar(
                x=hr["hour_ist"], y=hr["orders"], name="Orders",
                marker=dict(color=[CORAL if h == 3 else (MINT if h < 4 else VIOLET) for h in hr["hour_ist"]], cornerradius=6),
            ),
            secondary_y=False,
        )
        fig_hr.add_trace(go.Scatter(x=hr["hour_ist"], y=hr["cm_pre"], name="CM Pre-Store (₹)", line=dict(color=SKY, width=2.4)), secondary_y=True)
        fig_hr.update_xaxes(tickmode="linear", dtick=2)
        st.plotly_chart(style_fig(fig_hr, preset="econ_row2", title="Hourly Demand (03:00 AM = 3.3 ord/store-hr)"), width="stretch", config=CHART_CFG, key="econ_hr")

    with ec2:
        nc = night_all.groupby("city_clean").agg(orders=("order_id", "count"), cm_before=("cm_before_store", "sum"))
        nc["actual_sn"] = nc["orders"] / (4 * meta["num_launch_nights"])
        nc["be_sn"] = float(cost_cfg["night_store_cost_per_store_per_night_inr"]) / (nc["cm_before"] / nc["orders"])
        nc = nc.reset_index()
        fig_be = go.Figure()
        fig_be.add_trace(
            go.Bar(
                x=nc["city_clean"], y=nc["actual_sn"], name="Actual Ord / Store-Night",
                marker=dict(color=[CITY_PALETTE[c] for c in nc["city_clean"]], cornerradius=10),
                text=[f"{v:.1f}" for v in nc["actual_sn"]], textposition="inside",
                textfont=dict(color=INK, size=12),
            )
        )
        fig_be.add_trace(
            go.Scatter(
                x=nc["city_clean"], y=nc["be_sn"], name="Break-Even",
                mode="lines+markers", line=dict(color="#FFFFFF", dash="dash", width=2.2),
                marker=dict(size=8, color="#FFFFFF"),
            )
        )
        fig_be.update_yaxes(range=[0, max(nc["be_sn"].max(), nc["actual_sn"].max()) + 12])
        st.plotly_chart(style_fig(fig_be, preset="econ_row2", title="Actual vs Break-Even Orders / Store-Night"), width="stretch", config=CHART_CFG, key="econ_be")

# =============================================================================
    v_gap()
    policy, matrix = st.columns(2, gap="medium")
    with policy:
        scenarios = policy_contribution(exp_res["user_df"], total_sc)
        losses = -scenarios / 100000
        fig = go.Figure(go.Bar(
            x=losses.index, y=losses.values, marker_color=[VIOLET, MINT, CORAL],
            text=[f"₹{v:.2f}L" for v in losses], textposition="outside",
            hovertemplate="%{x} · ₹%{y:.2f} lakh loss<extra></extra>"))
        fig.update_yaxes(range=[0, losses.max()*1.3], ticksuffix="L")
        st.plotly_chart(style_fig(fig, title="Night contribution loss · 8 weeks", height=ECON_H),
                        width="stretch", config=CHART_CFG)
        st.caption(f"₹25 scenario · ₹{losses.iloc[0]-losses.iloc[1]:.2f}L lower loss assuming unchanged store costs and control-group behaviour.")
    with matrix:
        heat = report[report.hour_band.str.contains("Night")].pivot(
            index="city_clean", columns="hour_band", values="cm")
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=[h[:5] for h in heat.columns], y=heat.index,
            colorscale=[[0,CORAL],[.5,CARD],[1,MINT]], zmid=0, showscale=False,
            texttemplate="%{z:.1f}", xgap=3, ygap=3,
            hovertemplate="%{y} · %{x} IST<br>₹%{z:.2f} per order<extra></extra>"))
        fig.update_yaxes(automargin=True)
        st.plotly_chart(style_fig(fig, title="Night margin per order · ₹ by city and hour", height=ECON_H),
                        width="stretch", config=CHART_CFG)
        st.caption("Hourly bands in IST · Shorter hours help only if savings exceed lost contribution.")

# 3. EXPERIMENT
# =============================================================================
elif page == "Experiment":
    orders, margin = exp_res["itt_table"].iloc[1], exp_res["itt_table"].iloc[5]
    weekly = exp_res["weekly_novelty"]
    @st.dialog("Balance checks", width="large")
    def balance_checks():
        st.caption("Intervals cover absolute differences, in percentage points for conversion. Frequency among buyers and AOV depend on who ordered. AOV uncertainty accounts for repeat orders per user. Weekly and city comparisons are exploratory.")
        st.write(f"City mix p = {exp_res['city_p']:.3g} · Pre-launch orders per user p = {exp_res['pre_p']:.3g}")
        st.dataframe(exp_res["city_ct"])
        st.dataframe(exp_res["compliance_night"])

    if actions.button("Balance checks", width="stretch"):
        balance_checks()

    render_kpi_strip(
        [
            {"label": "Randomization (SRM)", "value": f"p = {exp_res['srm_p']:.3f}", "pill": "Review" if exp_res["srm_p"] < .05 else "Pass", "pcls": "p-coral" if exp_res["srm_p"] < .05 else "p-mint", "sub": f"{exp_res['n_ctrl']:,} vs {exp_res['n_treat']:,} users"},
            {"label": "Cumulative Lift (Q12)", "value": f"{orders['Rel Lift %']:+.2f}%", "pill": "W40–W47", "pcls": "p-violet", "sub": f"{orders['Control']:.4f} → {orders['Free Delivery']:.4f} ord/user"},
            {"label": "Final Week (W47)", "value": f"{weekly.iloc[-1]['lift_pct']:+.2f}%", "pill": "Inconclusive", "pcls": "p-coral", "sub": f"W40 {weekly.iloc[0]['lift_pct']:+.2f}%"},
            {"label": "CM change / user", "value": f"₹{margin['Abs Diff']:+.2f}", "pill": f"p = {margin['p-value']:.2g}", "pcls": "p-coral", "sub": "Before fixed costs"},
        ]
    )

    v_gap()

    ex1, ex2 = st.columns([1.3, 1], gap="medium")
    with ex1:
        wn = exp_res["weekly_novelty"]
        fig_nov = go.Figure()
        fig_nov.add_trace(go.Scatter(
            x=pd.concat([wn["week_label"], wn["week_label"][::-1]]),
            y=pd.concat([wn["lift_ci_high"], wn["lift_ci_low"][::-1]]),
            fill="toself", fillcolor="rgba(184,161,248,0.16)", line=dict(color="rgba(0,0,0,0)"),
            name="95% CI", hoverinfo="skip",
        ))
        fig_nov.add_trace(go.Scatter(
            x=wn["week_label"], y=wn["lift_pct"], mode="lines+markers+text", name="Weekly Lift %",
            line=dict(color=MINT, width=3), marker=dict(size=9, color=MINT),
            text=[f"{v:+.2f}%" if abs(v) < 1 else f"{v:+.1f}%" for v in wn["lift_pct"]],
            textposition="top center", textfont=dict(size=10.5),
        ))
        fig_nov.add_hline(y=0, line_dash="dash", line_color=CORAL)
        st.plotly_chart(style_fig(fig_nov, preset="exp_pair", title="Novelty Decay: Weekly Order Lift % (± 95% CI)"), width="stretch", config=CHART_CFG, key="exp_nov")

    with ex2:
        ch = exp_res["city_het"]
        fig_ch = go.Figure(go.Bar(
            x=ch["city"], y=ch["lift_pct"],
            marker=dict(color=[CITY_PALETTE[c] for c in ch["city"]], cornerradius=10),
            error_y=dict(type="data", symmetric=False, array=(ch["ci_high_pct"] - ch["lift_pct"]).tolist(), arrayminus=(ch["lift_pct"] - ch["ci_low_pct"]).tolist(), color=TEXT, thickness=2),
            text=[f"{v:+.1f}%" for v in ch["lift_pct"]],
            textposition="inside", insidetextanchor="start",
            textfont=dict(color=INK, size=12),
        ))
        fig_ch.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.22)")
        fig_ch.update_yaxes(range=[min(0, ch["ci_low_pct"].min() - 4), ch["ci_high_pct"].max() + 8])
        st.plotly_chart(style_fig(fig_ch, preset="exp_pair", title="Cumulative Lift % by City (± 95% CI)"), width="stretch", config=CHART_CFG, key="exp_city")

    v_gap()

    itt_rows = ""
    for _, r in exp_res["itt_table"].iterrows():
        pv = f"{r['p-value']:.2e}" if r["p-value"] < 0.001 else f"{r['p-value']:.4f}"
        color = MINT if (r["p-value"] < 0.05 and r["Abs Diff"] > 0) else (CORAL if (r["p-value"] < 0.05 and r["Abs Diff"] < 0) else MUTED)
        verdict = "Sig. Positive" if (r["p-value"] < 0.05 and r["Abs Diff"] > 0) else ("Sig. Negative" if (r["p-value"] < 0.05 and r["Abs Diff"] < 0) else "Not Sig.")
        itt_rows += (
            f"<tr><td><b>{r['Metric']}</b></td><td>{r['Control']:.3f}</td><td>{r['Free Delivery']:.3f}</td>"
            f"<td>{r['Rel Lift %']:+.2f}%</td><td>[{r['CI Low']:+.3f}, {r['CI High']:+.3f}]</td>"
            f"<td>{pv}</td><td style='color:{color};font-weight:700;'>{verdict}</td></tr>"
        )
    st.markdown(
        f'<div class="tbl-wrap"><table class="clean-tbl"><thead><tr><th>Metric</th><th>Control</th><th>Free Deliv.</th><th>Lift %</th><th>Difference · 95% CI</th><th>p-value</th><th>Status</th></tr></thead><tbody>{itt_rows}</tbody></table></div>',
        unsafe_allow_html=True,
    )

# =============================================================================
# 4. DATA & Qs
# =============================================================================
elif page == "Data & Qs":
    sub_view = st.radio(
        "View",
        ["12 Questions", "Data Quality", "Forecast & Halo"],
        horizontal=True,
        label_visibility="collapsed",
        key="dq_sub",
    )

    v_gap()

    if sub_view == "12 Questions":
        @st.dialog("Calculations", width="large")
        def show_calculation():
            qid = st.selectbox("Question", q_df.ID)
            row = q_df.set_index("ID").loc[qid]
            st.write(row["Answer"])
            st.code(row["Pandas"], language="python")
        if actions.button("Calculations", width="stretch"):
            show_calculation()

        cards_html = ""
        for _, r in q_df.iterrows():
            cards_html += (
                f'<div class="q-card">'
                f'<span class="q-id">{r["ID"]}</span>'
                f'<div class="q-body"><div class="q-text">{r["Question"]}</div><div class="q-ans">{r["Answer"]}</div></div>'
                f"</div>"
            )
        st.markdown(f'<div class="q-grid">{cards_html}</div>', unsafe_allow_html=True)

    elif sub_view == "Data Quality":
        render_kpi_strip(
            [
                {"label": "Raw → Clean (Q1)", "value": f"{meta['clean_delivered_all']:,}", "pill": "from 340,249", "pcls": "p-mint"},
                {"label": "Duplicates Fixed (Q10)", "value": f"{meta['duplicates_removed']:,}", "pill": "1,133 exact", "pcls": "p-violet"},
                {"label": "UTC Rows → IST (Q11)", "value": f"{meta['raw_utc_rows']:,}", "pill": "+05:30", "pcls": "p-sky"},
                {"label": "Refund '-R' Matched", "value": f"{meta['refund_match_all']:,}", "pill": "100%", "pcls": "p-mint"},
            ]
        )

        v_gap()

        d1, d2 = st.columns([1.22, 1], gap="medium")
        with d1:
            audit = DATA["audit_steps"].rename(columns={"Issue / Action": "Action"})
            st.markdown('<div class="tbl-wrap audit">' + audit.to_html(index=False, classes="clean-tbl", border=0) + '</div>', unsafe_allow_html=True)
        with d2:
            cc = meta["raw_city_counts"].sort_values("raw_rows", ascending=True)
            fig_cc = go.Figure(
                go.Bar(
                    x=cc["raw_rows"], y=cc["raw_city"], orientation="h",
                    marker=dict(color=[CORAL if v else MINT for v in cc["is_variant"]], cornerradius=6),
                    text=[f"{v:,}" for v in cc["raw_rows"]], textposition="outside",
                    textfont=dict(color=MUTED, size=10.5),
                    hovertemplate="<b>%{y}</b>: %{x:,} rows<extra></extra>",
                )
            )
            fig_cc.update_xaxes(range=[0, float(cc["raw_rows"].max()) * 1.2], tickformat=",d")
            fig_cc.update_yaxes(tickfont=dict(size=10.5))
            st.plotly_chart(style_fig(fig_cc, preset="dq_side", title="City Spellings (Coral = Non-Canonical)"), width="stretch", config=CHART_CFG, key="dq_cities")

    else:
        errors = fc_res["mae"]
        @st.dialog("Validation", width="large")
        def forecast_checks():
            st.caption(f"Selected model · {fc_res['model']}   |   W44–W47 rolling one-week MAE · Last week {errors.iloc[0]:.0f} orders vs damped trend {errors.iloc[1]:.0f}. Four checks only. Prediction bands are approximate.")
            st.dataframe(fc_res["checks"].round(1))
        if actions.button("Validation", width="stretch"):
            forecast_checks()

        b1, b2 = st.columns([1.5, 1], gap="medium")
        with b1:
            fc_df = fc_res["overall"]
            act = _sort_by_week(fc_df[fc_df["type"] == "Actual"])
            fcp = _sort_by_week(fc_df[fc_df["type"] == "Forecast"])
            ordered_weeks = list(act["week_label"]) + list(fcp["week_label"])

            y_min = min(float(act["orders"].min()), float(fcp["ci95_low"].min()), float(fc_res["steady_state_no_promo_weekly"]))
            y_max = max(float(act["orders"].max()), float(fcp["ci95_high"].max()))
            pad = max(280.0, (y_max - y_min) * 0.22)

            fig_fc = go.Figure()
            act_labels = [f"{v:,.0f}" if (i == 0 or i == len(act) - 1) else "" for i, v in enumerate(act["orders"])]
            fig_fc.add_trace(
                go.Scatter(
                    x=act["week_label"], y=act["orders"], mode="lines+markers+text", name="Actual (W40–W47)",
                    line=dict(color=VIOLET, width=3.2), marker=dict(size=8, color=VIOLET),
                    text=act_labels, textposition="top center", textfont=dict(color=VIOLET, size=11),
                    hovertemplate="%{x} Actual: <b>%{y:,.0f}</b> night orders<extra></extra>",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=pd.concat([fcp["week_label"], fcp["week_label"][::-1]]),
                    y=pd.concat([fcp["ci95_high"], fcp["ci95_low"][::-1]]),
                    fill="toself", fillcolor="rgba(125,211,252,0.14)", line=dict(color="rgba(0,0,0,0)"),
                    name="95% PI", hoverinfo="skip",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=pd.concat([fcp["week_label"], fcp["week_label"][::-1]]),
                    y=pd.concat([fcp["ci80_high"], fcp["ci80_low"][::-1]]),
                    fill="toself", fillcolor="rgba(155,246,198,0.22)", line=dict(color="rgba(0,0,0,0)"),
                    name="80% PI", hoverinfo="skip",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=pd.concat([act["week_label"].tail(1), fcp["week_label"]]),
                    y=pd.concat([act["orders"].tail(1), fcp["orders"]]),
                    mode="lines+markers+text", name="Forecast (W48–W51)",
                    line=dict(color=MINT, width=3.2, dash="dash"),
                    marker=dict(size=9, color=MINT, line=dict(color=INK, width=1.5)),
                    text=[""] + [f"{v:,.0f}" for v in fcp["orders"]],
                    textposition="top center", textfont=dict(color=MINT, size=11.5),
                    hovertemplate="%{x} Forecast: <b>%{y:,.0f}</b> night orders<extra></extra>",
                )
            )
            fig_fc.add_vline(
                x=len(act) - 0.5, line_dash="dot", line_color="rgba(255,255,255,0.24)",
                annotation_text="Forecast →", annotation_position="top right", annotation_font=dict(color=MUTED, size=10.5),
            )
            floor_val = fc_res["steady_state_no_promo_weekly"]
            fig_fc.add_hline(
                y=floor_val, line_dash="dot", line_color=CORAL, line_width=2,
                annotation_text=f"Paid scenario ({floor_val:,.0f}/wk)",
                annotation_position="bottom left", annotation_font=dict(color=CORAL, size=11),
            )
            fig_fc.update_xaxes(type="category", categoryorder="array", categoryarray=ordered_weeks)
            fig_fc.update_yaxes(range=[max(0, y_min - pad), y_max + pad], tickformat=",d", title="Weekly Night Orders")
            st.plotly_chart(
                style_fig(fig_fc, preset="forecast_main", title="4-Week Night Demand Forecast (W48–W51)", legend_bottom=True),
                width="stretch", config=CHART_CFG, key="fc_chart_w40_w51",
            )

            v_gap()
            segment = halo_res["segment_summary"][["segment", "users", "pre_day_mean", "post_day_mean", "day_delta_mean"]].copy()
            segment.columns = ["Customer group", "Users", "Before", "After", "Change"]
            st.markdown('<div class="tbl-wrap fc-tbl-wrap"><div class="segment-note">Day orders per user · Self-selected groups, no causal inference</div>' +
                        segment.to_html(index=False, classes="clean-tbl compact-tbl", border=0, float_format="{:.3f}".format) + '</div>', unsafe_allow_html=True)

        with b2:
            fig_halo = go.Figure(
                go.Bar(
                    x=["Control (₹25)", "Free Delivery (₹0)"],
                    y=[halo_res["causal_ctrl_day"], halo_res["causal_treat_day"]],
                    marker=dict(color=[VIOLET, SKY], cornerradius=12), width=0.5,
                    text=[f"{halo_res['causal_ctrl_day']:.3f}", f"{halo_res['causal_treat_day']:.3f}"],
                    textposition="outside", textfont=dict(color=TEXT, size=13),
                    hovertemplate="%{x}: <b>%{y:.3f}</b> day orders/user<extra></extra>",
                )
            )
            fig_halo.update_yaxes(range=[0, max(halo_res["causal_ctrl_day"], halo_res["causal_treat_day"]) * 1.28], title="Day Ord / User")
            st.plotly_chart(
                style_fig(fig_halo, preset="halo_side", title=f"Day-Order Halo Check (p = {halo_res['causal_p']:.3f})"),
                width="stretch", config=CHART_CFG, key="fc_halo_bar",
            )

            v_gap()

            c_rows = "".join(
                f"<tr><td><b>{r['City']}</b></td><td>{r['W47 Actual']}</td><td>{r['Avg Forecast / Wk']}</td><td>{r['Avg Orders / Store-Night']}</td></tr>"
                for _, r in fc_res["city_summary"].iterrows()
            )
            st.markdown(
                f'<div class="tbl-wrap fc-tbl-wrap"><table class="clean-tbl compact-tbl"><thead><tr><th>City</th><th>W47</th><th>Fcst/Wk</th><th>Ord/SN</th></tr></thead><tbody>{c_rows}</tbody></table></div>',
                unsafe_allow_html=True,
            )

# =============================================================================
# 5. ASK THE DATA
# =============================================================================
elif page == "Ask the Data":
    st.markdown(
        f"""
        <div class="chat-header">
          <div style="display:flex;align-items:center;gap:0.55rem;">
            <span style="font-size:1.38rem;">🦉</span>
            <div>
              <div style="font-size:1rem;font-weight:800;color:{TEXT};line-height:1.1;">Ask the Data</div>
              <div style="font-size:0.72rem;color:{MUTED};">Zippto Night Owl AI · Grounded on cleaned dataset</div>
            </div>
          </div>
          <div style="font-size:0.75rem;font-weight:700;color:{MINT};display:flex;align-items:center;">
            <span class="dot-live"></span>Zippto · v1.1
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    v_gap(small=True)

    if "chat_msgs" not in st.session_state:
        st.session_state.chat_msgs = [
            {
                "role": "assistant",
                "text": "Hi! Ask me anything about Zippto Night Owl — city profitability, why free night delivery faded, Q1–Q12, or the 4-week forecast.",
            }
        ]

    with st.container(key="chat-box"):
        chat_box = st.container(border=True, height=max(235, height_px - 315))
        with chat_box:
            for msg in st.session_state.chat_msgs:
                with st.chat_message(msg["role"], avatar="🦉" if msg["role"] == "assistant" else "👤"):
                    st.markdown(msg["text"])

    v_gap(small=True)

    with st.container(key="chat-starters"):
        ch_cols = st.columns(3)
        starters = ["Why did free delivery fail?", "Compare Bengaluru & Hyderabad", "What is Q6?"]
        chosen = None
        for idx, qtxt in enumerate(starters):
            if ch_cols[idx].button(qtxt, key=f"starter_{idx}", width="stretch"):
                chosen = qtxt

    v_gap(small=True)

    typed = st.chat_input("Ask a question about the data...")
    prompt_in = chosen or typed

    if prompt_in:
        st.session_state.chat_msgs.append({"role": "user", "text": prompt_in})
        with chat_box:
            with st.chat_message("user", avatar="👤"):
                st.markdown(prompt_in)
            with st.chat_message("assistant", avatar="🦉"):
                slot = st.empty()
                slot.markdown(
                    '<div class="think-wrap"><span class="think-ring"></span><span>Analyzing Zippto data…</span></div>',
                    unsafe_allow_html=True,
                )
                full_text = ""
                streamed_ok = False
                fallback_reason = "AI service unavailable"
                if GROQ_API_KEY:
                    try:
                        ctx = build_verified_context(DATA, q_df, exp_res, halo_res, fc_res, kpis, active_filters_desc)
                        for chunk in stream_groq(
                            GROQ_API_KEY, prompt_in, ctx,
                            history=st.session_state.chat_msgs[:-1], model=GROQ_MODEL,
                        ):
                            streamed_ok = True
                            full_text += chunk
                            slot.markdown(full_text + " ▌")
                    except Exception as exc:
                        streamed_ok = False
                        if getattr(exc, "code", None) == 429:
                            fallback_reason = "AI rate limit reached"

                if not streamed_ok or not full_text.strip():
                    fallback_txt = local_query_engine(
                        prompt_in, DATA, q_df, exp_res, halo_res, fc_res, kpis, active_filters_desc,
                        history=st.session_state.chat_msgs[:-1],
                    )["text"]
                    fallback_txt = f"*{fallback_reason} — verified local answer.*\n\n" + fallback_txt
                    full_text = ""
                    words = fallback_txt.split(" ")
                    for i, w in enumerate(words):
                        full_text += ("" if i == 0 else " ") + w
                        slot.markdown(full_text + " ▌")
                        time.sleep(0.018)

                slot.markdown(full_text.strip())

        st.session_state.chat_msgs.append({"role": "assistant", "text": full_text.strip()})

# =============================================================================
# 6. MEMO
# =============================================================================
elif page == "Memo":
    st.markdown(
        f"""
        <div class="memo-grid">
          <div class="memo-card">
            <div>
              <div style="font-size:0.74rem;font-weight:700;letter-spacing:0.12em;color:{MINT};text-transform:uppercase;">CFO Decision Memo</div>
              <h2 style="margin:0.25rem 0 0.2rem 0;color:{TEXT};font-size:clamp(1.4rem,2vw,1.9rem);">Zippto Night Owl: 8-Week Review</h2>
              <div style="font-size:0.84rem;color:{MUTED};">To: Chief Financial Officer &nbsp;·&nbsp; From: Data &amp; Analytics &nbsp;·&nbsp; 28 Sep – 22 Nov 2026</div>
              <div class="memo-decision">
                <strong style="color:{MINT};font-size:0.74rem;text-transform:uppercase;letter-spacing:0.08em;">Executive Decision</strong><br/>
                <span style="color:{TEXT};font-size:0.96rem;line-height:1.55;">
                  <strong>Restore the ₹25 fee in stages</strong> and focus full midnight-to-4 AM coverage on <strong>Bengaluru &amp; Mumbai</strong>. Test a ₹499 minimum order value in Gurugram &amp; Hyderabad.
                </span>
              </div>
              <p style="font-size:0.9rem;line-height:1.62;color:{TEXT};margin:0.75rem 0;">
                <strong>1. Night loses money today:</strong> −₹21.52/order vs +₹97.17 (Day) after ₹20.61 L in fixed store costs. Night AOV is ₹100 smaller (₹475 vs ₹575) and refunds are 1.5× higher (2.72% vs 1.81%). <strong>Eight-week scenario:</strong> restoring the full ₹25 fee could reduce the observed loss from ₹6.32 lakh to ₹3.68 lakh (about 42%), assuming control-arm outcomes scale to all 42,000 assigned users and fixed overhead remains unchanged.
              </p>
              <p style="font-size:0.9rem;line-height:1.62;color:{TEXT};margin:0.75rem 0;">
                <strong>2. Estimated lift fell near zero:</strong> Weekly order lift fell from <strong>+36.6% (W40)</strong> to <strong>−0.03% (W47)</strong>. W47 CI spans −7.50% to +7.44%. Conversion &amp; AOV changes were inconclusive while margin/user dropped <strong>−₹12.48</strong> (<em>p</em> = 5.50×10⁻⁴⁸).
              </p>
              <p style="font-size:0.9rem;line-height:1.62;color:{TEXT};margin:0.75rem 0;">
                <strong>3. Core demand is strong:</strong> 16.89% order share, <strong>85.72% repeat rate</strong>, and <strong>80.31% on-time delivery</strong> — fix unit economics instead of exiting.
              </p>
            </div>
            <div style="border-top:1px solid {BORDER};padding-top:0.85rem;font-size:0.84rem;line-height:1.55;color:{MUTED};">
              <strong style="color:{CORAL};">Key Risks &amp; Mitigations:</strong> Closing stores abruptly risks repeat users — trim 03:00–04:00 AM first. A single week cannot rule out demand loss. Restore ₹25 in stages and track four-week retention against a holdout.
            </div>
          </div>

          <div class="memo-card">
            <div>
              <div style="font-size:0.74rem;font-weight:700;letter-spacing:0.12em;color:{VIOLET};text-transform:uppercase;">AI Judgment</div>
              <h2 style="margin:0.25rem 0 1.05rem 0;color:{TEXT};font-size:clamp(1.32rem,1.85vw,1.72rem);">How AI Helped &amp; What We Caught</h2>
              <div class="sig-row" style="align-items:flex-start;padding:0.9rem 1rem;margin-bottom:0.7rem;">
                <div><div class="sig-name" style="color:{MINT};font-size:0.9rem;">✅ Where AI Helped</div><div class="sig-sub" style="color:{TEXT};font-size:0.84rem;line-height:1.55;margin-top:0.28rem;">Accelerated the data cleaning pipeline, Plotly visuals, Pandas calculations for Q1–Q12, and statistical testing boilerplate.</div></div>
              </div>
              <div class="sig-row" style="align-items:flex-start;padding:0.9rem 1rem;margin-bottom:0.7rem;">
                <div><div class="sig-name" style="color:{SKY};font-size:0.9rem;">🔍 How We Verified</div><div class="sig-sub" style="color:{TEXT};font-size:0.84rem;line-height:1.55;margin-top:0.28rem;">Cross-matched all 12 KPIs across notebook &amp; dashboard, checked all 896 store-nights explicitly, and verified SRM, city balance, pre-launch &amp; fee compliance.</div></div>
              </div>
              <div class="sig-row" style="align-items:flex-start;padding:0.9rem 1rem;">
                <div><div class="sig-name" style="color:{CORAL};font-size:0.9rem;">⚠️ Mistakes Caught</div><div class="sig-sub" style="color:{TEXT};font-size:0.84rem;line-height:1.6;margin-top:0.28rem;">
                  &bull; <strong>0% refund bug:</strong> Missed <code>-R</code> suffix on refund IDs; stripping matched 10,005/10,005.<br/>
                  &bull; <strong>UTC midnight shift:</strong> Fixed <code>legacy_pos</code> UTC→IST conversion.<br/>
                  &bull; <strong>Nov 23 tail rows:</strong> Caught 36 refund-only rows so night count stays 56.
                </div></div>
              </div>
            </div>
            <div style="border-top:1px solid {BORDER};padding-top:0.85rem;font-size:0.82rem;color:{MUTED};">
              Walkthrough ready: cleaning decisions · margin formula · experiment validity
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
