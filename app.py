# -*- coding: utf-8 -*-
"""Aplikasi Peramalan SARIMA (Streamlit) — Unggah File CSV / Excel."""
import html
import io
import itertools
import os
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller, pacf

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ konfigurasi halaman
st.set_page_config(
    page_title="SARIMA Forecasting Studio",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 10% 0%, #E0F2FE 0%, #F3F6FA 38%, #F8FAFC 100%);
}

/* Sembunyikan toolbar pojok kanan atas & footer */
header[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
#MainMenu,
footer,
.stDeployButton,
button[title="View source"],
a[href*="github.com"] {
    display: none !important;
    visibility: hidden !important;
}

.block-container {
    padding-top: 1.25rem;
    padding-bottom: 3rem;
    max-width: 1360px;
}

/* Elevated Card Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0 !important;
    border-radius: 16px !important;
    padding: 0.35rem 0.45rem !important;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
}

/* Hero Header */
.hero-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(125deg, #0B1120 0%, #162B4D 48%, #0F766E 100%);
    padding: 1.85rem 2.1rem;
    border-radius: 20px;
    color: #FFFFFF;
    margin-bottom: 1.25rem;
    box-shadow: 0 16px 36px -10px rgba(15, 23, 42, 0.28);
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.hero-card::before {
    content: "";
    position: absolute;
    top: -60px;
    right: -40px;
    width: 260px;
    height: 260px;
    background: radial-gradient(circle, rgba(45, 212, 191, 0.28) 0%, rgba(45, 212, 191, 0) 70%);
    pointer-events: none;
}
.hero-card::after {
    content: "";
    position: absolute;
    bottom: -80px;
    left: 30%;
    width: 280px;
    height: 200px;
    background: radial-gradient(circle, rgba(56, 189, 248, 0.18) 0%, rgba(56, 189, 248, 0) 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(20, 184, 166, 0.22);
    color: #5EEAD4;
    border: 1px solid rgba(94, 234, 212, 0.35);
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.7rem;
}
.hero-title {
    font-size: 1.95rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.025em;
    color: #F8FAFC;
    line-height: 1.2;
}
.hero-sub {
    font-size: 0.96rem;
    color: #CBD5E1;
    margin: 0;
    max-width: 780px;
    line-height: 1.5;
}
.hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin-top: 1rem;
}
.hero-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(255, 255, 255, 0.10);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.16);
    padding: 0.38rem 0.85rem;
    border-radius: 999px;
    font-size: 0.82rem;
    color: #E2E8F0;
}
.hero-chip b {
    color: #FFFFFF;
    font-weight: 700;
}
.hero-chip-mono {
    font-family: 'JetBrains Mono', monospace;
    color: #5EEAD4 !important;
}

/* Custom KPI Bento Cards */
.kpi-card {
    position: relative;
    overflow: hidden;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 26px rgba(15, 23, 42, 0.08);
}
.kpi-accent-bar {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
}
.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.65rem;
}
.kpi-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
}
.kpi-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.05rem;
}
.kpi-value {
    font-size: 1.62rem;
    font-weight: 800;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.15;
    margin-bottom: 0.45rem;
}
.kpi-sub {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
}

/* Accent themes for KPI cards */
.kpi-teal .kpi-accent-bar { background: linear-gradient(90deg, #0F766E, #14B8A6); }
.kpi-teal .kpi-icon { background: #CCFBF1; color: #0F766E; }
.kpi-teal .kpi-sub { background: #F0FDFA; color: #0F766E; }

.kpi-indigo .kpi-accent-bar { background: linear-gradient(90deg, #4338CA, #6366F1); }
.kpi-indigo .kpi-icon { background: #E0E7FF; color: #4338CA; }
.kpi-indigo .kpi-sub { background: #EEF2FF; color: #4338CA; }

.kpi-sky .kpi-accent-bar { background: linear-gradient(90deg, #0369A1, #38BDF8); }
.kpi-sky .kpi-icon { background: #E0F2FE; color: #0369A1; }
.kpi-sky .kpi-sub { background: #F0F9FF; color: #0369A1; }

.kpi-amber .kpi-accent-bar { background: linear-gradient(90deg, #D97706, #F59E0B); }
.kpi-amber .kpi-icon { background: #FEF3C7; color: #B45309; }
.kpi-amber .kpi-sub { background: #FFFBEB; color: #B45309; }

.kpi-rose .kpi-accent-bar { background: linear-gradient(90deg, #BE123C, #FB7185); }
.kpi-rose .kpi-icon { background: #FFE4E6; color: #BE123C; }
.kpi-rose .kpi-sub { background: #FFF1F2; color: #BE123C; }

.kpi-emerald .kpi-accent-bar { background: linear-gradient(90deg, #047857, #10B981); }
.kpi-emerald .kpi-icon { background: #D1FAE5; color: #047857; }
.kpi-emerald .kpi-sub { background: #ECFDF5; color: #047857; }

/* Section Card Header */
.sec-header {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 0.65rem;
    padding-bottom: 0.55rem;
    border-bottom: 1px solid #F1F5F9;
}
.sec-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #F0FDFA, #E0F2FE);
    border: 1px solid #CCFBF1;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1rem;
    flex-shrink: 0;
}
.sec-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
    line-height: 1.25;
}
.sec-sub {
    font-size: 0.8rem;
    color: #64748B;
    margin: 0.1rem 0 0 0;
}

/* Tabs Modern Pill Bar */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: #FFFFFF;
    padding: 6px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab"] {
    height: 44px;
    border-radius: 10px;
    padding: 0 18px;
    font-weight: 600;
    font-size: 0.88rem;
    color: #475569;
    background-color: transparent;
    border: none;
    transition: all 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #F1F5F9;
    color: #0F172A;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(13, 148, 136, 0.28);
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Callout / Status Banners */
.info-banner {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    background: linear-gradient(135deg, #F0F9FF 0%, #F8FAFC 100%);
    border: 1px solid #BAE6FD;
    border-left: 4px solid #0284C7;
    padding: 0.9rem 1.15rem;
    border-radius: 12px;
    font-size: 0.9rem;
    color: #1E293B;
    margin-bottom: 1rem;
}
.status-card-ok {
    background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
    border: 1px solid #A7F3D0;
    border-left: 4px solid #10B981;
    padding: 1rem 1.2rem;
    border-radius: 12px;
    color: #064E3B;
    margin-bottom: 1rem;
}
.status-card-warn {
    background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 40%);
    border: 1px solid #FDE68A;
    border-left: 4px solid #F59E0B;
    padding: 1rem 1.2rem;
    border-radius: 12px;
    color: #78350F;
    margin-bottom: 1rem;
}

/* Onboarding Step Cards */
.step-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.25rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    height: 100%;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
.step-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.07);
}
.step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px;
    height: 30px;
    border-radius: 9px;
    font-weight: 800;
    font-size: 0.85rem;
    color: #FFFFFF;
    margin-bottom: 0.7rem;
}
.step-title {
    font-size: 1rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.3rem;
}
.step-desc {
    font-size: 0.85rem;
    color: #64748B;
    line-height: 1.5;
    margin: 0;
}

/* Cheat Sheet Cards */
.guide-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    height: 100%;
}
.guide-card h4 {
    margin: 0 0 0.45rem 0;
    font-size: 0.92rem;
    color: #0F172A;
}
.guide-card p {
    margin: 0;
    font-size: 0.84rem;
    color: #475569;
    line-height: 1.55;
}

/* File Uploader Highlight */
div[data-testid="stFileUploader"] section {
    border: 2px dashed #0D9488;
    border-radius: 14px;
    background: linear-gradient(180deg, #F0FDFA 0%, #FFFFFF 100%);
    padding: 1rem;
}

/* Sidebar Styling */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
.sidebar-brand {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 60%, #0F766E 100%);
    color: #FFFFFF;
    padding: 1rem 1.1rem;
    border-radius: 14px;
    margin-bottom: 1rem;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.16);
}
.sidebar-brand-title {
    font-size: 1.08rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.01em;
}
.sidebar-brand-sub {
    font-size: 0.78rem;
    color: #CBD5E1;
    margin: 0.2rem 0 0 0;
}
.sidebar-order-badge {
    font-family: 'JetBrains Mono', monospace;
    background: linear-gradient(135deg, #0F766E 0%, #0284C7 100%);
    color: #FFFFFF;
    text-align: center;
    padding: 0.65rem;
    border-radius: 11px;
    font-weight: 700;
    font-size: 0.92rem;
    letter-spacing: 0.02em;
    margin: 0.6rem 0 0.4rem 0;
    box-shadow: 0 4px 12px rgba(15, 118, 110, 0.28);
}

/* Button Styling */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
    border: none;
    border-radius: 11px;
    padding: 0.6rem 1.4rem;
    font-weight: 700;
    box-shadow: 0 6px 16px rgba(13, 148, 136, 0.26);
    transition: all 0.2s ease;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 8px 20px rgba(13, 148, 136, 0.36);
    transform: translateY(-1px);
}
.stDownloadButton > button {
    border-radius: 11px;
    font-weight: 600;
    border: 1px solid #0D9488;
    color: #0F766E;
    background: #F0FDFA;
}
.stDownloadButton > button:hover {
    background: #CCFBF1;
    border-color: #0F766E;
}

/* Table Container Polish */
div[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

BULAN = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "agu": 8, "agt": 8,
    "sep": 9, "okt": 10, "nov": 11, "des": 12,
    "january": 1, "february": 2, "march": 3, "may": 5, "june": 6, "july": 7,
    "august": 8, "october": 10, "december": 12,
}

NAMA_BULAN_ID = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
    7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}


# ------------------------------------------------------------------ komponen UI pembantu
def render_kpi_card(label: str, value: str, sub: str, icon: str, accent: str = "teal") -> str:
    return (
        f'<div class="kpi-card kpi-{accent}">'
        f'<div class="kpi-accent-bar"></div>'
        f'<div class="kpi-top">'
        f'<span class="kpi-label">{html.escape(label)}</span>'
        f'<span class="kpi-icon">{icon}</span>'
        f'</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<span class="kpi-sub">{html.escape(sub)}</span>'
        f'</div>'
    )


def render_section_header(icon: str, title: str, subtitle: str = ""):
    sub_html = f'<p class="sec-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="sec-header">'
        f'<div class="sec-icon">{icon}</div>'
        f'<div><h3 class="sec-title">{html.escape(title)}</h3>{sub_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def kategori_mape(mape: float) -> tuple[str, str]:
    if np.isnan(mape):
        return "Tidak terhitung", "sky"
    if mape < 10:
        return "Sangat Akurat (<10%)", "emerald"
    if mape < 20:
        return "Akurat (10–20%)", "teal"
    if mape < 50:
        return "Cukup Layak (20–50%)", "amber"
    return "Perlu Penyesuaian (>50%)", "rose"


# ------------------------------------------------------------------ util pembaca file
def deteksi_header(raw: pd.DataFrame) -> pd.DataFrame:
    """Mendeteksi format tabel (vertikal atau horizontal/memanjang ke samping) & baris header."""
    if raw.shape[1] > 12:
        for i in range(min(10, len(raw))):
            first_cell = str(raw.iloc[i, 0]).strip().lower() if pd.notna(raw.iloc[i, 0]) else ""
            if first_cell in ("tahun", "year", "periode", "bulan", "month"):
                sub = raw.iloc[i:].dropna(how="all").reset_index(drop=True)
                sub_t = sub.T.reset_index(drop=True)
                sub_t.columns = [str(c).strip() if pd.notna(c) else f"Kolom_{j+1}" for j, c in enumerate(sub_t.iloc[0])]
                df_h = sub_t.iloc[1:].dropna(how="all").reset_index(drop=True)
                return df_h

    idx = 0
    kata_kunci = {"tahun", "bulan", "tanggal", "periode", "year", "month", "date", "waktu"}
    for i in range(min(15, len(raw))):
        vals = [str(v).strip().lower() for v in raw.iloc[i].dropna()]
        if any(any(k in v for k in kata_kunci) for v in vals) and len(vals) >= 2:
            idx = i
            break
    else:
        for i in range(min(15, len(raw) - 1)):
            if raw.iloc[i].notna().sum() >= 2 and raw.iloc[i + 1].notna().sum() >= 2:
                idx = i
                break

    df = raw.iloc[idx + 1:].copy()
    df.columns = [str(c).strip() if pd.notna(c) else f"Kolom_{j+1}" for j, c in enumerate(raw.iloc[idx])]
    df = df.dropna(how="al
