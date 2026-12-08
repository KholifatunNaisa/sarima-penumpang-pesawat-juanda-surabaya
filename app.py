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
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def daftar_sheet_bytes(file_bytes: bytes, nama_file: str) -> list:
    """Mengambil daftar nama sheet jika file berupa Excel."""
    if nama_file.lower().endswith((".xlsx", ".xls")):
        xls = pd.ExcelFile(io.BytesIO(file_bytes))
        return xls.sheet_names
    return []


def baca_file_bytes(file_bytes: bytes, nama_file: str, sheet_name=0, sep_csv="Otomatis") -> pd.DataFrame:
    """Membaca CSV (deteksi pemisah koma/titik koma/tab) atau Excel multi-sheet dari bytes."""
    if nama_file.lower().endswith(".csv"):
        teks = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                teks = file_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if teks is None:
            teks = file_bytes.decode("utf-8", errors="replace")

        if sep_csv == "Koma (,)":
            sep = ","
        elif sep_csv == "Titik koma (;)":
            sep = ";"
        elif sep_csv == "Tab (\\t)":
            sep = "\t"
        else:
            baris_awal = next((ln for ln in teks.splitlines() if ln.strip()), "")
            sep = ";" if baris_awal.count(";") > baris_awal.count(",") else ","

        raw = pd.read_csv(io.StringIO(teks), header=None, sep=sep)
        return deteksi_header(raw)
    else:
        raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, header=None)
        return deteksi_header(raw)


def bersihkan_angka(series: pd.Series) -> pd.Series:
    """Mengonversi kolom nilai menjadi numerik meski mengandung pemisah ribuan/spasi."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s_str = series.astype(str).str.strip()
    s_clean = s_str.str.replace(r"\.(?=\d{3}(\D|$))", "", regex=True)
    s_clean = s_clean.str.replace(",", ".", regex=False)
    return pd.to_numeric(s_clean, errors="coerce")


def susun_deret(df, kol_tahun, kol_bulan, kol_nilai, kol_tanggal, mode):
    if mode == "Kolom Tahun + Bulan":
        bln = df[kol_bulan].astype(str).str.strip().str.lower().map(BULAN)
        bln = bln.fillna(pd.to_numeric(df[kol_bulan], errors="coerce"))
        thn = pd.to_numeric(df[kol_tahun], errors="coerce")
        tgl = pd.to_datetime(dict(year=thn, month=bln, day=1), errors="coerce")
    else:
        tgl = pd.to_datetime(df[kol_tanggal], errors="coerce")
        tgl = tgl.dt.to_period("M").dt.to_timestamp()
    nilai = bersihkan_angka(df[kol_nilai])
    s = pd.Series(nilai.values, index=tgl, name="Nilai").dropna()
    s = s[~s.index.isna()]
    s = s.groupby(level=0).mean().sort_index()
    s = s.asfreq("MS")
    return s


def metrik(aktual, ramalan):
    a = np.asarray(aktual, float)
    f = np.asarray(ramalan, float)
    e = a - f
    mae = np.mean(np.abs(e))
    mse = np.mean(e ** 2)
    rmse = np.sqrt(mse)
    mask = a != 0
    mape = np.mean(np.abs(e[mask] / a[mask])) * 100 if mask.any() else np.nan
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE (%)": mape}


def fmt(x, d=2):
    return f"{x:,.{d}f}"


def redam_outlier_series(s: pd.Series) -> tuple[pd.Series, int]:
    """Meredam anomali ekstrem (mis. anjlok pandemi) memakai batas IQR pada skala log1p."""
    s_pos = s.clip(lower=0)
    s_log = np.log1p(s_pos)
    q1, q3 = float(s_log.quantile(0.25)), float(s_log.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return s.copy(), 0
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s_log < low) | (s_log > high)
    n_out = int(mask.sum())
    if n_out == 0:
        return s.copy(), 0
    s_clean_log = s_log.clip(lower=low, upper=high)
    return np.expm1(s_clean_log), n_out


def fit_sarima(y, order, sorder, use_log: bool = False, trend: str = "n"):
    """Melatih SARIMAX dengan stabilitas stasioneritas & opsi transformasi log1p."""
    y_fit = np.log1p(y.clip(lower=0)) if use_log else y
    try:
        mod = SARIMAX(
            y_fit,
            order=order,
            seasonal_order=sorder,
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        return mod.fit(disp=False, maxiter=200)
    except Exception:
        mod = SARIMAX(
            y_fit,
            order=order,
            seasonal_order=sorder,
            trend=trend,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return mod.fit(disp=False, maxiter=200)


def konversi_ramalan(fc, use_log: bool, ref_max: float):
    """Mengembalikan (predicted_mean, conf_int) pada skala asli tanpa overflow."""
    cap_log = max(30.0, float(np.log1p(max(ref_max, 1.0))) + 5.0)
    mean_raw = fc.predicted_mean
    ci_raw = fc.conf_int(alpha=0.05)
    if use_log:
        mean = np.expm1(mean_raw.clip(upper=cap_log)).clip(lower=0)
        ci = np.expm1(ci_raw.clip(upper=cap_log)).clip(lower=0)
    else:
        mean = mean_raw.clip(lower=0)
        ci = ci_raw.clip(lower=0)
    return mean, ci


def latih_dan_evaluasi(
    y: pd.Series,
    order: tuple[int, int, int],
    sorder: tuple[int, int, int, int],
    n_uji: int,
    nama_sumber: str,
    use_log: bool = False,
    trend: str = "n",
    clean_outlier: bool = False,
) -> dict:
    """Melatih model pada data latih, mengevaluasi out-of-sample pada data uji, dan melatih full data."""
    p, d, _ = order
    _, D, _, s_per = sorder
    train, test = y.iloc[:-n_uji], y.iloc[-n_uji:]

    n_outliers = 0
    if clean_outlier:
        train_fit, n_outliers = redam_outlier_series(train)
        y_full_fit, _ = redam_outlier_series(y)
    else:
        train_fit = train
        y_full_fit = y

    m_train = fit_sarima(train_fit, order, sorder, use_log=use_log, trend=trend)
    pred_uji, _ = konversi_ramalan(m_train.get_forecast(steps=n_uji), use_log=use_log, ref_max=float(y.max()))
    pred_uji.index = test.index

    skip = d + D * s_per
    fitted_raw = m_train.fittedvalues.iloc[skip:]
    if use_log:
        cap_log = max(30.0, float(np.log1p(max(float(train.max()), 1.0))) + 5.0)
        fitted = np.expm1(fitted_raw.clip(upper=cap_log)).clip(lower=0)
    else:
        fitted = fitted_raw.clip(lower=0)

    m_full = fit_sarima(y_full_fit, order, sorder, use_log=use_log, trend=trend)
    return dict(
        order=order,
        sorder=sorder,
        nama_sumber=nama_sumber,
        use_log=use_log,
        trend=trend,
        clean_outlier=clean_outlier,
        n_outliers=n_outliers,
        train=train,
        test=test,
        pred_uji=pred_uji,
        fitted=fitted,
        m_train=m_train,
        m_full=m_full,
    )


def cari_model_terbaik(
    y: pd.Series,
    n_uji: int,
    s_per: int,
    mode_lengkap: bool = False,
    progress_cb=None,
) -> tuple[pd.DataFrame, dict | None]:
    """Mencari kombinasi (p,d,q)(P,D,Q), skala log1p, trend, dan outlier dengan MAPE data uji terendah."""
    train, test = y.iloc[:-n_uji], y.iloc[-n_uji:]
    _, n_out_det = redam_outlier_series(train)
    opsi_outlier = [False, True] if n_out_det > 0 else [False]

    if mode_lengkap:
        kandidat_diff = [(0, 1), (1, 0), (0, 0), (1, 1)]
        kandidat_pq_PQ = [
            (pp, qq, PP, QQ)
            for pp in (0, 1, 2)
            for qq in (0, 1, 2)
            for PP in (0, 1)
            for QQ in (0, 1)
            if (pp + qq + PP + QQ) <= 3
        ]
        opsi_log = [False, True]
        kandidat = [
            (pp, dd, qq, PP, DD, QQ, lg, "c" if (dd == 0 and DD == 0) else "n", co)
            for (dd, DD) in kandidat_diff
            for (pp, qq, PP, QQ) in kandidat_pq_PQ
            for lg in opsi_log
            for co in opsi_outlier
        ]
    else:
        pola_inti = [
            (0, 0, 0, 0),
            (1, 0, 0, 0),
            (0, 1, 0, 0),
            (1, 1, 0, 0),
            (0, 0, 0, 1),
            (1, 0, 0, 1),
        ]
        kandidat = [
            (pp, dd, qq, PP, DD, QQ, lg, "c" if (dd == 0 and DD == 0) else "n", co)
            for (dd, DD) in [(0, 1), (1, 0), (0, 0), (1, 1)]
            for (pp, qq, PP, QQ) in pola_inti
            for lg in [False, True]
            for co in opsi_outlier
        ]

    train_cache = {False: train}
    if True in opsi_outlier:
        train_cache[True] = redam_outlier_series(train)[0]

    baris = []
    total = len(kandidat)
    ref_max = float(y.max())

    for idx, (pp, dd, qq, PP, DD, QQ, lg, tr, co) in enumerate(kandidat):
        try:
            m_tr = fit_sarima(
                train_cache[co],
                (pp, dd, qq),
                (PP, DD, QQ, s_per),
                use_log=lg,
                trend=tr,
            )
            pred, _ = konversi_ramalan(m_tr.get_forecast(steps=n_uji), use_log=lg, ref_max=ref_max)
            pred.index = test.index
            if np.isfinite(pred.values).all():
                met = metrik(test, pred)
                if np.isfinite(met["MAPE (%)"]) and met["MAPE (%)"] < 500:
                    baris.append({
                        "Model": f"SARIMA({pp},{dd},{qq})({PP},{DD},{QQ})[{s_per}]",
                        "Skala": "Log (log1p)" if lg else "Asli",
                        "Outlier": "Diredam" if co else "Asli",
                        "MAPE Uji (%)": met["MAPE (%)"],
                        "RMSE Uji": met["RMSE"],
                        "AIC Latih": float(m_tr.aic),
                        "p": pp, "d": dd, "q": qq, "P": PP, "D": DD, "Q": QQ,
                        "use_log": lg, "trend": tr, "clean_outlier": co,
                    })
        except Exception:
            pass
        if progress_cb is not None and (idx % 4 == 0 or idx == total - 1):
            progress_cb((idx + 1) / total, f"Mengevaluasi {idx + 1}/{total} kandidat model...")

    if not baris:
        return pd.DataFrame(), None

    df_res = pd.DataFrame(baris).sort_values(["MAPE Uji (%)", "RMSE Uji", "AIC Latih"]).reset_index(drop=True)
    best = df_res.iloc[0].to_dict()
    return df_res, best


# ------------------------------------------------------------------ visualisasi plotly
def plot_garis(
    seri: dict,
    judul: str = "",
    ci=None,
    tinggi: int = 410,
    tandai_ekstrem: bool = False,
    zona_sorot: tuple | None = None,
    pita_mean: tuple | None = None,
):
    fig = go.Figure()

    if zona_sorot is not None:
        x0, x1, label_zona, warna_zona = zona_sorot
        x0_s = pd.Timestamp(x0).strftime("%Y-%m-%d")
        x1_s = pd.Timestamp(x1).strftime("%Y-%m-%d")
        fig.add_vrect(
            x0=x0_s, x1=x1_s,
            fillcolor=warna_zona,
            layer="below",
            line_width=0,
            annotation_text=label_zona,
            annotation_position="top left",
            annotation_font=dict(size=11, color="#475569", family="Plus Jakarta Sans"),
        )
        fig.add_vline(x=x0_s, line_dash="dot", line_color="#94A3B8", line_width=1.4)

    if pita_mean is not None:
        mu, sd = pita_mean
        fig.add_hrect(
            y0=mu - 2 * sd, y1=mu + 2 * sd,
            fillcolor="rgba(2, 132, 199, 0.08)",
            line_width=0,
            annotation_text="±2σ",
            annotation_position="top right",
            annotation_font=dict(size=10, color="#0284C7"),
        )
        fig.add_hline(y=mu, line_dash="dash", line_color="#0284C7", line_width=1.3,
                      annotation_text=f"Rata-rata: {mu:,.2f}", annotation_position="bottom right")

    for nama, (s, gaya) in seri.items():
        mode_plot = "lines+markers" if gaya.get("m") else "lines"
        fig.add_trace(go.Scatter(
            x=s.index,
            y=s.values,
            mode=mode_plot,
            name=nama,
            line=dict(
                color=gaya.get("c", "#0F766E"),
                dash=gaya.get("d", "solid"),
                width=gaya.get("w", 2.6),
                shape=gaya.get("shape", "linear"),
            ),
            marker=dict(size=6, color=gaya.get("c", "#0F766E"), line=dict(width=1.5, color="#FFFFFF")),
            fill=gaya.get("fill", None),
            fillcolor=gaya.get("fillcolor", None),
            hovertemplate="<b>%{x|%b %Y}</b><br>" + nama + ": %{y:,.2f}<extra></extra>",
        ))

    if tandai_ekstrem and seri:
        s_utama = next(iter(seri.values()))[0]
        idx_max, val_max = s_utama.idxmax(), s_utama.max()
        idx_min, val_min = s_utama.idxmin(), s_utama.min()
        fig.add_trace(go.Scatter(
            x=[idx_max], y=[val_max],
            mode="markers+text",
            name="Puncak Tertinggi",
            text=[f"▲ {val_max:,.0f}"],
            textposition="top center",
            textfont=dict(size=11, color="#047857", family="Plus Jakarta Sans"),
            marker=dict(size=10, color="#10B981", line=dict(width=2, color="#FFFFFF")),
            hovertemplate="<b>Puncak: %{x|%b %Y}</b><br>Nilai: %{y:,.2f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[idx_min], y=[val_min],
            mode="markers+text",
            name="Titik Terendah",
            text=[f"▼ {val_min:,.0f}"],
            textposition="bottom center",
            textfont=dict(size=11, color="#B45309", family="Plus Jakarta Sans"),
            marker=dict(size=10, color="#F59E0B", line=dict(width=2, color="#FFFFFF")),
            hovertemplate="<b>Terendah: %{x|%b %Y}</b><br>Nilai: %{y:,.2f}<extra></extra>",
        ))

    if ci is not None:
        fig.add_trace(go.Scatter(
            x=list(ci.index) + list(ci.index[::-1]),
            y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
            fill="toself",
            fillcolor="rgba(225, 29, 72, 0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Interval Kepercayaan 95%",
            hoverinfo="skip",
        ))

    fig.update_layout(
        title=dict(text=judul, font=dict(size=15, color="#0F172A", family="Plus Jakarta Sans")) if judul else None,
        template="plotly_white",
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0F172A", font_color="#F8FAFC", font_family="Plus Jakarta Sans", bordercolor="#334155"),
        height=tinggi,
        margin=dict(l=12, r=12, t=42 if judul else 18, b=16),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            bgcolor="rgba(255,255,255,0.85)", font=dict(size=12, color="#334155"),
        ),
        xaxis=dict(
            showgrid=True, gridcolor="#F1F5F9", zeroline=False,
            showspikes=True, spikecolor="#CBD5E1", spikethickness=1, spikedash="dot",
        ),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_musiman_bulanan(y: pd.Series):
    df_m = pd.DataFrame({"bulan": y.index.month, "nilai": y.values})
    avg_m = df_m.groupby("bulan")["nilai"].mean()
    labels = [NAMA_BULAN_ID[m] for m in avg_m.index]
    vals = avg_m.values
    norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
    colors = [
        f"rgba({int(20 - 5 * n)}, {int(184 - 66 * n)}, {int(166 - 56 * n)}, 0.88)"
        for n in norm
    ]
    fig = go.Figure(go.Bar(
        x=labels,
        y=vals,
        marker=dict(color=colors, line=dict(color="#0F766E", width=1)),
        text=[f"{v:,.0f}" for v in vals],
        textposition="outside",
        textfont=dict(size=10, color="#334155"),
        hovertemplate="<b>Bulan %{x}</b><br>Rata-rata: %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        template="plotly_white",
        height=340,
        margin=dict(l=12, r=12, t=26, b=16),
        xaxis=dict(showgrid=False, title=None),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", title="Rata-rata Nilai", rangemode="tozero"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_acf(nilai, batas, judul=""):
    lag = np.arange(len(nilai))
    warna = ["#94A3B8" if i == 0 else ("#E11D48" if abs(v) > batas else "#0D9488") for i, v in enumerate(nilai)]
    fig = go.Figure()
    fig.add_hrect(
        y0=-batas, y1=batas,
        fillcolor="rgba(14, 165, 233, 0.09)",
        line_width=0,
    )
    fig.add_trace(go.Bar(
        x=lag,
        y=nilai,
        name=judul or "Korelasi",
        marker_color=warna,
        width=0.22,
        hovertemplate="Lag %{x}<br>Korelasi: %{y:.4f}<extra></extra>",
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=lag,
        y=nilai,
        mode="markers",
        marker=dict(size=7, color=warna, line=dict(width=1.5, color="#FFFFFF")),
        hoverinfo="skip",
        showlegend=False,
    ))
    fig.add_hline(y=batas, line_dash="dash", line_color="#0284C7", line_width=1.4,
                  annotation_text="+1.96/√n", annotation_position="top right")
    fig.add_hline(y=-batas, line_dash="dash", line_color="#0284C7", line_width=1.4,
                  annotation_text="-1.96/√n", annotation_position="bottom right")
    fig.add_hline(y=0, line_color="#CBD5E1", line_width=1)
    fig.update_layout(
        title=dict(text=judul, font=dict(size=14, color="#0F172A", family="Plus Jakarta Sans")) if judul else None,
        template="plotly_white",
        height=340,
        margin=dict(l=12, r=12, t=32 if judul else 18, b=16),
        xaxis_title="Lag",
        yaxis_title="Korelasi",
        xaxis=dict(showgrid=False, dtick=2),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", range=[-1.08, 1.08]),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_distribusi_residual(res: pd.Series):
    fig = go.Figure(go.Histogram(
        x=res.values,
        nbinsx=min(20, max(8, len(res) // 4)),
        marker=dict(color="rgba(99, 102, 241, 0.78)", line=dict(color="#4338CA", width=1)),
        hovertemplate="Rentang: %{x}<br>Frekuensi: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#E11D48", line_width=1.5,
                  annotation_text="Nol", annotation_position="top right")
    fig.update_layout(
        template="plotly_white",
        height=310,
        margin=dict(l=12, r=12, t=22, b=16),
        xaxis_title="Nilai Residual",
        yaxis_title="Frekuensi",
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def uji_adf(x):
    x = pd.Series(x).dropna()
    if len(x) < 10:
        return None
    h = adfuller(x, autolag="AIC")
    return {
        "Statistik ADF": h[0],
        "p-value": h[1],
        "Kesimpulan": "✅ Stasioner (p < 0,05)" if h[1] < 0.05 else "⏳ Belum stasioner (p ≥ 0,05)"
    }


def diff_data(y, d, D, s):
    z = y.copy()
    for _ in range(D):
        z = z.diff(s)
    for _ in range(d):
        z = z.diff()
    return z.dropna()


# ------------------------------------------------------------------ state manajemen
if "uploaded_bytes" not in st.session_state:
    st.session_state["uploaded_bytes"] = None
if "uploaded_name" not in st.session_state:
    st.session_state["uploaded_name"] = None

defaults_sarima = {
    "sarima_s": 12,
    "sarima_p": 1,
    "sarima_d": 0,
    "sarima_q": 0,
    "sarima_P": 0,
    "sarima_D": 1,
    "sarima_Q": 0,
    "sarima_log": False,
    "sarima_trend": "n",
    "sarima_clean_outlier": False,
}
for k_def, v_def in defaults_sarima.items():
    if k_def not in st.session_state:
        st.session_state[k_def] = v_def


def set_parameter_sarima(pp: int, dd: int, qq: int, PP: int, DD: int, QQ: int, lg: bool, tr: str, co: bool):
    st.session_state["sarima_p"] = int(pp)
    st.session_state["sarima_d"] = int(dd)
    st.session_state["sarima_q"] = int(qq)
    st.session_state["sarima_P"] = int(PP)
    st.session_state["sarima_D"] = int(DD)
    st.session_state["sarima_Q"] = int(QQ)
    st.session_state["sarima_log"] = bool(lg)
    st.session_state["sarima_trend"] = str(tr)
    st.session_state["sarima_clean_outlier"] = bool(co)
    st.session_state["retrain_now"] = True
    st.session_state["just_applied_grid"] = True


if st.session_state.pop("just_applied_grid", None):
    st.toast("Model optimal berhasil diterapkan dan dilatih ulang!", icon="⚡")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <p class="sidebar-brand-title">📈 SARIMA Studio</p>
        <p class="sidebar-brand-sub">Seasonal Time Series Analytics</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📂 1. Dataset & Pemetaan Kolom", expanded=True):
        df_raw = None
        nama_sumber = ""

        up_side = st.file_uploader(
            "Unggah CSV / Excel (.csv, .xlsx, .xls)",
            type=["csv", "xlsx", "xls"],
            key="sidebar_uploader",
            help="Pilih atau seret file CSV / Excel dari komputer Anda.",
        )
        if up_side is not None:
            st.session_state["uploaded_bytes"] = up_side.getvalue()
            st.session_state["uploaded_name"] = up_side.name

        if st.session_state["uploaded_bytes"] is not None:
            nama_sumber = st.session_state["uploaded_name"]
            st.success(f"📄 Aktif: **{nama_sumber}**")
            if st.button("🗑️ Hapus / Ganti File", use_container_width=True):
                st.session_state["uploaded_bytes"] = None
                st.session_state["uploaded_name"] = None
                st.session_state.pop("hasil", None)
                st.session_state.pop("grid", None)
                st.session_state.pop("auto_tuned_key", None)
                st.rerun()

            sheets = daftar_sheet_bytes(st.session_state["uploaded_bytes"], nama_sumber)
            selected_sheet = 0
            sep_csv = "Otomatis"
            if len(sheets) > 1:
                selected_sheet = st.selectbox("Pilih Sheet Excel:", sheets, index=0)
            elif nama_sumber.lower().endswith(".csv"):
                sep_csv = st.selectbox("Pemisah kolom CSV:", ["Otomatis", "Koma (,)", "Titik koma (;)", "Tab (\\t)"])
            try:
                df_raw = baca_file_bytes(
                    st.session_state["uploaded_bytes"],
                    nama_sumber,
                    sheet_name=selected_sheet,
                    sep_csv=sep_csv,
                )
            except Exception as e:
                st.error(f"Gagal membaca file: {e}")
                st.stop()

        if df_raw is not None:
            kolom = list(df_raw.columns)
            default_mode_idx = 0
            if len(kolom) == 2 or any("tgl" in k.lower() or "date" in k.lower() or "tanggal" in k.lower() for k in kolom):
                if not any("tahun" in k.lower() or "year" in k.lower() for k in kolom):
                    default_mode_idx = 1

            kandidat_nilai = [
                i for i, k in enumerate(kolom)
                if any(w in k.lower() for w in ("jumlah", "penumpang", "nilai", "value", "total", "volume", "aktual"))
                and "%" not in k and "perubahan" not in k.lower()
            ]
            idx_val = kandidat_nilai[0] if kandidat_nilai else len(kolom) - 1

            mode = st.radio("Format kolom waktu:", ["Kolom Tahun + Bulan", "Satu kolom tanggal"], index=default_mode_idx)
            kol_tahun = kol_bulan = kol_tanggal = None
            if mode == "Kolom Tahun + Bulan":
                idx_thn = next((i for i, k in enumerate(kolom) if "tahun" in k.lower() or "year" in k.lower()), 0)
                idx_bln = next((i for i, k in enumerate(kolom) if "bulan" in k.lower() or "month" in k.lower()), min(1, len(kolom) - 1))
                kol_tahun = st.selectbox("Kolom Tahun:", kolom, index=idx_thn)
                kol_bulan = st.selectbox("Kolom Bulan:", kolom, index=idx_bln)
                kol_nilai = st.selectbox("Kolom Nilai:", kolom, index=idx_val)
            else:
                idx_tgl = next((i for i, k in enumerate(kolom) if any(w in k.lower() for w in ("tgl", "tanggal", "date", "periode"))), 0)
                kol_tanggal = st.selectbox("Kolom Tanggal:", kolom, index=idx_tgl)
                kol_nilai = st.selectbox("Kolom Nilai:", kolom, index=idx_val)

# ------------------------------------------------------------------ area utama saat belum ada file
if df_raw is None:
    st.markdown("""
    <div class="hero-card">
        <div class="hero-badge">✨ TIME SERIES FORECASTING · BOX-JENKINS</div>
        <h1 class="hero-title">SARIMA Forecasting Studio</h1>
        <p class="hero-sub">
            Platform interaktif untuk eksplorasi deret waktu, uji stasioneritas ADF, identifikasi orde ACF/PACF,
            optimasi otomatis model musiman (target MAPE &lt; 10%), hingga proyeksi masa depan siap unduh.
        </p>
        <div class="hero-chips">
            <span class="hero-chip">📄 Mendukung <b>CSV &amp; Excel</b></span>
            <span class="hero-chip">🎯 <b>Auto-Tuning</b> MAPE &lt; 10%</span>
            <span class="hero-chip">📊 <b>Visualisasi Interaktif</b> Plotly</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_up, col_guide = st.columns([1.25, 1], gap="large")
    with col_up:
        with st.container(border=True):
            render_section_header("📤", "Mulai dengan Mengunggah Dataset", "Seret file CSV atau Excel Anda ke area di bawah, atau coba dengan data contoh.")
            up_main = st.file_uploader(
                "Pilih file dataset (.csv, .xlsx, .xls)",
                type=["csv", "xlsx", "xls"],
                key="main_uploader",
            )
            if up_main is not None:
                st.session_state["uploaded_bytes"] = up_main.getvalue()
                st.session_state["uploaded_name"] = up_main.name
                st.rerun()

            if os.path.exists("data_contoh.xlsx"):
                st.markdown("<div style='margin-top:0.5rem'></div>", unsafe_allow_html=True)
                if st.button("✨ Gunakan Data Contoh (data_contoh.xlsx)", type="primary", use_container_width=True):
                    with open("data_contoh.xlsx", "rb") as f:
                        st.session_state["uploaded_bytes"] = f.read()
                    st.session_state["uploaded_name"] = "data_contoh.xlsx"
                    st.rerun()

    with col_guide:
        with st.container(border=True):
            render_section_header("🧭", "Format Data yang Didukung", "Deteksi header otomatis untuk tabel vertikal maupun horizontal.")
            st.markdown("""
            <div style="display:flex; flex-direction:column; gap:0.65rem; font-size:0.86rem; color:#334155;">
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.75rem;">
                    <b>1. Kolom Tahun + Bulan</b><br>
                    <span style="color:#64748B;">Misal: kolom <code>Tahun</code>, <code>Bulan</code> (Januari/1), dan <code>Jumlah</code>.</span>
                </div>
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.75rem;">
                    <b>2. Satu Kolom Tanggal</b><br>
                    <span style="color:#64748B;">Misal: kolom <code>Tanggal</code> (2022-01-01) dan <code>Nilai</code>.</span>
                </div>
                <div style="background:#F0FDFA; border:1px solid #CCFBF1; border-radius:10px; padding:0.75rem; color:#0F766E;">
                    <b>Syarat Minimal:</b> Minimal <b>30 periode bulanan</b> valid untuk pemodelan SARIMA musiman.
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:0.75rem'></div>", unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns(3, gap="medium")
    sc1.markdown("""
    <div class="step-card">
        <div class="step-num" style="background:linear-gradient(135deg,#0F766E,#14B8A6);">1</div>
        <div class="step-title">Eksplorasi &amp; Pola Musiman</div>
        <p class="step-desc">Pantau tren historis, titik puncak/terendah, serta rata-rata musiman tiap bulan secara otomatis.</p>
    </div>
    """, unsafe_allow_html=True)
    sc2.markdown("""
    <div class="step-card">
        <div class="step-num" style="background:linear-gradient(135deg,#0284C7,#38BDF8);">2</div>
        <div class="step-title">Diagnostik Box-Jenkins</div>
        <p class="step-desc">Uji stasioneritas ADF pada beberapa tingkat differencing dan baca plot ACF/PACF berbatas keyakinan.</p>
    </div>
    """, unsafe_allow_html=True)
    sc3.markdown("""
    <div class="step-card">
        <div class="step-num" style="background:linear-gradient(135deg,#4338CA,#6366F1);">3</div>
        <div class="step-title">Auto-Tuning MAPE &lt; 10%</div>
        <p class="step-desc">Temukan orde terbaik otomatis (termasuk skala log &amp; peredam anomali), validasi residual, lalu unduh Excel.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ------------------------------------------------------------------ susun deret & auto-optimasi awal
try:
    y = susun_deret(df_raw, kol_tahun, kol_bulan, kol_nilai, kol_tanggal, mode)
except Exception as e:
    st.error(f"Gagal menyusun deret waktu dari kolom yang dipilih: {e}")
    st.stop()

if len(y) < 30:
    st.error(f"Data hanya terbaca {len(y)} periode yang valid (minimal 30 bulan diperlukan untuk SARIMA musiman). Periksa kembali pemetaan kolom Tahun/Bulan/Tanggal di sidebar.")
    st.stop()
if y.isna().any():
    st.warning(f"Ditemukan {int(y.isna().sum())} bulan kosong; otomatis diisi dengan interpolasi linear.")
    y = y.interpolate()

max_uji = max(6, min(18, len(y) // 3))
if "sarima_n_uji" not in st.session_state:
    st.session_state["sarima_n_uji"] = min(12, max_uji)
else:
    st.session_state["sarima_n_uji"] = min(max_uji, max(3, int(st.session_state["sarima_n_uji"])))

auto_key = (nama_sumber, len(y), kol_tahun, kol_bulan, kol_nilai, kol_tanggal)
if st.session_state.get("auto_tuned_key") != auto_key:
    with st.spinner("Mencari konfigurasi SARIMA optimal (target MAPE < 10%)..."):
        df_auto, best_auto = cari_model_terbaik(
            y,
            n_uji=int(st.session_state["sarima_n_uji"]),
            s_per=int(st.session_state["sarima_s"]),
            mode_lengkap=False,
        )
        st.session_state["auto_tuned_key"] = auto_key
        if best_auto is not None:
            st.session_state["grid"] = df_auto
            st.session_state["sarima_p"] = int(best_auto["p"])
            st.session_state["sarima_d"] = int(best_auto["d"])
            st.session_state["sarima_q"] = int(best_auto["q"])
            st.session_state["sarima_P"] = int(best_auto["P"])
            st.session_state["sarima_D"] = int(best_auto["D"])
            st.session_state["sarima_Q"] = int(best_auto["Q"])
            st.session_state["sarima_log"] = bool(best_auto["use_log"])
            st.session_state["sarima_trend"] = str(best_auto["trend"])
            st.session_state["sarima_clean_outlier"] = bool(best_auto["clean_outlier"])
            st.session_state["hasil"] = latih_dan_evaluasi(
                y,
                (int(best_auto["p"]), int(best_auto["d"]), int(best_auto["q"])),
                (int(best_auto["P"]), int(best_auto["D"]), int(best_auto["Q"]), int(st.session_state["sarima_s"])),
                int(st.session_state["sarima_n_uji"]),
                nama_sumber,
                use_log=bool(best_auto["use_log"]),
                trend=str(best_auto["trend"]),
                clean_outlier=bool(best_auto["clean_outlier"]),
            )

with st.sidebar:
    with st.expander("⚙️ 2. Orde & Stabilisasi Model", expanded=True):
        s_per = st.number_input("Periode musiman (s)", 2, 24, key="sarima_s")
        st.caption("**Orde Non-Musiman (p, d, q)**")
        c1, c2, c3 = st.columns(3)
        p = c1.number_input("p (AR)", 0, 5, key="sarima_p")
        d = c2.number_input("d (Diff)", 0, 2, key="sarima_d")
        q = c3.number_input("q (MA)", 0, 5, key="sarima_q")

        st.caption("**Orde Musiman (P, D, Q)**")
        c4, c5, c6 = st.columns(3)
        P = c4.number_input("P (SAR)", 0, 3, key="sarima_P")
        D = c5.number_input("D (SDiff)", 0, 2, key="sarima_D")
        Q = c6.number_input("Q (SMA)", 0, 3, key="sarima_Q")

        use_log = st.checkbox("Transformasi Log (log1p)", key="sarima_log", help="Menstabilkan varians dan pola musiman multiplikatif.")
        clean_outlier = st.checkbox("Redam outlier ekstrem data latih", key="sarima_clean_outlier", help="Meredam lonjakan/anjlok ekstrem (mis. pandemi) hanya pada data latih memakai log-IQR.")
        trend = st.selectbox(
            "Komponen Trend:",
            ["n", "c", "t"],
            format_func=lambda x: {"n": "Tanpa Trend (n)", "c": "Konstan (c)", "t": "Linear (t)"}[x],
            key="sarima_trend",
        )

        badge_log = " · LOG" if use_log else ""
        st.markdown(
            f'<div class="sidebar-order-badge">SARIMA({p},{d},{q})({P},{D},{Q})[{s_per}]{badge_log}</div>',
            unsafe_allow_html=True,
        )

    with st.expander("🎯 3. Evaluasi & Horizon Ramalan", expanded=True):
        n_uji = st.slider(
            "Data uji (bulan terakhir)", 3, max_uji, key="sarima_n_uji",
            help="Bulan-bulan terakhir disisihkan untuk menguji akurasi model."
        )
        n_ramal = st.slider("Horizon peramalan (bulan)", 1, 36, 12)


# ------------------------------------------------------------------ hero header
nama_aman = html.escape(str(nama_sumber))
st.markdown(f"""
<div class="hero-card">
    <div class="hero-badge">📈 TIME SERIES FORECASTING · BOX-JENKINS</div>
    <h1 class="hero-title">SARIMA Forecasting Studio</h1>
    <div class="hero-chips">
        <span class="hero-chip">📄 Dataset: <b>{nama_aman}</b></span>
        <span class="hero-chip">🗓️ Periode: <b>{y.index.min():%b %Y} – {y.index.max():%b %Y}</b> ({len(y)} bln)</span>
        <span class="hero-chip">⚙️ Model: <b class="hero-chip-mono">SARIMA({p},{d},{q})({P},{D},{Q})[{s_per}]{" · log1p" if use_log else ""}</b></span>
    </div>
</div>
""", unsafe_allow_html=True)

if len(y) >= 24 and np.allclose(y.iloc[-12:].values, y.iloc[-24:-12].values):
    st.info(
        "ℹ️ **Catatan Pola Data:** 12 bulan terakhir memiliki nilai yang sama persis dengan 12 bulan sebelumnya. "
        "Sistem otomatis memilih model musiman yang menghindari *over-differencing* agar prediksi tetap akurat."
    )

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. Eksplorasi Data",
    "📉 2. Uji Stasioneritas",
    "🔍 3. Identifikasi ACF & PACF",
    "⚙️ 4. Model & Evaluasi",
    "🚀 5. Hasil Peramalan",
])

# ------------------------------------------------------------------ tab 1
with tab1:
    perubahan_total = ((y.iloc[-1] - y.iloc[0]) / y.iloc[0] * 100) if y.iloc[0] != 0 else np.nan
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi_card(
            "Total Observasi", f"{len(y)} Bulan",
            f"{y.index.min():%b %Y} – {y.index.max():%b %Y}",
            "🗓️", "indigo"
        ), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card(
            "Rata-Rata Bulanan", fmt(y.mean(), 0),
            f"Std. Deviasi: {fmt(y.std(), 0)}",
            "📊", "teal"
        ), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card(
            "Nilai Minimum", fmt(y.min(), 0),
            f"Terjadi pada {y.idxmin():%b %Y}",
            "🔻", "amber"
        ), unsafe_allow_html=True)
    with k4:
        tren_lbl = f"Tren awal→akhir: {perubahan_total:+.1f}%" if not np.isnan(perubahan_total) else f"Puncak: {y.idxmax():%b %Y}"
        st.markdown(render_kpi_card(
            "Nilai Maksimum", fmt(y.max(), 0),
            f"{y.idxmax():%b %Y} · {tren_lbl}",
            "🔺", "emerald"
        ), unsafe_allow_html=True)

    st.markdown("<div style='margin-top:0.85rem'></div>", unsafe_allow_html=True)

    col_chart_main, col_chart_season = st.columns([1.65, 1], gap="medium")
    with col_chart_main:
        with st.container(border=True):
            render_section_header("📈", f"Tren Historis Data — {nama_sumber}", "Menampilkan pergerakan deret waktu beserta titik puncak & terendah.")
            st.plotly_chart(
                plot_garis(
                    {"Data Aktual": (y, {"c": "#0F766E", "w": 2.8, "fill": "tozeroy", "fillcolor": "rgba(15, 118, 110, 0.09)"})},
                    "",
                    tinggi=360,
                    tandai_ekstrem=True,
                ),
                use_container_width=True,
            )

    with col_chart_season:
        with st.container(border=True):
            render_section_header("🌦️", "Profil Musiman per Bulan", "Rata-rata historis per bulan untuk mendeteksi pola musiman.")
            st.plotly_chart(plot_musiman_bulanan(y), use_container_width=True)

    col_tb1, col_tb2 = st.columns(2, gap="medium")
    with col_tb1:
        with st.container(border=True):
            render_section_header("📋", "Rincian Deret Waktu Terproses", f"{len(y)} periode bulanan terurut kronologis.")
            tb = y.reset_index()
            tb.columns = ["Periode", "Nilai"]
            tb["Tahun"] = tb["Periode"].dt.year
            tb["Bulan"] = tb["Periode"].dt.strftime("%B")
            tb["Periode"] = tb["Periode"].dt.strftime("%b %Y")
            tb = tb[["Periode", "Tahun", "Bulan", "Nilai"]]
            st.dataframe(
                tb.style.format({"Nilai": "{:,.2f}"}),
                use_container_width=True,
                hide_index=True,
                height=300,
            )
    with col_tb2:
        with st.container(border=True):
            render_section_header("🗂️", "Pratinjau Data Mentah", f"Menampilkan 20 baris pertama dari {len(df_raw)} baris × {len(df_raw.columns)} kolom.")
            st.dataframe(df_raw.head(20), use_container_width=True, hide_index=True, height=300)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.markdown("""
    <div class="info-banner">
        <div style="font-size:1.25rem;line-height:1;">🧪</div>
        <div>
            <b>Uji Augmented Dickey-Fuller (ADF):</b> Menguji hipotesis nol (H₀) bahwa data tidak stasioner.
            Jika <b>p-value &lt; 0,05</b>, maka data dinyatakan <b>stasioner</b> dan siap digunakan untuk identifikasi ACF/PACF.
        </div>
    </div>
    """, unsafe_allow_html=True)

    varian = {
        "Data asli (d=0, D=0)": y,
        "Differencing biasa (d=1)": diff_data(y, 1, 0, s_per),
        f"Differencing musiman (D=1, s={s_per})": diff_data(y, 0, 1, s_per),
        "Differencing musiman + biasa (d=1, D=1)": diff_data(y, 1, 1, s_per),
        f"Sesuai pengaturan sidebar (d={d}, D={D})": diff_data(y, d, D, s_per),
    }
    baris = []
    for nm, z in varian.items():
        r = uji_adf(z)
        if r:
            baris.append({"Transformasi Data": nm, "Jumlah Data (n)": len(z), **r})

    adf_asli = uji_adf(y)
    adf_aktif = uji_adf(varian[f"Sesuai pengaturan sidebar (d={d}, D={D})"])
    s1, s2 = st.columns(2, gap="medium")
    if adf_asli:
        with s1:
            st_ok = adf_asli["p-value"] < 0.05
            st.markdown(render_kpi_card(
                "Status Data Asli (d=0, D=0)",
                f"p = {adf_asli['p-value']:.4f}",
                "Stasioner" if st_ok else "Belum Stasioner — butuh differencing",
                "✅" if st_ok else "⏳",
                "emerald" if st_ok else "amber",
            ), unsafe_allow_html=True)
    if adf_aktif:
        with s2:
            st_ok2 = adf_aktif["p-value"] < 0.05
            st.markdown(render_kpi_card(
                f"Status Konfigurasi Aktif (d={d}, D={D})",
                f"p = {adf_aktif['p-value']:.4f}",
                "Stasioner — siap dimodelkan" if st_ok2 else "Belum Stasioner — coba ubah d / D",
                "🎯" if st_ok2 else "⚠️",
                "emerald" if st_ok2 else "rose",
            ), unsafe_allow_html=True)

    st.markdown("<div style='margin-top:0.85rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_section_header("📋", "Perbandingan Uji ADF Antar Transformasi", "Membandingkan tingkat kestasioneran sebelum dan sesudah differencing.")
        st.dataframe(
            pd.DataFrame(baris).style.format({"Statistik ADF": "{:.4f}", "p-value": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

    with st.container(border=True):
        render_section_header("📉", "Visualisasi Deret Hasil Transformasi", "Garis putus-putus menandakan rata-rata deret dan pita biru menunjukkan rentang ±2 standar deviasi.")
        pilih = st.selectbox("Pilih transformasi data untuk divisualisasikan:", list(varian.keys()), index=len(varian) - 1)
        s_pilih = varian[pilih]
        st.plotly_chart(
            plot_garis(
                {pilih: (s_pilih, {"c": "#0284C7", "w": 2.4})},
                "",
                tinggi=360,
                pita_mean=(float(s_pilih.mean()), float(s_pilih.std())),
            ),
            use_container_width=True,
        )

# ------------------------------------------------------------------ tab 3
with tab3:
    z = diff_data(y, d, D, s_per)
    st.markdown(f"""
    <div class="info-banner">
        <div style="font-size:1.25rem;line-height:1;">🔍</div>
        <div>
            Plot <b>ACF</b> dan <b>PACF</b> dihitung dari data setelah differencing <b>(d={d}, D={D}, s={s_per})</b>
            dengan jumlah sampel efektif <b>n = {len(z)}</b>. Titik/batang berwarna <b>merah</b> menandakan lag yang signifikan keluar dari pita ±1,96/√n.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if len(z) < 12:
        st.warning("Data setelah differencing terlalu sedikit untuk menghitung ACF/PACF.")
    else:
        nl = int(min(24, len(z) // 2 - 1))
        batas = 1.96 / np.sqrt(len(z))
        col_acf, col_pacf = st.columns(2, gap="medium")
        with col_acf:
            with st.container(border=True):
                render_section_header("📊", "Autocorrelation Function (ACF)", "Membantu mengidentifikasi orde Moving Average (q dan Q).")
                st.plotly_chart(plot_acf(acf(z, nlags=nl), batas), use_container_width=True)
        with col_pacf:
            with st.container(border=True):
                render_section_header("📊", "Partial Autocorrelation (PACF)", "Membantu mengidentifikasi orde Autoregressive (p dan P).")
                st.plotly_chart(plot_acf(pacf(z, nlags=nl, method="ywm"), batas), use_container_width=True)

        with st.container(border=True):
            render_section_header("📘", "Panduan Singkat Identifikasi Orde Box-Jenkins", "Gunakan pola cut-off pada lag signifikan di atas sebagai acuan parameter sidebar.")
            g1, g2 = st.columns(2, gap="medium")
            g1.markdown("""
            <div class="guide-card">
                <h4>🔹 Orde Non-Musiman (p, q)</h4>
                <p>Amati lag awal (<b>1 – 3</b>) yang menembus pita keyakinan biru.<br>
                • <b>PACF</b> yang terputus di lag awal → kandidat orde <b>p (AR)</b>.<br>
                • <b>ACF</b> yang terputus di lag awal → kandidat orde <b>q (MA)</b>.</p>
            </div>
            """, unsafe_allow_html=True)
            g2.markdown(f"""
            <div class="guide-card">
                <h4>🔸 Orde Musiman (P, Q) — s = {s_per}</h4>
                <p>Amati kelipatan lag musiman (<b>{s_per}, {2 * s_per}</b>) yang keluar dari batas.<br>
                • <b>PACF</b> signifikan pada kelipatan {s_per} → kandidat orde <b>P (SAR)</b>.<br>
                • <b>ACF</b> signifikan pada kelipatan {s_per} → kandidat orde <b>Q (SMA)</b>.</p>
            </div>
            """, unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 4
with tab4:
    order, sorder = (p, d, q), (P, D, Q, s_per)

    with st.container(border=True):
        col_title, col_btn1, col_btn2 = st.columns([2.4, 1.1, 1.3], vertical_alignment="center")
        with col_title:
            render_section_header(
                "⚙️",
                f"Estimasi & Evaluasi Model SARIMA{order}{sorder[:3]}[{s_per}]",
                f"Validasi out-of-sample menggunakan {n_uji} bulan terakhir · Skala: {'Log (log1p)' if use_log else 'Asli'}.",
            )
        with col_btn1:
            jalankan = st.button("▶️ Latih Model", type="secondary", use_container_width=True)
        with col_btn2:
            auto_opt = st.button("🎯 Optimasi MAPE < 10%", type="primary", use_container_width=True)

    if auto_opt:
        bar = st.progress(0.0, text="Mencari kombinasi SARIMA dengan MAPE data uji terendah...")
        df_opt, best_opt = cari_model_terbaik(
            y,
            n_uji=n_uji,
            s_per=s_per,
            mode_lengkap=True,
            progress_cb=lambda frac, txt: bar.progress(frac, text=txt),
        )
        bar.empty()
        if best_opt is not None:
            st.session_state["grid"] = df_opt
            set_parameter_sarima(
                best_opt["p"], best_opt["d"], best_opt["q"],
                best_opt["P"], best_opt["D"], best_opt["Q"],
                best_opt["use_log"], best_opt["trend"], best_opt["clean_outlier"],
            )
            st.rerun()
        else:
            st.error("Tidak ditemukan kandidat model yang konvergen untuk dataset ini.")

    with st.expander("🔎 Pencarian Orde Terbaik (Grid Search Out-of-Sample MAPE & AIC)", expanded=False):
        st.caption("Menguji kombinasi p,q ∈ {0,1,2}, d,D ∈ {0,1}, P,Q ∈ {0,1}, serta skala Asli vs Log (log1p) lalu mengurutkannya berdasarkan MAPE data uji terkecil.")
        if st.button("🚀 Jalankan Pencarian Lengkap"):
            bar = st.progress(0.0, text="Mengevaluasi kandidat model SARIMA...")
            df_grid, _ = cari_model_terbaik(
                y,
                n_uji=n_uji,
                s_per=s_per,
                mode_lengkap=True,
                progress_cb=lambda frac, txt: bar.progress(frac, text=txt),
            )
            bar.empty()
            if not df_grid.empty:
                st.session_state["grid"] = df_grid

        if "grid" in st.session_state and not st.session_state["grid"].empty:
            grid_df = st.session_state["grid"]
            top1 = grid_df.iloc[0]
            cg1, cg2 = st.columns([2.5, 1.2], vertical_alignment="center")
            with cg1:
                st.success(
                    f"🏆 Terbaik: **{top1['Model']}** ({top1['Skala']}, Outlier: {top1['Outlier']}) · "
                    f"**MAPE Uji = {top1['MAPE Uji (%)']:.2f}%** · AIC = {top1['AIC Latih']:.2f}"
                )
            with cg2:
                st.button(
                    "⚡ Terapkan Model Terbaik",
                    type="primary",
                    use_container_width=True,
                    on_click=set_parameter_sarima,
                    args=(
                        int(top1["p"]), int(top1["d"]), int(top1["q"]),
                        int(top1["P"]), int(top1["D"]), int(top1["Q"]),
                        bool(top1["use_log"]), str(top1["trend"]), bool(top1["clean_outlier"]),
                    ),
                )
            tampil_cols = ["Model", "Skala", "Outlier", "MAPE Uji (%)", "RMSE Uji", "AIC Latih"]
            grid_view = grid_df[tampil_cols].head(12).copy()
            grid_view["Target (<10%)"] = np.where(grid_view["MAPE Uji (%)"] < 10, "✅ Tercapai", "⚠️ ≥10%")
            st.dataframe(
                grid_view.style.format({"MAPE Uji (%)": "{:.2f}%", "RMSE Uji": "{:,.0f}", "AIC Latih": "{:.2f}"}),
                use_container_width=True,
                hide_index=True,
            )

    retrain_flag = st.session_state.pop("retrain_now", False)
    if jalankan or retrain_flag:
        try:
            with st.spinner("Sedang melatih & mengevaluasi model SARIMA..."):
                st.session_state["hasil"] = latih_dan_evaluasi(
                    y, order, sorder, n_uji, nama_sumber,
                    use_log=use_log, trend=trend, clean_outlier=clean_outlier,
                )
        except Exception as ex:
            st.error(f"Model gagal dilatih: {ex}. Coba kurangi orde atau ubah d/D.")

    h = st.session_state.get("hasil")
    param_cocok = (
        h
        and h["order"] == order
        and h["sorder"] == sorder
        and h.get("nama_sumber") == nama_sumber
        and h.get("use_log", False) == use_log
        and h.get("trend", "n") == trend
        and h.get("clean_outlier", False) == clean_outlier
        and len(h.get("test", [])) == n_uji
    )
    if param_cocok:
        m_te = metrik(h["test"], h["pred_uji"])
        tr_idx = h["fitted"].index
        m_tr = metrik(h["train"].loc[tr_idx], h["fitted"])
        mape_lbl, mape_accent = kategori_mape(m_te["MAPE (%)"])

        if h.get("n_outliers", 0) > 0:
            st.info(f"🛡️ **Stabilisasi Data Latih Aktif:** {h['n_outliers']} titik anomali ekstrem pada data latih diredam menggunakan batas log-IQR (data uji tetap asli).")

        if m_te["MAPE (%)"] >= 10:
            st.warning(
                f"⚠️ **MAPE Data Uji saat ini {m_te['MAPE (%)']:.2f}% (≥ 10%).** "
                "Biasanya disebabkan *over-differencing* (`d=1` & `D=1` sekaligus), skala non-log pada data musiman multiplikatif, atau anomali historis. "
                "Klik tombol **🎯 Optimasi MAPE < 10%** di kanan atas untuk mencari kombinasi orde terbaik secara otomatis."
            )

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(render_kpi_card(
                "MAE (Data Uji)", fmt(m_te["MAE"], 0),
                f"{n_uji} bulan terakhir", "📏", "sky"
            ), unsafe_allow_html=True)
        with mc2:
            st.markdown(render_kpi_card(
                "RMSE (Data Uji)", fmt(m_te["RMSE"], 0),
                "Akar rata-rata galat kuadrat", "📐", "indigo"
            ), unsafe_allow_html=True)
        with mc3:
            st.markdown(render_kpi_card(
                "MAPE (Data Uji)", f"{m_te['MAPE (%)']:.2f}%",
                mape_lbl, "🎯", mape_accent
            ), unsafe_allow_html=True)
        with mc4:
            st.markdown(render_kpi_card(
                "MAPE (Data Latih)", f"{m_tr['MAPE (%)']:.2f}%",
                "Akurasi In-Sample", "🧠", "teal"
            ), unsafe_allow_html=True)

        st.markdown("<div style='margin-top:0.85rem'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            render_section_header("📊", "Perbandingan Aktual vs Fitted vs Prediksi Data Uji", "Area berbayang merah muda menunjukkan periode pengujian (out-of-sample).")
            st.plotly_chart(
                plot_garis(
                    {
                        "Data Aktual": (pd.concat([h["train"], h["test"]]), {"c": "#0F172A", "w": 2.4}),
                        "Fitted (Data Latih)": (h["fitted"], {"c": "#0D9488", "d": "dot", "w": 2.2}),
                        "Prediksi (Data Uji)": (h["pred_uji"], {"c": "#E11D48", "d": "dash", "m": True, "w": 2.6}),
                    },
                    "",
                    tinggi=400,
                    zona_sorot=(h["test"].index.min(), h["test"].index.max(), "Zona Data Uji", "rgba(225, 29, 72, 0.06)"),
                ),
                use_container_width=True,
            )

        mf = h["m_full"]
        col_tbl1, col_tbl2 = st.columns(2, gap="medium")
        with col_tbl1:
            with st.container(border=True):
                render_section_header("🧮", "Ringkasan Metrik & Estimasi Parameter", "Evaluasi galat dan signifikansi koefisien (Full Data).")
                t = pd.DataFrame({
                    "Data Latih (In-Sample)": m_tr,
                    f"Data Uji ({n_uji} Bulan Terakhir)": m_te
                }).T
                st.dataframe(
                    t.style.format({"MAE": "{:,.0f}", "MSE": "{:,.0f}", "RMSE": "{:,.0f}", "MAPE (%)": "{:.2f}%"}),
                    use_container_width=True,
                )

                ic1, ic2 = st.columns(2)
                with ic1:
                    st.markdown(render_kpi_card("Nilai AIC", fmt(mf.aic), "Akaike Info Criterion", "🏷️", "teal"), unsafe_allow_html=True)
                with ic2:
                    st.markdown(render_kpi_card("Nilai BIC", fmt(mf.bic), "Bayesian Info Criterion", "🏷️", "indigo"), unsafe_allow_html=True)

                st.markdown("<div style='margin-top:0.75rem'></div>", unsafe_allow_html=True)
                par = pd.DataFrame({"Koefisien": mf.params, "Std. Error": mf.bse, "p-value": mf.pvalues})
                st.dataframe(par.style.format("{:.4f}"), use_container_width=True)

        with col_tbl2:
            with st.container(border=True):
                render_section_header("📋", "Rincian Prediksi vs Aktual (Data Uji)", "Selisih galat per bulan pada periode validasi.")
                tb = pd.DataFrame({
                    "Periode": h["test"].index.strftime("%b %Y"),
                    "Aktual": h["test"].values,
                    "Ramalan": h["pred_uji"].values
                })
                tb["Galat"] = tb["Aktual"] - tb["Ramalan"]
                tb["APE (%)"] = np.where(tb["Aktual"] != 0, tb["Galat"].abs() / tb["Aktual"] * 100, np.nan)
                st.dataframe(
                    tb.style.format({
                        "Aktual": "{:,.0f}", "Ramalan": "{:,.0f}",
                        "Galat": "{:,.0f}", "APE (%)": "{:.2f}%"
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

        res = mf.resid.iloc[d + D * s_per:]
        lb = acorr_ljungbox(res, lags=[min(10, max(1, len(res) // 4))], return_df=True)
        pv = float(lb["lb_pvalue"].iloc[0])

        with st.container(border=True):
            render_section_header("🧪", "Diagnostik Residual (Uji White Noise)", "Memastikan residual model acak dan tidak menyimpan pola autokorelasi tersisa.")
            if pv > 0.05:
                st.markdown(f"""
                <div class="status-card-ok">
                    <b>✅ Uji Ljung-Box Lolos (White Noise):</b> p-value = <b>{pv:.4f}</b> (&gt; 0,05).
                    Residual bersifat acak tanpa autokorelasi signifikan — model layak digunakan untuk peramalan.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-card-warn">
                    <b>⚠️ Uji Ljung-Box Belum Lolos:</b> p-value = <b>{pv:.4f}</b> (≤ 0,05).
                    Masih terdapat autokorelasi pada residual — pertimbangkan menyesuaikan orde p, q, P, atau Q.
                </div>
                """, unsafe_allow_html=True)

            cr1, cr2 = st.columns([1.4, 1], gap="medium")
            with cr1:
                st.plotly_chart(
                    plot_garis({"Residual Model": (res, {"c": "#6366F1", "w": 2.0})}, "Deret Residual Seiring Waktu", tinggi=310),
                    use_container_width=True,
                )
            with cr2:
                st.plotly_chart(plot_distribusi_residual(res), use_container_width=True)

        with st.expander("📄 Lihat Output Statistik Lengkap (statsmodels summary)"):
            st.text(mf.summary().as_text())
    elif h:
        st.info("🔄 Parameter di sidebar telah diubah. Klik **▶️ Latih Model** atau **🎯 Optimasi MAPE < 10%** di atas.")
    else:
        st.info("👈 Atur parameter di sidebar, lalu klik **▶️ Latih Model** atau **🎯 Optimasi MAPE < 10%**.")

# ------------------------------------------------------------------ tab 5
with tab5:
    h = st.session_state.get("hasil")
    param_cocok_tab5 = (
        h
        and h["order"] == (p, d, q)
        and h["sorder"] == (P, D, Q, s_per)
        and h.get("nama_sumber") == nama_sumber
        and h.get("use_log", False) == use_log
        and h.get("trend", "n") == trend
        and h.get("clean_outlier", False) == clean_outlier
    )
    if not param_cocok_tab5:
        st.info("Silakan latih atau perbarui model terlebih dahulu pada tab **⚙️ 4. Model & Evaluasi**.")
    else:
        fc = h["m_full"].get_forecast(steps=n_ramal)
        mean, ci = konversi_ramalan(fc, use_log=h.get("use_log", False), ref_max=float(y.max()))
        delta_vs_last = ((mean.mean() - y.iloc[-1]) / y.iloc[-1] * 100) if y.iloc[-1] != 0 else np.nan

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            st.markdown(render_kpi_card(
                "Horizon Peramalan", f"{n_ramal} Bulan",
                f"{mean.index.min():%b %Y} – {mean.index.max():%b %Y}",
                "🔭", "indigo"
            ), unsafe_allow_html=True)
        with f2:
            st.markdown(render_kpi_card(
                "Rata-Rata Ramalan", fmt(mean.mean(), 0),
                f"vs aktual terakhir: {delta_vs_last:+.1f}%" if not np.isnan(delta_vs_last) else "Proyeksi rata-rata",
                "📊", "teal"
            ), unsafe_allow_html=True)
        with f3:
            st.markdown(render_kpi_card(
                "Puncak Ramalan", fmt(mean.max(), 0),
                f"Terjadi pada {mean.idxmax():%b %Y}",
                "🚀", "emerald"
            ), unsafe_allow_html=True)
        with f4:
            st.markdown(render_kpi_card(
                "Titik Terendah", fmt(mean.min(), 0),
                f"Terjadi pada {mean.idxmin():%b %Y}",
                "📉", "amber"
            ), unsafe_allow_html=True)

        st.markdown("<div style='margin-top:0.85rem'></div>", unsafe_allow_html=True)

        mean_sambung = pd.concat([y.iloc[-1:], mean])

        with st.container(border=True):
            render_section_header(
                "🚀",
                f"Proyeksi Peramalan {n_ramal} Bulan Ke Depan — SARIMA{order}{sorder[:3]}[{s_per}]",
                "Area merah muda menunjukkan horizon proyeksi dengan interval kepercayaan 95%.",
            )
            st.plotly_chart(
                plot_garis(
                    {
                        "Data Aktual": (y, {"c": "#0F172A", "w": 2.5}),
                        "Hasil Peramalan": (mean_sambung, {"c": "#E11D48", "d": "dash", "m": True, "w": 2.8}),
                    },
                    "",
                    ci=ci,
                    tinggi=430,
                    zona_sorot=(mean.index.min(), mean.index.max(), "Horizon Peramalan", "rgba(225, 29, 72, 0.05)"),
                ),
                use_container_width=True,
            )

        out = pd.DataFrame({
            "Periode": mean.index.strftime("%b %Y"),
            "Ramalan": mean.values,
            "Batas Bawah 95%": ci.iloc[:, 0].values,
            "Batas Atas 95%": ci.iloc[:, 1].values,
        })
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            out.to_excel(w, index=False, sheet_name="Hasil_Ramalan_SARIMA")

        with st.container(border=True):
            col_out, col_dl = st.columns([3, 1.1], vertical_alignment="center")
            with col_out:
                render_section_header("📋", "Tabel Proyeksi Nilai Peramalan", "Lengkap dengan batas bawah dan batas atas interval kepercayaan 95%.")
            with col_dl:
                st.download_button(
                    "⬇️ Unduh Excel (.xlsx)",
                    buf.getvalue(),
                    "hasil_ramalan_sarima.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

            st.dataframe(
                out.style.format({
                    "Ramalan": "{:,.0f}",
                    "Batas Bawah 95%": "{:,.0f}",
                    "Batas Atas 95%": "{:,.0f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("ℹ️ Nilai ramalan dan batas interval kepercayaan dibatasi minimal 0 agar tetap relevan dengan konteks jumlah penumpang/volume.")
