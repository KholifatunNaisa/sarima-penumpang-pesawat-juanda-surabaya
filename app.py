# -*- coding: utf-8 -*-
"""Aplikasi Peramalan SARIMA (Streamlit) — Mendukung Format Memanjang ke Bawah & ke Samping."""
import io
import itertools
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
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Sembunyikan toolbar pojok kanan atas (Share, Star, Edit, GitHub icon, Menu) & Footer */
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
        max-width: 1320px;
    }

    /* Hero Header */
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0F766E 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.22);
        color: #5EEAD4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin: 0;
    }

    /* KPI / Metric Card Styling */
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        padding: 1rem 1.15rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }

    /* Tabs Modern Pill Style */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #F1F5F9;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        border-radius: 8px;
        padding: 0 18px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #475569;
        background-color: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0F766E !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }

    /* Section Card / Info Box */
    .info-banner {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #3B82F6;
        padding: 0.9rem 1.15rem;
        border-radius: 10px;
        font-size: 0.9rem;
        color: #334155;
        margin-bottom: 1rem;
    }

    /* File Uploader Box Highlight */
    div[data-testid="stFileUploader"] section {
        border: 2px dashed #0D9488;
        border-radius: 12px;
        background-color: #F0FDFA;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-order-badge {
        background: #0F766E;
        color: white;
        text-align: center;
        padding: 0.6rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
        margin: 0.5rem 0 0.75rem 0;
        box-shadow: 0 2px 6px rgba(15, 118, 110, 0.25);
    }

    /* Button Styling */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.4rem;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25);
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 16px rgba(13, 148, 136, 0.35);
        transform: translateY(-1px);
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


# ------------------------------------------------------------------ util pembaca file
def deteksi_header(raw: pd.DataFrame) -> pd.DataFrame:
    """Mendeteksi format tabel (vertikal atau horizontal/memanjang ke samping) & baris header."""
    # Cek apakah tabel berbentuk horizontal (memanjang ke samping)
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


def baca_file_lokal(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        return baca_file_bytes(f.read(), path)


def buat_template_excel() -> bytes:
    """Membuat file template Excel siap pakai untuk diunduh pengguna."""
    dates = pd.date_range("2021-01-01", periods=36, freq="MS")
    nama_bln = ["Januari", "Februari", "Maret", "April", "Mei", "Juni",
                "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
    np.random.seed(42)
    base = 1000 + np.arange(36) * 15 + 180 * np.sin(2 * np.pi * np.arange(36) / 12) + np.random.normal(0, 35, 36)
    df_tpl = pd.DataFrame({
        "Tahun": dates.year,
        "Bulan": [nama_bln[m - 1] for m in dates.month],
        "Nilai": np.round(base, 0).astype(int),
    })
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df_tpl.to_excel(writer, index=False, sheet_name="Data_Bulanan")
    return buf.getvalue()


def buat_template_csv() -> bytes:
    """Membuat file template CSV siap pakai untuk diunduh pengguna."""
    dates = pd.date_range("2021-01-01", periods=36, freq="MS")
    np.random.seed(42)
    base = 1000 + np.arange(36) * 15 + 180 * np.sin(2 * np.pi * np.arange(36) / 12) + np.random.normal(0, 35, 36)
    df_tpl = pd.DataFrame({
        "Tanggal": dates.strftime("%Y-%m-%d"),
        "Nilai": np.round(base, 0).astype(int),
    })
    return df_tpl.to_csv(index=False).encode("utf-8")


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


def fit_sarima(y, order, sorder):
    mod = SARIMAX(
        y, order=order, seasonal_order=sorder,
        enforce_stationarity=False, enforce_invertibility=False
    )
    return mod.fit(disp=False, maxiter=200)


def plot_garis(seri: dict, judul, ci=None, tinggi=420):
    fig = go.Figure()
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
                width=gaya.get("w", 2.5),
            ),
            marker=dict(size=6, color=gaya.get("c", "#0F766E")),
            fill=gaya.get("fill", None),
            fillcolor=gaya.get("fillcolor", None),
        ))
    if ci is not None:
        fig.add_trace(go.Scatter(
            x=list(ci.index) + list(ci.index[::-1]),
            y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
            fill="toself",
            fillcolor="rgba(225, 29, 72, 0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Interval Kepercayaan 95%",
        ))
    fig.update_layout(
        title=dict(text=judul, font=dict(size=16, color="#0F172A", family="Plus Jakarta Sans")),
        template="plotly_white",
        hovermode="x unified",
        height=tinggi,
        margin=dict(l=16, r=16, t=55, b=20),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            bgcolor="rgba(255,255,255,0.8)"
        ),
        xaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", zeroline=False),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def plot_acf(nilai, batas, judul):
    lag = np.arange(len(nilai))
    warna = ["#94A3B8" if i == 0 else ("#E11D48" if abs(v) > batas else "#0D9488") for i, v in enumerate(nilai)]
    fig = go.Figure(go.Bar(
        x=lag,
        y=nilai,
        name=judul,
        marker_color=warna,
        width=0.45,
        hovertemplate="Lag %{x}<br>Nilai: %{y:.4f}<extra></extra>"
    ))
    fig.add_hline(y=batas, line_dash="dash", line_color="#E11D48", line_width=1.5,
                  annotation_text="+1.96/√n", annotation_position="top right")
    fig.add_hline(y=-batas, line_dash="dash", line_color="#E11D48", line_width=1.5,
                  annotation_text="-1.96/√n", annotation_position="bottom right")
    fig.add_hline(y=0, line_color="#CBD5E1", line_width=1)
    fig.update_layout(
        title=dict(text=judul, font=dict(size=15, color="#0F172A", family="Plus Jakarta Sans")),
        template="plotly_white",
        height=350,
        margin=dict(l=16, r=16, t=50, b=20),
        xaxis_title="Lag",
        yaxis_title="Korelasi",
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9", range=[-1.05, 1.05]),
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


# ------------------------------------------------------------------ state manajemen upload file
if "uploaded_bytes" not in st.session_state:
    st.session_state["uploaded_bytes"] = None
if "uploaded_name" not in st.session_state:
    st.session_state["uploaded_name"] = None

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 📈 SARIMA Studio")
    st.caption("Konfigurasi dataset & parameter model musiman.")

    with st.expander("📂 1. Sumber & Unggah File Data", expanded=True):
        sumber = st.radio(
            "Pilih sumber data:",
            ["Unggah file CSV / Excel", "Data contoh (Juanda-Surabaya)"],
            index=0,
        )

        df_raw = None
        nama_sumber = "Data Contoh (Juanda-Surabaya)"

        if sumber == "Data contoh (Juanda-Surabaya)":
            try:
                df_raw = baca_file_lokal("data_contoh.xlsx")
            except Exception as e:
                st.error(f"File data_contoh.xlsx tidak ditemukan: {e}")
                st.stop()
        else:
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
                st.success(f"📄 File aktif: **{nama_sumber}**")
                if st.button("🗑️ Hapus / Ganti File", use_container_width=True):
                    st.session_state["uploaded_bytes"] = None
                    st.session_state["uploaded_name"] = None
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

            # Deteksi otomatis indeks kolom nilai (menghindari kolom persentase MoM/YoY)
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

    # Halaman Dropzone Utama jika belum ada file yang diunggah
    if df_raw is None:
        st.markdown("""
        <div class="hero-card">
            <div class="hero-badge">TIME SERIES FORECASTING · BOX-JENKINS</div>
            <h1 class="hero-title">Peramalan Deret Waktu dengan SARIMA</h1>
            <p class="hero-sub">Unggah file dataset CSV atau Excel Anda untuk memulai analisis stasioneritas, ACF/PACF, evaluasi model, hingga proyeksi masa depan.</p>
        </div>
        """, unsafe_allow_html=True)

        col_up_main, col_tpl = st.columns([2.2, 1])
        with col_up_main:
            st.markdown("### 📤 Unggah Dataset CSV atau Excel")
            up_main = st.file_uploader(
                "Tarik dan lepas file CSV / Excel (.csv, .xlsx, .xls) ke kotak ini, atau klik Browse files",
                type=["csv", "xlsx", "xls"],
                key="main_uploader",
            )
            if up_main is not None:
                st.session_state["uploaded_bytes"] = up_main.getvalue()
                st.session_state["uploaded_name"] = up_main.name
                st.rerun()

            st.markdown("""
            **Ketentuan Format Data yang Didukung:**
            - **Format 1 (Memanjang ke Bawah / Kolom Terpisah):** Memiliki kolom **Tahun**, **Bulan** (nama bulan Indonesia/Inggris atau angka `1–12`), dan **Nilai**.
            - **Format 2 (Memanjang ke Samping / Horizontal):** Baris Tahun, Bulan, dan Nilai tersusun mendatar (otomatis ditranspose).
            - **Format 3 (Tanggal Tunggal):** Memiliki kolom **Tanggal** (misal `2021-01-01` atau `Jan 2021`) dan **Nilai**.
            """)
        with col_tpl:
            st.markdown("### 📥 Unduh Contoh Format")
            st.caption("Belum punya file? Unduh template siap pakai di bawah ini untuk uji coba:")
            st.download_button(
                "⬇️ Template Excel (.xlsx)",
                data=buat_template_excel(),
                file_name="template_data_sarima.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
            st.download_button(
                "⬇️ Template CSV (.csv)",
                data=buat_template_csv(),
                file_name="template_data_sarima.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.stop()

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

    with st.expander("⚙️ 2. Orde Model SARIMA", expanded=True):
        s_per = st.number_input("Periode musiman (s)", 2, 24, 12)
        st.caption("**Orde Non-Musiman (p, d, q)**")
        c1, c2, c3 = st.columns(3)
        p = c1.number_input("p (AR)", 0, 5, 1)
        d = c2.number_input("d (Diff)", 0, 2, 1)
        q = c3.number_input("q (MA)", 0, 5, 1)

        st.caption("**Orde Musiman (P, D, Q)**")
        c4, c5, c6 = st.columns(3)
        P = c4.number_input("P (SAR)", 0, 3, 0)
        D = c5.number_input("D (SDiff)", 0, 2, 1)
        Q = c6.number_input("Q (SMA)", 0, 3, 1)

        st.markdown(
            f'<div class="sidebar-order-badge">SARIMA({p},{d},{q})({P},{D},{Q})[{s_per}]</div>',
            unsafe_allow_html=True,
        )

    with st.expander("🎯 3. Evaluasi & Horizon Ramalan", expanded=True):
        max_uji = max(6, min(18, len(y) // 3))
        n_uji = st.slider(
            "Data uji (bulan terakhir)", 3, max_uji, min(12, max_uji),
            help="Bulan-bulan terakhir disisihkan untuk menguji akurasi model."
        )
        n_ramal = st.slider("Horizon peramalan (bulan)", 1, 36, 12)


# ------------------------------------------------------------------ hero header
st.markdown(f"""
<div class="hero-card">
    <div class="hero-badge">TIME SERIES FORECASTING · BOX-JENKINS</div>
    <h1 class="hero-title">Peramalan Deret Waktu dengan SARIMA</h1>
    <p class="hero-sub">
        Dataset: <b>{nama_sumber}</b> &nbsp;·&nbsp;
        Periode: <b>{y.index.min():%B %Y}</b> – <b>{y.index.max():%B %Y}</b> ({len(y)} bulan) &nbsp;·&nbsp;
        Model: <b>SARIMA({p},{d},{q})({P},{D},{Q})[{s_per}]</b>
    </p>
</div>
""", unsafe_allow_html=True)

if len(y) >= 24 and np.allclose(y.iloc[-12:].values, y.iloc[-24:-12].values):
    st.warning(
        "⚠️ **Peringatan Anomali Data:** 12 bulan terakhir memiliki nilai yang **identik persis** dengan 12 bulan sebelumnya. "
        "Pastikan hal ini bukan duplikasi salinan pada file sumber karena dapat memengaruhi estimasi parameter."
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
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Observasi", f"{len(y)} Bulan")
    k2.metric("Rata-Rata Bulanan", fmt(y.mean(), 0))
    k3.metric("Nilai Minimum", fmt(y.min(), 0), delta=f"{y.idxmin():%b %Y}", delta_color="off")
    k4.metric("Nilai Maksimum", fmt(y.max(), 0), delta=f"{y.idxmax():%b %Y}", delta_color="off")

    st.markdown("<br>", unsafe_allow_html=True)
    st.plotly_chart(
        plot_garis(
            {"Data Aktual": (y, {"c": "#0F766E", "w": 2.8, "fill": "tozeroy", "fillcolor": "rgba(15, 118, 110, 0.08)"})},
            f"Tren Historis Data — {nama_sumber}"
        ),
        use_container_width=True,
    )

    col_tb1, col_tb2 = st.columns(2)
    with col_tb1:
        with st.expander("📋 Lihat Rincian Deret Waktu Terproses", expanded=True):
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
            )
    with col_tb2:
        with st.expander("🗂️ Pratinjau Data Mentah dari File CSV/Excel", expanded=True):
            st.caption(f"Menampilkan {len(df_raw)} baris × {len(df_raw.columns)} kolom dari `{nama_sumber}`:")
            st.dataframe(df_raw.head(20), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.markdown("""
    <div class="info-banner">
        <b>Uji Augmented Dickey-Fuller (ADF):</b> Menguji hipotesis nol (H₀) bahwa data tidak stasioner.
        Jika <b>p-value &lt; 0,05</b>, maka data dinyatakan <b>stasioner</b> dan siap dimodelkan.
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

    st.dataframe(
        pd.DataFrame(baris).style.format({"Statistik ADF": "{:.4f}", "p-value": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )

    pilih = st.selectbox("Pilih transformasi data untuk divisualisasikan:", list(varian.keys()), index=len(varian) - 1)
    st.plotly_chart(
        plot_garis({pilih: (varian[pilih], {"c": "#0284C7", "w": 2.4})}, f"Visualisasi Deret: {pilih}"),
        use_container_width=True,
    )

# ------------------------------------------------------------------ tab 3
with tab3:
    z = diff_data(y, d, D, s_per)
    st.markdown(f"""
    <div class="info-banner">
        Plot <b>ACF</b> dan <b>PACF</b> dihitung dari data setelah differencing <b>(d={d}, D={D}, s={s_per})</b>
        dengan jumlah sampel efektif <b>n = {len(z)}</b>. Batang berwarna <b>merah</b> menunjukkan lag yang signifikan keluar dari batas ±1,96/√n.
    </div>
    """, unsafe_allow_html=True)

    if len(z) < 12:
        st.warning("Data setelah differencing terlalu sedikit untuk menghitung ACF/PACF.")
    else:
        nl = int(min(24, len(z) // 2 - 1))
        batas = 1.96 / np.sqrt(len(z))
        col_acf, col_pacf = st.columns(2)
        with col_acf:
            st.plotly_chart(plot_acf(acf(z, nlags=nl), batas, "Autocorrelation Function (ACF)"), use_container_width=True)
        with col_pacf:
            st.plotly_chart(plot_acf(pacf(z, nlags=nl, method="ywm"), batas, "Partial Autocorrelation (PACF)"), use_container_width=True)

        panduan_teks = (
            f"**Panduan Membaca Plot:**\n"
            f"- **Orde Non-Musiman (p, q):** Perhatikan lag awal (1–3) yang keluar dari garis putus-putus merah. "
            f"PACF menunjukkan orde **p (AR)**, sedangkan ACF menunjukkan orde **q (MA)**.\n"
            f"- **Orde Musiman (P, Q):** Perhatikan kelipatan lag musiman (**{s_per}, {2 * s_per}**). "
            f"PACF menunjukkan orde **P (SAR)**, sedangkan ACF menunjukkan orde **Q (SMA)**."
        )
        st.info(panduan_teks)

# ------------------------------------------------------------------ tab 4
with tab4:
    order, sorder = (p, d, q), (P, D, Q, s_per)

    col_title, col_btn = st.columns([3, 1])
    with col_title:
        st.subheader(f"Estimasi & Evaluasi Model SARIMA{order}{sorder[:3]}[{s_per}]")
    with col_btn:
        jalankan = st.button("▶️ Latih & Evaluasi Model", type="primary", use_container_width=True)

    with st.expander("🔎 Pencarian Otomatis Orde Terbaik (Grid Search AIC)"):
        st.caption("Menguji kombinasi p,q ∈ {0,1,2} dan P,Q ∈ {0,1} dengan d, D, s sesuai pengaturan sidebar.")
        if st.button("Mulai Grid Search"):
            hasil = []
            kombinasi = list(itertools.product([0, 1, 2], [0, 1, 2], [0, 1], [0, 1]))
            bar = st.progress(0.0, text="Mengevaluasi kandidat model SARIMA...")
            for i, (pp, qq, PP, QQ) in enumerate(kombinasi):
                try:
                    m = fit_sarima(y, (pp, d, qq), (PP, D, QQ, s_per))
                    hasil.append({
                        "Model": f"SARIMA({pp},{d},{qq})({PP},{D},{QQ})[{s_per}]",
                        "p": pp, "d": d, "q": qq, "P": PP, "D": D, "Q": QQ,
                        "AIC": m.aic, "BIC": m.bic
                    })
                except Exception:
                    pass
                bar.progress((i + 1) / len(kombinasi), text=f"Memproses {i+1}/{len(kombinasi)} kombinasi...")
            bar.empty()
            if hasil:
                st.session_state["grid"] = pd.DataFrame(hasil).sort_values("AIC").reset_index(drop=True)
        if "grid" in st.session_state:
            st.dataframe(
                st.session_state["grid"].head(10).style.format({"AIC": "{:.2f}", "BIC": "{:.2f}"}),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("💡 Tip: Masukkan angka p, q, P, Q dari baris paling atas (AIC terkecil) ke panel sidebar.")

    if jalankan:
        train, test = y.iloc[:-n_uji], y.iloc[-n_uji:]
        try:
            with st.spinner("Sedang melatih model SARIMA..."):
                m_train = fit_sarima(train, order, sorder)
                pred_uji = m_train.get_forecast(steps=n_uji).predicted_mean
                pred_uji.index = test.index
                fitted = m_train.fittedvalues.copy()
                skip = d + D * s_per
                fitted = fitted.iloc[skip:]
                m_full = fit_sarima(y, order, sorder)
                st.session_state["hasil"] = dict(
                    order=order, sorder=sorder, nama_sumber=nama_sumber,
                    train=train, test=test, pred_uji=pred_uji,
                    fitted=fitted, m_train=m_train, m_full=m_full
                )
        except Exception as ex:
            st.error(f"Model gagal dilatih: {ex}. Coba kurangi orde atau ubah d/D.")

    h = st.session_state.get("hasil")
    if h and h["order"] == order and h["sorder"] == sorder and h.get("nama_sumber") == nama_sumber:
        m_te = metrik(h["test"], h["pred_uji"])
        tr_idx = h["fitted"].index
        m_tr = metrik(h["train"].loc[tr_idx], h["fitted"])

        st.markdown("#### 📌 Metrik Akurasi Data Uji (Out-of-Sample)")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("MAE (Data Uji)", fmt(m_te["MAE"], 0))
        mc2.metric("RMSE (Data Uji)", fmt(m_te["RMSE"], 0))
        mc3.metric("MAPE (Data Uji)", f"{m_te['MAPE (%)']:.2f}%")
        mc4.metric("MAPE (Data Latih)", f"{m_tr['MAPE (%)']:.2f}%")

        st.plotly_chart(
            plot_garis({
                "Data Aktual": (pd.concat([h["train"], h["test"]]), {"c": "#0F172A", "w": 2.4}),
                "Fitted (Data Latih)": (h["fitted"], {"c": "#0D9488", "d": "dot", "w": 2.2}),
                "Prediksi (Data Uji)": (h["pred_uji"], {"c": "#E11D48", "d": "dash", "m": True, "w": 2.6}),
            }, "Perbandingan Aktual vs Fitted vs Prediksi Data Uji"),
            use_container_width=True,
        )

        col_tbl1, col_tbl2 = st.columns(2)
        with col_tbl1:
            st.markdown("#### 📊 Ringkasan Metrik Kesalahan")
            t = pd.DataFrame({
                "Data Latih (In-Sample)": m_tr,
                f"Data Uji ({n_uji} Bulan Terakhir)": m_te
            }).T
            st.dataframe(
                t.style.format({"MAE": "{:,.0f}", "MSE": "{:,.0f}", "RMSE": "{:,.0f}", "MAPE (%)": "{:.2f}%"}),
                use_container_width=True,
            )

            st.markdown("#### 🧮 Estimasi Parameter (Full Data)")
            mf = h["m_full"]
            par = pd.DataFrame({"Koefisien": mf.params, "Std. Error": mf.bse, "p-value": mf.pvalues})
            st.dataframe(par.style.format("{:.4f}"), use_container_width=True)

            ic1, ic2 = st.columns(2)
            ic1.metric("Nilai AIC", fmt(mf.aic))
            ic2.metric("Nilai BIC", fmt(mf.bic))

        with col_tbl2:
            st.markdown("#### 📋 Rincian Prediksi vs Aktual (Data Uji)")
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

        st.markdown("#### 🧪 Diagnostik Residual (Uji White Noise)")
        res = mf.resid.iloc[d + D * s_per:]
        lb = acorr_ljungbox(res, lags=[min(10, max(1, len(res) // 4))], return_df=True)
        pv = float(lb["lb_pvalue"].iloc[0])
        if pv > 0.05:
            st.success(f"**Uji Ljung-Box:** p-value = **{pv:.4f}** (> 0,05) → Residual bersifat acak (*white noise*), model layak digunakan.")
        else:
            st.warning(f"**Uji Ljung-Box:** p-value = **{pv:.4f}** (≤ 0,05) → Masih terdapat autokorelasi pada residual, pertimbangkan penyesuaian orde.")

        st.plotly_chart(
            plot_garis({"Residual Model": (res, {"c": "#6366F1", "w": 2.0})}, "Plot Residual Model SARIMA", tinggi=320),
            use_container_width=True,
        )
        with st.expander("📄 Lihat Output Statistik Lengkap (statsmodels summary)"):
            st.text(mf.summary().as_text())
    elif h:
        st.info("🔄 Dataset atau parameter di sidebar telah diubah. Klik tombol **▶️ Latih & Evaluasi Model** untuk memperbarui hasil.")
    else:
        st.info("👈 Atur parameter di sidebar, lalu klik tombol **▶️ Latih & Evaluasi Model** di kanan atas.")

# ------------------------------------------------------------------ tab 5
with tab5:
    h = st.session_state.get("hasil")
    if not h or h["order"] != (p, d, q) or h["sorder"] != (P, D, Q, s_per) or h.get("nama_sumber") != nama_sumber:
        st.info("Silakan latih model terlebih dahulu pada tab **⚙️ 4. Model & Evaluasi**.")
    else:
        fc = h["m_full"].get_forecast(steps=n_ramal)
        mean = fc.predicted_mean.clip(lower=0)
        ci = fc.conf_int(alpha=0.05).clip(lower=0)

        f1, f2, f3 = st.columns(3)
        f1.metric("Horizon Peramalan", f"{n_ramal} Bulan Ke Depan")
        f2.metric("Rata-Rata Hasil Ramalan", fmt(mean.mean(), 0))
        f3.metric(
            "Puncak Ramalan Tertinggi",
            fmt(mean.max(), 0),
            delta=f"{mean.idxmax():%b %Y}",
            delta_color="off"
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(
            plot_garis(
                {
                    "Data Aktual": (y, {"c": "#0F172A", "w": 2.5}),
                    "Hasil Peramalan": (mean, {"c": "#E11D48", "d": "dash", "m": True, "w": 2.8}),
                },
                f"Proyeksi Peramalan {n_ramal} Bulan Ke Depan — SARIMA{order}{sorder[:3]}[{s_per}]",
                ci=ci,
                tinggi=450,
            ),
            use_container_width=True,
        )

        col_out, col_dl = st.columns([3, 1])
        with col_out:
            st.markdown("#### 📋 Tabel Proyeksi Nilai Peramalan")
        with col_dl:
            out = pd.DataFrame({
                "Periode": mean.index.strftime("%b %Y"),
                "Ramalan": mean.values,
                "Batas Bawah 95%": ci.iloc[:, 0].values,
                "Batas Atas 95%": ci.iloc[:, 1].values,
            })
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                out.to_excel(w, index=False, sheet_name="Hasil_Ramalan_SARIMA")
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
        st.caption("ℹ️ Nilai ramalan dan batas interval kepercayaan dibatasi minimal 0 agar tetap relevan dengan konteks jumlah penumpang.")
