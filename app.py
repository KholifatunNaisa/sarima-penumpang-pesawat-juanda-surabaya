# -*- coding: utf-8 -*-
"""Aplikasi Peramalan SARIMA (Streamlit)."""
import io
import itertools
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Peramalan SARIMA", page_icon="📈", layout="wide")

BULAN = {
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6,
    "juli": 7, "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "agu": 8, "agt": 8,
    "sep": 9, "okt": 10, "nov": 11, "des": 12,
}
NAMA_BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
              "Agustus", "September", "Oktober", "November", "Desember"]


# ------------------------------------------------------------------ util
def baca_file(file) -> pd.DataFrame:
    nama = getattr(file, "name", str(file)).lower()
    if nama.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        raw = pd.read_excel(file, header=None)
        # cari baris header (baris pertama yang berisi >= 2 teks)
        idx = 0
        for i in range(min(10, len(raw))):
            if raw.iloc[i].notna().sum() >= 2:
                idx = i
                break
        df = raw.iloc[idx + 1:].copy()
        df.columns = [str(c).strip() for c in raw.iloc[idx]]
        df = df.reset_index(drop=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def susun_deret(df, kol_tahun, kol_bulan, kol_nilai, kol_tanggal, mode):
    if mode == "Kolom Tahun + Bulan":
        bln = df[kol_bulan].astype(str).str.strip().str.lower().map(BULAN)
        bln = bln.fillna(pd.to_numeric(df[kol_bulan], errors="coerce"))
        thn = pd.to_numeric(df[kol_tahun], errors="coerce")
        tgl = pd.to_datetime(dict(year=thn, month=bln, day=1), errors="coerce")
    else:
        tgl = pd.to_datetime(df[kol_tanggal], errors="coerce")
        tgl = tgl.dt.to_period("M").dt.to_timestamp()
    nilai = pd.to_numeric(df[kol_nilai], errors="coerce")
    s = pd.Series(nilai.values, index=tgl, name="Nilai").dropna()
    s = s[~s.index.isna()].sort_index()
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
    mod = SARIMAX(y, order=order, seasonal_order=sorder,
                  enforce_stationarity=False, enforce_invertibility=False)
    return mod.fit(disp=False, maxiter=200)


def plot_garis(seri: dict, judul, ci=None):
    fig = go.Figure()
    for nama, (s, gaya) in seri.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines+markers" if gaya.get("m") else "lines",
                                 name=nama, line=dict(color=gaya.get("c"), dash=gaya.get("d", "solid"))))
    if ci is not None:
        fig.add_trace(go.Scatter(x=list(ci.index) + list(ci.index[::-1]),
                                 y=list(ci.iloc[:, 1]) + list(ci.iloc[:, 0][::-1]),
                                 fill="toself", fillcolor="rgba(255,127,14,0.15)",
                                 line=dict(color="rgba(0,0,0,0)"), name="Interval kepercayaan 95%"))
    fig.update_layout(title=judul, hovermode="x unified", height=420,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


def plot_acf(nilai, batas, judul):
    lag = np.arange(len(nilai))
    fig = go.Figure(go.Bar(x=lag, y=nilai, name=judul))
    fig.add_hline(y=batas, line_dash="dash", line_color="red")
    fig.add_hline(y=-batas, line_dash="dash", line_color="red")
    fig.update_layout(title=judul, height=330, margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Lag")
    return fig


def uji_adf(x):
    x = pd.Series(x).dropna()
    if len(x) < 10:
        return None
    h = adfuller(x, autolag="AIC")
    return {"Statistik ADF": h[0], "p-value": h[1],
            "Kesimpulan": "Stasioner (p < 0,05)" if h[1] < 0.05 else "Belum stasioner (p ≥ 0,05)"}


def diff_data(y, d, D, s):
    z = y.copy()
    for _ in range(D):
        z = z.diff(s)
    for _ in range(d):
        z = z.diff()
    return z.dropna()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("📈 Peramalan SARIMA")
st.sidebar.caption("Seasonal ARIMA: SARIMA(p,d,q)(P,D,Q)[s]")

sumber = st.sidebar.radio("Sumber data", ["Data contoh (Juanda-Surabaya)", "Unggah file sendiri"])
if sumber.startswith("Data contoh"):
    try:
        df_raw = baca_file("data_contoh.xlsx")
    except Exception as e:
        st.error(f"File data_contoh.xlsx tidak ditemukan: {e}")
        st.stop()
else:
    up = st.sidebar.file_uploader("Unggah .xlsx / .csv", type=["xlsx", "csv"])
    if up is None:
        st.info("Unggah file data bulanan di sidebar. Format: kolom Tahun, Bulan, dan Nilai "
                "(atau satu kolom tanggal dan satu kolom nilai).")
        st.stop()
    df_raw = baca_file(up)

kolom = list(df_raw.columns)
mode = st.sidebar.radio("Format waktu", ["Kolom Tahun + Bulan", "Satu kolom tanggal"])
kol_tahun = kol_bulan = kol_tanggal = None
if mode == "Kolom Tahun + Bulan":
    kol_tahun = st.sidebar.selectbox("Kolom tahun", kolom, index=0)
    kol_bulan = st.sidebar.selectbox("Kolom bulan", kolom, index=min(1, len(kolom) - 1))
    kol_nilai = st.sidebar.selectbox("Kolom nilai", kolom, index=len(kolom) - 1)
else:
    kol_tanggal = st.sidebar.selectbox("Kolom tanggal", kolom, index=0)
    kol_nilai = st.sidebar.selectbox("Kolom nilai", kolom, index=len(kolom) - 1)

try:
    y = susun_deret(df_raw, kol_tahun, kol_bulan, kol_nilai, kol_tanggal, mode)
except Exception as e:
    st.error(f"Gagal membaca data: {e}")
    st.stop()

if len(y) < 30:
    st.error("Data terlalu sedikit (minimal sekitar 30 bulan untuk SARIMA musiman).")
    st.stop()
if y.isna().any():
    st.warning(f"Ada {int(y.isna().sum())} bulan kosong; diisi dengan interpolasi linear.")
    y = y.interpolate()

st.sidebar.markdown("---")
st.sidebar.subheader("Parameter model")
s_per = st.sidebar.number_input("Periode musiman (s)", 2, 24, 12)
c1, c2, c3 = st.sidebar.columns(3)
p = c1.number_input("p", 0, 5, 1)
d = c2.number_input("d", 0, 2, 1)
q = c3.number_input("q", 0, 5, 0)
c4, c5, c6 = st.sidebar.columns(3)
P = c4.number_input("P", 0, 3, 1)
D = c5.number_input("D", 0, 2, 1)
Q = c6.number_input("Q", 0, 3, 0)
n_uji = st.sidebar.slider("Data uji (bulan terakhir)", 6, 18, 12,
                          help="Bulan-bulan terakhir disisihkan untuk menguji akurasi ramalan.")
n_ramal = st.sidebar.slider("Ramalan ke depan (bulan)", 1, 36, 12)

# ------------------------------------------------------------------ judul
st.title("Peramalan Deret Waktu dengan SARIMA")
st.caption(f"Data: {y.index.min():%b %Y} – {y.index.max():%b %Y} · {len(y)} bulan")

if len(y) >= 24 and np.allclose(y.iloc[-12:].values, y.iloc[-24:-12].values):
    st.warning("⚠️ 12 bulan terakhir **identik** dengan 12 bulan sebelumnya. Kemungkinan ada data yang "
               "tersalin dua kali. Periksa dulu sumber datanya karena hal ini sangat memengaruhi hasil model.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ Data", "2️⃣ Stasioneritas", "3️⃣ ACF & PACF", "4️⃣ Model & Evaluasi", "5️⃣ Peramalan"])

# ------------------------------------------------------------------ tab 1
with tab1:
    a, b, c, e = st.columns(4)
    a.metric("Jumlah data", len(y))
    b.metric("Rata-rata", fmt(y.mean(), 0))
    c.metric("Minimum", fmt(y.min(), 0))
    e.metric("Maksimum", fmt(y.max(), 0))
    st.plotly_chart(plot_garis({"Data aktual": (y, {"c": "#1f77b4"})}, "Data aktual"), use_container_width=True)
    with st.expander("Lihat tabel data"):
        tb = y.reset_index()
        tb.columns = ["Periode", "Nilai"]
        tb["Periode"] = tb["Periode"].dt.strftime("%b %Y")
        st.dataframe(tb, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ tab 2
with tab2:
    st.markdown("Uji **Augmented Dickey-Fuller (ADF)**: H₀ = data tidak stasioner. "
                "Jika p-value < 0,05, data sudah stasioner.")
    varian = {
        "Data asli": y,
        "Differencing biasa (d=1)": diff_data(y, 1, 0, s_per),
        f"Differencing musiman (D=1, s={s_per})": diff_data(y, 0, 1, s_per),
        "Differencing musiman + biasa (d=1, D=1)": diff_data(y, 1, 1, s_per),
        f"Sesuai pengaturan sidebar (d={d}, D={D})": diff_data(y, d, D, s_per),
    }
    baris = []
    for nm, z in varian.items():
        r = uji_adf(z)
        if r:
            baris.append({"Data": nm, "n": len(z), **r})
    st.dataframe(pd.DataFrame(baris).style.format({"Statistik ADF": "{:.4f}", "p-value": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    pilih = st.selectbox("Tampilkan grafik", list(varian.keys()), index=len(varian) - 1)
    st.plotly_chart(plot_garis({pilih: (varian[pilih], {"c": "#2ca02c"})}, pilih), use_container_width=True)

# ------------------------------------------------------------------ tab 3
with tab3:
    z = diff_data(y, d, D, s_per)
    st.caption(f"ACF/PACF dihitung pada data setelah differencing (d={d}, D={D}, s={s_per}), n = {len(z)}.")
    if len(z) < 12:
        st.warning("Data setelah differencing terlalu sedikit untuk ACF/PACF.")
    else:
        nl = int(min(24, len(z) // 2 - 1))
        batas = 1.96 / np.sqrt(len(z))
        l, r = st.columns(2)
        l.plotly_chart(plot_acf(acf(z, nlags=nl), batas, "ACF"), use_container_width=True)
        r.plotly_chart(plot_acf(pacf(z, nlags=nl, method="ywm"), batas, "PACF"), use_container_width=True)
        st.markdown(
            "**Cara membaca:** lag 1–3 yang keluar batas merah → petunjuk p (PACF) dan q (ACF). "
            f"Lag {s_per}, {2 * s_per} yang keluar batas → petunjuk P (PACF) dan Q (ACF).")

# ------------------------------------------------------------------ tab 4
with tab4:
    order, sorder = (p, d, q), (P, D, Q, s_per)
    st.subheader(f"SARIMA{order}{sorder[:3]}[{s_per}]")

    with st.expander("🔎 Cari kombinasi orde terbaik (grid search berdasarkan AIC)"):
        st.caption("Mencoba p,q ∈ {0,1,2} dan P,Q ∈ {0,1} dengan d, D, s sesuai sidebar. Bisa memakan waktu.")
        if st.button("Jalankan pencarian"):
            hasil = []
            kombinasi = list(itertools.product([0, 1, 2], [0, 1, 2], [0, 1], [0, 1]))
            bar = st.progress(0.0)
            for i, (pp, qq, PP, QQ) in enumerate(kombinasi):
                try:
                    m = fit_sarima(y, (pp, d, qq), (PP, D, QQ, s_per))
                    hasil.append({"p": pp, "d": d, "q": qq, "P": PP, "D": D, "Q": QQ, "AIC": m.aic, "BIC": m.bic})
                except Exception:
                    pass
                bar.progress((i + 1) / len(kombinasi))
            if hasil:
                st.session_state["grid"] = pd.DataFrame(hasil).sort_values("AIC").reset_index(drop=True)
        if "grid" in st.session_state:
            st.dataframe(st.session_state["grid"].head(10), use_container_width=True, hide_index=True)
            st.caption("Isi parameter di sidebar sesuai baris teratas bila ingin memakainya.")

    if st.button("▶️ Latih model & evaluasi", type="primary"):
        train, test = y.iloc[:-n_uji], y.iloc[-n_uji:]
        try:
            m_train = fit_sarima(train, order, sorder)
            pred_uji = m_train.get_forecast(steps=n_uji).predicted_mean
            pred_uji.index = test.index
            fitted = m_train.fittedvalues.copy()
            skip = d + D * s_per                      # buang periode awal yang belum stabil
            fitted = fitted.iloc[skip:]
            m_full = fit_sarima(y, order, sorder)
            st.session_state["hasil"] = dict(order=order, sorder=sorder, train=train, test=test,
                                             pred_uji=pred_uji, fitted=fitted, m_train=m_train, m_full=m_full)
        except Exception as ex:
            st.error(f"Model gagal dilatih: {ex}. Coba kurangi orde atau ubah d/D.")

    h = st.session_state.get("hasil")
    if h and h["order"] == order and h["sorder"] == sorder:
        m_te = metrik(h["test"], h["pred_uji"])
        tr_idx = h["fitted"].index
        m_tr = metrik(h["train"].loc[tr_idx], h["fitted"])
        st.markdown("#### Ukuran kesalahan")
        t = pd.DataFrame({"Data latih (fitted)": m_tr, f"Data uji ({n_uji} bln, ramalan)": m_te}).T
        st.dataframe(t.style.format({"MAE": "{:,.0f}", "MSE": "{:,.0f}", "RMSE": "{:,.0f}", "MAPE (%)": "{:.2f}"}),
                     use_container_width=True)
        st.plotly_chart(plot_garis({
            "Aktual": (pd.concat([h["train"], h["test"]]), {"c": "#1f77b4"}),
            "Fitted (data latih)": (h["fitted"], {"c": "#2ca02c", "d": "dot"}),
            "Ramalan (data uji)": (h["pred_uji"], {"c": "#d62728", "d": "dash", "m": True}),
        }, "Aktual vs fitted vs ramalan data uji"), use_container_width=True)

        tb = pd.DataFrame({"Periode": h["test"].index.strftime("%b %Y"), "Aktual": h["test"].values,
                           "Ramalan": h["pred_uji"].values})
        tb["Galat"] = tb["Aktual"] - tb["Ramalan"]
        tb["|Galat| / Aktual (%)"] = np.where(tb["Aktual"] != 0, tb["Galat"].abs() / tb["Aktual"] * 100, np.nan)
        st.dataframe(tb.style.format({"Aktual": "{:,.0f}", "Ramalan": "{:,.0f}", "Galat": "{:,.0f}",
                                      "|Galat| / Aktual (%)": "{:.2f}"}), use_container_width=True, hide_index=True)

        st.markdown("#### Parameter & diagnostik (model dilatih pada seluruh data)")
        mf = h["m_full"]
        par = pd.DataFrame({"Koefisien": mf.params, "Std. error": mf.bse, "p-value": mf.pvalues})
        st.dataframe(par.style.format("{:.4f}"), use_container_width=True)
        a, b = st.columns(2)
        a.metric("AIC", fmt(mf.aic))
        b.metric("BIC", fmt(mf.bic))
        res = mf.resid.iloc[d + D * s_per:]
        lb = acorr_ljungbox(res, lags=[min(10, max(1, len(res) // 4))], return_df=True)
        pv = float(lb["lb_pvalue"].iloc[0])
        st.write(f"**Uji Ljung-Box** (autokorelasi residu): p-value = {pv:.4f} → "
                 + ("residu acak (model memadai) ✅" if pv > 0.05 else "masih ada autokorelasi residu ⚠️"))
        st.plotly_chart(plot_garis({"Residual": (res, {"c": "#9467bd"})}, "Residual model"),
                        use_container_width=True)
        with st.expander("Ringkasan lengkap statsmodels"):
            st.text(mf.summary().as_text())
    elif h:
        st.info("Parameter di sidebar berubah. Klik **Latih model & evaluasi** lagi.")
    else:
        st.info("Atur parameter di sidebar, lalu klik **Latih model & evaluasi**.")

# ------------------------------------------------------------------ tab 5
with tab5:
    h = st.session_state.get("hasil")
    if not h or h["order"] != (p, d, q) or h["sorder"] != (P, D, Q, s_per):
        st.info("Latih model dulu di tab **Model & Evaluasi** dengan parameter yang sedang dipilih.")
    else:
        fc = h["m_full"].get_forecast(steps=n_ramal)
        mean = fc.predicted_mean
        ci = fc.conf_int(alpha=0.05)
        mean = mean.clip(lower=0)
        ci = ci.clip(lower=0)
        st.plotly_chart(plot_garis({
            "Data aktual": (y, {"c": "#1f77b4"}),
            "Ramalan": (mean, {"c": "#d62728", "d": "dash", "m": True}),
        }, f"Ramalan {n_ramal} bulan ke depan", ci=ci), use_container_width=True)
        out = pd.DataFrame({"Periode": mean.index.strftime("%b %Y"), "Ramalan": mean.values,
                            "Batas bawah 95%": ci.iloc[:, 0].values, "Batas atas 95%": ci.iloc[:, 1].values})
        st.dataframe(out.style.format({"Ramalan": "{:,.0f}", "Batas bawah 95%": "{:,.0f}",
                                       "Batas atas 95%": "{:,.0f}"}), use_container_width=True, hide_index=True)
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            out.to_excel(w, index=False, sheet_name="Ramalan")
        st.download_button("⬇️ Unduh hasil ramalan (Excel)", buf.getvalue(), "hasil_ramalan_sarima.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.caption("Nilai ramalan dan batas interval dipotong minimal 0 karena jumlah penumpang tidak bisa negatif.")
