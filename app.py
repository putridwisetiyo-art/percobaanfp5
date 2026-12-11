"""HEALTH DATA ANALYSIS - Streamlit (Python)
Isi dan susunan tab mengikuti aplikasi R Shiny kelompok.
Pembagian data latih/uji, importance random forest, dan peluang random forest pada data uji
diambil dari hasil R (hasil_r.xlsx) agar angka sama persis dengan output R.
Jalankan: streamlit run app.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

st.set_page_config(page_title="Health Data Analysis", page_icon="🫀", layout="wide")
FOLDER = Path(__file__).parent

# =================================================================== WARNA DAN GAYA
UNGU, MERAH, HIJAU, BIRU, JINGGA = "#6C5CE7", "#FF6B81", "#00B894", "#0984E3", "#FD9644"
WARNA_TARGET = {"Tidak": HIJAU, "Ya": MERAH}
WARNA_MODEL = {"Regresi Logistik": UNGU, "Random Forest": JINGGA}
st.markdown(f"""
<style>
header[data-testid="stHeader"] {{display: none;}}
.block-container {{padding-top: 0.7rem; padding-bottom: 0; max-width: 1450px;}}
.header {{background: linear-gradient(90deg, {UNGU} 0%, #a55eea 50%, {MERAH} 100%); color: white;
          padding: 0.5rem 1.1rem; border-radius: 14px; box-shadow: 0 4px 14px rgba(108,92,231,.25);}}
.header h2 {{margin: 0; font-size: 1.35rem; color: white;}}
.header p {{margin: 0; font-size: 0.8rem; opacity: .92;}}
.tile {{border-radius: 12px; padding: 0.35rem 0.6rem; margin-bottom: 0.3rem; color: white; text-align: center; box-shadow: 0 3px 10px rgba(0,0,0,.08);}}
.tile .t {{font-size: 0.78rem; opacity: .95;}}
.tile .v {{font-size: 1.45rem; font-weight: 800; line-height: 1.2;}}
.box {{background: #f6f4ff; border-left: 5px solid {UNGU}; border-radius: 8px; padding: 0.45rem 0.8rem; font-size: 0.84rem;}}
.mono {{font-family: Consolas, monospace; font-size: 0.82rem; background: #fafafa; border: 1px solid #eee;
        border-radius: 8px; padding: 0.5rem 0.8rem; white-space: pre; line-height: 1.5;}}
.judul {{font-weight: 700; color: #4b3f99; font-size: 0.95rem; margin-bottom: 0.2rem;}}
.note {{font-size: 0.74rem; color: #777;}}
div[data-testid="stTabs"] button p {{font-size: 0.92rem; font-weight: 700;}}
div[data-testid="stTabs"] button[aria-selected="true"] p {{color: {UNGU};}}
div[data-testid="stVerticalBlock"] {{gap: 0.45rem;}}
label p {{font-size: 0.8rem !important; font-weight: 600; color: #4b3f99;}}
</style>""", unsafe_allow_html=True)


def tile(judul, nilai, warna):
    return f'<div class="tile" style="background:{warna}"><div class="t">{judul}</div><div class="v">{nilai}</div></div>'


def gaya(fig, tinggi=330, judul=None):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=55 if judul else 30, b=8), title=dict(text=judul, y=0.98),
                      title_font_size=14, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    fig.update_xaxes(gridcolor="#eee"); fig.update_yaxes(gridcolor="#eee")
    return fig


PLOT = dict(width="stretch", config={"displayModeBar": False})

# =================================================================== KAMUS DATA DAN LABEL (sama dengan R)
kamus_data = pd.DataFrame({
    "Variabel": ["age", "sex", "cp", "trtbps", "chol", "fbs", "restecg", "thalachh", "exng", "oldpeak", "slp", "caa", "thall", "output"],
    "Keterangan": ["Usia pasien", "Jenis kelamin", "Tipe nyeri dada (chest pain)", "Tekanan darah saat istirahat", "Kolesterol serum",
                   "Gula darah puasa > 120 mg/dl", "Hasil elektrokardiogram saat istirahat", "Denyut jantung maksimum yang dicapai",
                   "Angina akibat olahraga", "Depresi segmen ST akibat olahraga relatif terhadap istirahat",
                   "Kemiringan segmen ST puncak olahraga", "Jumlah pembuluh darah utama (fluoroskopi)",
                   "Hasil uji thalium (thalassemia)", "Variabel respons: risiko serangan jantung"],
    "Jenis": ["Numerik (rasio)", "Kategorik (nominal)", "Kategorik (nominal)", "Numerik (rasio)", "Numerik (rasio)", "Kategorik (biner)",
              "Kategorik (nominal)", "Numerik (rasio)", "Kategorik (biner)", "Numerik (rasio)", "Kategorik (ordinal)",
              "Kategorik (ordinal)", "Kategorik (nominal)", "Kategorik (biner)"],
    "Satuan atau Kode": ["tahun", "0 = perempuan; 1 = laki-laki",
                         "0 = typical angina; 1 = atypical angina; 2 = non-anginal pain; 3 = asymptomatic", "mm Hg", "mg/dl",
                         "0 = tidak; 1 = ya", "0 = normal; 1 = kelainan gelombang ST-T; 2 = hipertrofi ventrikel kiri",
                         "denyut/menit", "0 = tidak; 1 = ya", "mm", "0 = downsloping; 1 = flat; 2 = upsloping", "0-3",
                         "1 = fixed defect; 2 = normal; 3 = reversible defect", "0 = risiko rendah; 1 = risiko tinggi"]})

PILIHAN = {
    "sex": {0: "Perempuan", 1: "Laki-laki"},
    "cp": {0: "Typical angina", 1: "Atypical angina", 2: "Non-anginal pain", 3: "Asymptomatic"},
    "fbs": {0: "Tidak (<= 120 mg/dl)", 1: "Ya (> 120 mg/dl)"},
    "restecg": {0: "Normal", 1: "Kelainan gelombang ST-T", 2: "Hipertrofi ventrikel kiri"},
    "exng": {0: "Tidak", 1: "Ya"},
    "slp": {0: "Downsloping", 1: "Flat", 2: "Upsloping"},
    "caa": {0: "0 pembuluh", 1: "1 pembuluh", 2: "2 pembuluh", 3: "3 pembuluh"},
    "thall": {1: "Fixed defect", 2: "Normal", 3: "Reversible defect"},
}
KATEGORI = list(PILIHAN)
NUMERIK = {"age": "Usia (age)", "trtbps": "Tekanan darah (trtbps)", "chol": "Kolesterol (chol)",
           "thalachh": "Denyut jantung maksimum (thalachh)", "oldpeak": "Oldpeak"}
NAMA_KAT = {"sex": "Jenis kelamin (sex)", "cp": "Tipe nyeri dada (cp)", "fbs": "Gula darah puasa (fbs)", "restecg": "Resting ECG (restecg)",
            "exng": "Angina akibat olahraga (exng)", "slp": "Slope (slp)", "caa": "Jumlah pembuluh darah (caa)", "thall": "Thal (thall)"}


# =================================================================== DATA, PREPROCESSING, DAN MODEL
@st.cache_resource(show_spinner="Menyiapkan data dan model...")
def siapkan():
    # 1. Membaca data
    heart_awal = pd.read_csv(FOLDER / "heart.csv")
    spo2 = pd.read_csv(FOLDER / "o2Saturation.csv", header=None, names=["spo2"])
    spo2["spo2"] = pd.to_numeric(spo2["spo2"], errors="coerce"); spo2 = spo2.dropna()

    # 2. Preprocessing: hapus duplikat dan kode tidak valid (caa = 4, thall = 0)
    jumlah_duplikat = int(heart_awal.duplicated().sum())
    heart = heart_awal.drop_duplicates()
    jumlah_tidak_valid = int(((heart.caa == 4) | (heart.thall == 0)).sum())
    heart = heart[(heart.caa != 4) & (heart.thall != 0)].reset_index(drop=True)
    heart["target"] = heart["output"].map({0: "Tidak", 1: "Ya"})

    # 3. Pembagian data latih/uji dan hasil random forest dari R (set.seed(123))
    hasil_r = pd.read_excel(FOLDER / "hasil_r.xlsx", sheet_name="data")
    heart["split"] = hasil_r["split"].values
    heart["prob_rf"] = hasil_r["prob_rf_r"].values
    importance_df = pd.read_excel(FOLDER / "hasil_r.xlsx", sheet_name="importance")
    variabel_terpilih = importance_df["Variabel"].head(8).tolist()
    latih, uji = heart[heart.split == "train"], heart[heart.split == "test"]

    # 4. Regresi logistik (sama dengan glm di R, kategori acuan = kategori pertama)
    rumus = "output ~ " + " + ".join(f"C({v})" if v in KATEGORI else v for v in variabel_terpilih)
    model_lr = smf.glm(rumus, data=latih, family=sm.families.Binomial()).fit()
    prob_lr = model_lr.predict(uji).values

    # 5. Random forest Python (ntree = 500, mtry = 2) untuk memprediksi pasien baru
    model_rf = RandomForestClassifier(n_estimators=500, max_features=2, random_state=123).fit(latih[variabel_terpilih], latih["output"])

    # 6. Evaluasi (ambang 0,5)
    def evaluasi(aktual, prob):
        pred = (prob >= 0.5).astype(int)
        TP = int(((aktual == 1) & (pred == 1)).sum()); TN = int(((aktual == 0) & (pred == 0)).sum())
        FP = int(((aktual == 0) & (pred == 1)).sum()); FN = int(((aktual == 1) & (pred == 0)).sum())
        precision, recall = TP / (TP + FP), TP / (TP + FN)
        return {"Accuracy": (TP + TN) / len(aktual), "Precision": precision, "Recall": recall, "Specificity": TN / (TN + FP),
                "F1_Score": 2 * precision * recall / (precision + recall), "AUC": roc_auc_score(aktual, prob)}, \
               pd.DataFrame([[TN, FP], [FN, TP]], index=["Tidak", "Ya"], columns=["Tidak", "Ya"])

    hasil_lr, cm_lr = evaluasi(uji["output"].values, prob_lr)
    hasil_rf, cm_rf = evaluasi(uji["output"].values, uji["prob_rf"].values)
    hasil_perbandingan = pd.DataFrame([hasil_lr, hasil_rf], index=["Regresi Logistik", "Random Forest"])

    info = dict(awal=len(heart_awal), dup=jumlah_duplikat, invalid=jumlah_tidak_valid, akhir=len(heart),
                spo2=len(spo2), train=len(latih), test=len(uji))
    return heart, spo2, importance_df, variabel_terpilih, model_lr, model_rf, hasil_perbandingan, cm_lr, cm_rf, info, rumus


heart, spo2, importance_df, variabel_terpilih, model_lr, model_rf, hasil_perbandingan, cm_lr, cm_rf, info, rumus = siapkan()
heart_label = heart.copy()
for v in KATEGORI:
    heart_label[v] = heart[v].map(PILIHAN[v])
num = heart[list(NUMERIK)]
summary_heart = pd.DataFrame({"Mean": num.mean(), "Median": num.median(), "SD": num.std(), "Minimum": num.min(), "Maksimum": num.max()})
s = spo2["spo2"]
summary_spo2 = pd.DataFrame({"Nilai": [len(s), s.mean(), s.median(), s.std(), s.min(), s.quantile(.25), s.quantile(.75), s.max()]},
                            index=["Jumlah Data", "Mean", "Median", "Standar Deviasi", "Minimum", "Kuartil 1", "Kuartil 3", "Maksimum"])

uji = heart[heart.split == "test"]
y_uji = uji["output"].values
prob_lr_uji = model_lr.predict(uji).values
prob_rf_uji = uji["prob_rf"].values

# statistik kesesuaian model regresi logistik
G = model_lr.null_deviance - model_lr.deviance
db_G = int(model_lr.df_model)
p_G = __import__("scipy").stats.chi2.sf(G, db_G)
n_latih = model_lr.nobs
ll1, ll0 = model_lr.llf, model_lr.llnull
r2_mcf = 1 - ll1 / ll0
r2_cs = 1 - np.exp((2 / n_latih) * (ll0 - ll1))
r2_nk = r2_cs / (1 - np.exp((2 / n_latih) * ll0))


def nama_param(x):
    if x.startswith("C("):
        v, lv = x[2:].split(")[T.")
        return f"{v}: {PILIHAN[v][int(float(lv.rstrip(']')))]}"
    return x


ACUAN = {v: PILIHAN[v][min(PILIHAN[v])] for v in PILIHAN}
ci = model_lr.conf_int()
tab_par = pd.DataFrame({"B": model_lr.params, "SE": model_lr.bse, "Wald": (model_lr.params / model_lr.bse) ** 2,
                        "p-value": model_lr.pvalues, "OR": np.exp(model_lr.params),
                        "OR bawah": np.exp(ci[0]), "OR atas": np.exp(ci[1])}).drop("Intercept")
tab_par.index = [nama_param(i) for i in tab_par.index]

# =================================================================== HALAMAN
MENU = ["🏠 Dashboard", "📖 Kamus Data", "🗂️ Data Jantung", "📊 Analisis Jantung", "🤖 Modeling",
        "✅ Kesesuaian Model", "⚖️ Kinerja & Perbandingan", "🫁 Saturasi Oksigen", "🔍 Prediksi"]
h1, h2 = st.columns([3, 1], vertical_alignment="center")
h1.markdown('<div class="header"><h2>🫀 HEALTH DATA ANALYSIS</h2><p>Analisis data kesehatan menggunakan Regresi Logistik, '
            'Random Forest, dan analisis saturasi oksigen.</p></div>', unsafe_allow_html=True)
menu = h2.selectbox("📂 Pilih menu", MENU)

# ------------------------------------------------------------------- DASHBOARD
if menu == "🏠 Dashboard":
    k = st.columns(4)
    for kol, (j, v, w) in zip(k, [("Data Penyakit Jantung", len(heart), UNGU), ("Variabel Prediktor", 13, MERAH),
                                  ("Data Saturasi Oksigen", len(spo2), HIJAU), ("Model Klasifikasi", 2, JINGGA)]):
        kol.markdown(tile(j, v, w), unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        jml = heart["target"].value_counts().reindex(["Tidak", "Ya"])
        fig = go.Figure(go.Bar(x=jml.index, y=jml.values, marker_color=[HIJAU, MERAH], text=jml.values, textposition="outside", width=.5))
        fig.update_layout(xaxis_title="Risiko Tinggi", yaxis_title="Jumlah Data", yaxis_range=[0, jml.max() * 1.15])
        st.plotly_chart(gaya(fig, 400, "Distribusi Risiko Serangan Jantung"), **PLOT)
    with c2:
        st.markdown('<div class="judul">Informasi preprocessing</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="mono">Jumlah data awal heart        : {info["awal"]}\nData duplikat yang dihapus    : {info["dup"]}\n'
                    f'Data kode tidak valid dihapus : {info["invalid"]}\nJumlah data akhir heart       : {info["akhir"]}\n'
                    f'Jumlah data saturasi oksigen  : {info["spo2"]}\nJumlah data training          : {info["train"]}\n'
                    f'Jumlah data testing           : {info["test"]}</div>', unsafe_allow_html=True)
        st.markdown('<div class="box" style="margin-top:.5rem">Tidak = risiko rendah (output = 0); Ya = risiko tinggi (output = 1). '
                    'Data dibagi 80:20 per kelas.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------- KAMUS DATA
if menu == "📖 Kamus Data":
    st.markdown('<div class="judul">Keterangan variabel</div>', unsafe_allow_html=True)
    st.dataframe(kamus_data, hide_index=True, height=460, width="stretch")

# ------------------------------------------------------------------- DATA JANTUNG
if menu == "🗂️ Data Jantung":
    c1, c2 = st.columns([1.45, 1])
    with c1:
        a, b = st.columns(2)
        tampilan = a.radio("Tampilan kategori", ["Label teks", "Kode angka"], horizontal=True)
        filt = b.selectbox("Filter target", ["Semua", "Tidak", "Ya"])
        data_tampil = (heart_label if tampilan == "Label teks" else heart).drop(columns=["output", "split", "prob_rf"])
        if filt != "Semua":
            data_tampil = data_tampil[data_tampil["target"] == filt]
        st.dataframe(data_tampil, height=410, width="stretch")
    with c2:
        st.markdown('<div class="judul">Summary statistics variabel numerik</div>', unsafe_allow_html=True)
        st.dataframe(summary_heart.style.format("{:.3f}"), width="stretch")
        st.markdown('<div class="box">Mean, median, simpangan baku (SD), minimum, dan maksimum dari lima variabel numerik.</div>',
                    unsafe_allow_html=True)

# ------------------------------------------------------------------- ANALISIS JANTUNG
if menu == "📊 Analisis Jantung":
    c0, c1, c2, c3 = st.columns([0.7, 1, 1, 1])
    with c0:
        var_num = st.selectbox("Variabel numerik", list(NUMERIK), format_func=NUMERIK.get)
        jenis = st.radio("Jenis grafik", ["Boxplot", "Histogram"], horizontal=True)
        st.divider()
        var_kat = st.selectbox("Variabel kategorik", KATEGORI, format_func=NAMA_KAT.get)
        batang = st.radio("Tampilkan sebagai", ["Jumlah", "Proporsi"], horizontal=True)
    with c1:
        fig = go.Figure()
        for kls in ["Tidak", "Ya"]:
            nilai = heart.loc[heart.target == kls, var_num]
            if jenis == "Boxplot":
                fig.add_box(y=nilai, name=kls, marker_color=WARNA_TARGET[kls])
            else:
                fig.add_histogram(x=nilai, name=kls, marker_color=WARNA_TARGET[kls], opacity=.6, nbinsx=20)
        fig.update_layout(barmode="overlay", legend_title_text="Risiko Tinggi")
        st.plotly_chart(gaya(fig, 440, f"{var_num} berdasarkan target"), **PLOT)
    with c2:
        tb = pd.crosstab(heart_label[var_kat], heart_label["target"])
        if batang == "Proporsi":
            tb = tb.div(tb.sum(axis=1), axis=0)
        fig = go.Figure([go.Bar(x=tb.index, y=tb[k], name=k, marker_color=WARNA_TARGET[k]) for k in ["Tidak", "Ya"]])
        fig.update_layout(barmode="stack" if batang == "Proporsi" else "group", yaxis_title=batang, legend_title_text="Risiko Tinggi")
        st.plotly_chart(gaya(fig, 440, f"{var_kat} berdasarkan target"), **PLOT)
    with c3:
        kor = num.corr()
        fig = go.Figure(go.Heatmap(z=kor.values, x=kor.columns, y=kor.index, zmin=-1, zmax=1, text=kor.round(2).values,
                                   texttemplate="%{text}", colorscale=[[0, BIRU], [.5, "white"], [1, MERAH]]))
        st.plotly_chart(gaya(fig, 440, "Korelasi antarvariabel numerik"), **PLOT)

# ------------------------------------------------------------------- MODELING
if menu == "🤖 Modeling":
    sub = st.selectbox("Pilih bagian", ["Feature selection", "Perbandingan performa"], width=300)
    if sub == "Feature selection":
        c0, c1, c2 = st.columns([0.7, 1.4, 1.1])
        with c0:
            ukuran = st.radio("Ukuran importance", ["MeanDecreaseGini", "MeanDecreaseAccuracy"])
            jumlah = st.slider("Jumlah variabel ditampilkan", 3, 13, 8)
            st.caption("Model tetap memakai 8 variabel teratas menurut Mean Decrease Gini.")
        data_plot = importance_df.sort_values(ukuran, ascending=False).head(jumlah).iloc[::-1]
        with c1:
            fig = go.Figure(go.Bar(x=data_plot[ukuran], y=data_plot["Variabel"], orientation="h",
                                   marker_color=[UNGU if v in variabel_terpilih else "#c8c8c8" for v in data_plot["Variabel"]]))
            fig.update_layout(xaxis_title=ukuran)
            st.plotly_chart(gaya(fig, 420, "Feature Importance (ungu = dipakai model)"), **PLOT)
        with c2:
            st.dataframe(importance_df.head(jumlah).style.format({"MeanDecreaseGini": "{:.3f}", "MeanDecreaseAccuracy": "{:.3f}"}),
                         hide_index=True, width="stretch")
            st.markdown(f'<div class="box">Rumus model: <code>{rumus.replace("C(", "").replace(")", "")}</code></div>',
                        unsafe_allow_html=True)
    elif sub == "Perbandingan performa":
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.dataframe(hasil_perbandingan.style.format("{:.3f}"), width="stretch")
            st.markdown('<div class="judul">Metrik yang ditampilkan</div>', unsafe_allow_html=True)
            kotak = st.columns(3)
            metrik = [m for i, m in enumerate(hasil_perbandingan.columns) if kotak[i % 3].checkbox(m, True, key=f"cek_{m}")]
        with c2:
            fig = go.Figure()
            for m in hasil_perbandingan.index:
                nilai = hasil_perbandingan.loc[m, metrik] if metrik else []
                fig.add_bar(x=metrik, y=nilai, name=m, marker_color=WARNA_MODEL[m], text=[f"{x:.3f}" for x in nilai], textposition="outside")
            fig.update_layout(barmode="group", yaxis_range=[0, 1.1], xaxis_title="Metrik", yaxis_title="Nilai")
            st.plotly_chart(gaya(fig, 440, "Perbandingan Performa Model"), **PLOT)

# ------------------------------------------------------------------- KESESUAIAN MODEL (REGRESI LOGISTIK)
if menu == "✅ Kesesuaian Model":
    from scipy import stats as _st
    pil = st.selectbox("Pilih pengujian", ["Uji serentak", "Uji parsial", "Odds ratio", "Ringkasan"], width=300)

    if pil == "Uji serentak":
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.markdown(f'<div class="box"><b>Hipotesis</b><br>H₀: β₁ = β₂ = … = β<sub>{db_G}</sub> = 0 (tidak ada prediktor yang berpengaruh)<br>'
                        f'H₁: minimal ada satu βⱼ ≠ 0<br><b>Statistik uji:</b> G = −2 ln(L₀ / L₁) ~ χ²(db = {db_G})</div>', unsafe_allow_html=True)
            t = st.columns(3)
            t[0].markdown(tile("G", f"{G:.3f}", UNGU), unsafe_allow_html=True)
            t[1].markdown(tile(f"χ²(0,05; {db_G})", f"{_st.chi2.ppf(.95, db_G):.3f}", BIRU), unsafe_allow_html=True)
            t[2].markdown(tile("p-value", f"{p_G:.2e}", MERAH), unsafe_allow_html=True)
            tolak = p_G < .05
            st.markdown(f'<div class="box" style="margin-top:.5rem; border-left-color:{HIJAU if tolak else JINGGA}"><b>Keputusan:</b> '
                        + (f"G = {G:.3f} > χ² tabel sehingga H₀ ditolak. Minimal ada satu prediktor yang berpengaruh signifikan terhadap risiko serangan jantung."
                           if tolak else "H₀ gagal ditolak.") + '</div>', unsafe_allow_html=True)
        with c2:
            t = st.columns(3)
            t[0].markdown(tile("R² McFadden", f"{r2_mcf:.3f}", UNGU), unsafe_allow_html=True)
            t[1].markdown(tile("R² Cox–Snell", f"{r2_cs:.3f}", BIRU), unsafe_allow_html=True)
            t[2].markdown(tile("R² Nagelkerke", f"{r2_nk:.3f}", HIJAU), unsafe_allow_html=True)
            xs = np.linspace(0, max(G * 1.1, 60), 400)
            fig = go.Figure(go.Scatter(x=xs, y=_st.chi2.pdf(xs, db_G), fill="tozeroy", line_color=BIRU, name=f"χ²({db_G})"))
            fig.add_vline(x=_st.chi2.ppf(.95, db_G), line_dash="dash", line_color=JINGGA, annotation_text="χ² tabel")
            fig.add_vline(x=G, line_color=MERAH, line_width=3, annotation_text=f"G = {G:.1f}")
            st.plotly_chart(gaya(fig, 330, "Posisi statistik G pada distribusi χ²"), **PLOT)

    elif pil == "Uji parsial":
        c1, c2 = st.columns([1, 1.5])
        with c1:
            st.markdown('<div class="box"><b>Hipotesis</b><br>H₀: βⱼ = 0 (prediktor ke-j tidak berpengaruh)<br>H₁: βⱼ ≠ 0<br>'
                        '<b>Statistik uji:</b> W = (β̂ⱼ / SE)² ~ χ²(1)<br>Tolak H₀ jika p-value &lt; 0,05</div>', unsafe_allow_html=True)
            pilih = st.selectbox("Pilih prediktor", tab_par.index)
            r = tab_par.loc[pilih]; sig = r["p-value"] < .05
            st.markdown(f'<div class="box" style="border-left-color:{HIJAU if sig else JINGGA}"><b>{pilih}</b><br>'
                        f'B = {r.B:.4f}, SE = {r.SE:.4f}, W = {r.Wald:.3f}, p-value = {r["p-value"]:.4f}<br><b>Keputusan:</b> '
                        f'{"Tolak H₀, berpengaruh signifikan." if sig else "Gagal tolak H₀, tidak signifikan."}</div>', unsafe_allow_html=True)
        with c2:
            d = tab_par.sort_values("Wald")
            fig = go.Figure(go.Bar(x=d["Wald"], y=d.index, orientation="h", marker_color=[HIJAU if p < .05 else "#c8c8c8" for p in d["p-value"]],
                                   customdata=d["p-value"], hovertemplate="%{y}<br>W = %{x:.3f}<br>p = %{customdata:.4f}<extra></extra>"))
            fig.add_vline(x=_st.chi2.ppf(.95, 1), line_dash="dash", line_color=MERAH, annotation_text="χ²(0,05;1) = 3,84")
            st.plotly_chart(gaya(fig, 430, "Statistik uji parsial (hijau = signifikan)"), **PLOT)

    elif pil == "Odds ratio":
        c1, c2 = st.columns([1.5, 1])
        d = tab_par.sort_values("OR")
        with c1:
            fig = go.Figure(go.Scatter(x=d["OR"], y=d.index, mode="markers", marker=dict(size=12, color=[MERAH if p < .05 else "#aaa" for p in d["p-value"]]),
                                       error_x=dict(type="data", symmetric=False, array=d["OR atas"] - d["OR"], arrayminus=d["OR"] - d["OR bawah"], color="#bbb"),
                                       hovertemplate="%{y}<br>OR = %{x:.3f}<extra></extra>"))
            fig.add_vline(x=1, line_dash="dash", line_color=UNGU)
            fig.update_xaxes(type="log", title="Odds ratio (skala log) dan IK 95%")
            st.plotly_chart(gaya(fig, 440, "Odds ratio (merah = signifikan)"), **PLOT)
        with c2:
            pilih = st.selectbox("Pilih prediktor untuk ditafsirkan", d.index[::-1])
            r = tab_par.loc[pilih]; sig = r["p-value"] < .05
            if ":" in pilih:
                v = pilih.split(":")[0]
                teks = (f"Pasien dengan <b>{pilih}</b> memiliki odds risiko tinggi <b>{r.OR:.3f} kali</b> dibandingkan pasien "
                        f"dengan kategori acuan <b>{ACUAN[v]}</b>")
            else:
                teks = f"Setiap kenaikan satu satuan <b>{pilih}</b> mengalikan odds risiko tinggi sebesar <b>{r.OR:.3f}</b>"
            st.markdown(f'<div class="box" style="border-left-color:{HIJAU if sig else JINGGA}">{teks}, dengan prediktor lain dianggap tetap.<br>'
                        f'IK 95%: {r["OR bawah"]:.3f} – {r["OR atas"]:.3f}<br>'
                        f'{"Signifikan karena IK tidak memuat 1." if sig else "Tidak signifikan karena IK memuat 1."}</div>', unsafe_allow_html=True)

    else:  # Ringkasan
        t = st.columns(5)
        for kol, (j, v, w) in zip(t, [("Uji serentak G", f"{G:.3f}", UNGU), ("R² Nagelkerke", f"{r2_nk:.3f}", BIRU),
                                      ("Prediktor signifikan", f"{(tab_par['p-value'] < .05).sum()} dari {len(tab_par)}", HIJAU),
                                      ("AIC", f"{model_lr.aic:.2f}", JINGGA), ("Deviance residual", f"{model_lr.deviance:.2f}", MERAH)]):
            kol.markdown(tile(j, v, w), unsafe_allow_html=True)
        st.dataframe(tab_par[["B", "SE", "Wald", "p-value", "OR"]].style.format("{:.4f}")
                     .map(lambda x: "background-color: #e3f9f1" if x < .05 else "", subset=["p-value"]), height=395, width="stretch")

# ------------------------------------------------------------------- KINERJA DAN PERBANDINGAN
if menu == "⚖️ Kinerja & Perbandingan":
    from sklearn.metrics import roc_curve
    pil = st.selectbox("Pilih tampilan", ["Matriks konfusi", "Kurva ROC"], width=300)

    def evaluasi_ambang(prob, thr):
        pred = (prob >= thr).astype(int)
        TP = int(((y_uji == 1) & (pred == 1)).sum()); TN = int(((y_uji == 0) & (pred == 0)).sum())
        FP = int(((y_uji == 0) & (pred == 1)).sum()); FN = int(((y_uji == 1) & (pred == 0)).sum())
        bagi = lambda a, b: a / b if b else 0.0
        prec, rec = bagi(TP, TP + FP), bagi(TP, TP + FN)
        return dict(TN=TN, FP=FP, FN=FN, TP=TP, Accuracy=(TP + TN) / len(y_uji), Precision=prec, Recall=rec,
                    Specificity=bagi(TN, TN + FP), F1_Score=bagi(2 * prec * rec, prec + rec), AUC=roc_auc_score(y_uji, prob))

    if pil == "Matriks konfusi":
        thr = st.slider("Ambang klasifikasi (bawaan 0,5 sesuai output R)", 0.1, 0.9, 0.5, 0.05)
        c1, c2 = st.columns(2)
        for kol, (nama, prob, w) in zip([c1, c2], [("Regresi Logistik", prob_lr_uji, UNGU), ("Random Forest", prob_rf_uji, JINGGA)]):
            u = evaluasi_ambang(prob, thr)
            with kol:
                z = [[u["TN"], u["FP"]], [u["FN"], u["TP"]]]
                fig = go.Figure(go.Heatmap(z=z, x=["Tidak", "Ya"], y=["Tidak", "Ya"], text=z, texttemplate="%{text}",
                                           textfont=dict(size=26, color="#2d3436"), colorscale=[[0, "#f3f0ff"], [1, w]], showscale=False))
                fig.update_yaxes(autorange="reversed", title="Aktual"); fig.update_xaxes(title="Prediksi")
                st.plotly_chart(gaya(fig, 225, f"Confusion Matrix {nama}"), **PLOT)
                t = st.columns(3)
                for i, (m, wm) in enumerate([("Accuracy", UNGU), ("Precision", BIRU), ("Recall", MERAH),
                                             ("Specificity", HIJAU), ("F1_Score", JINGGA), ("AUC", "#636e72")]):
                    t[i % 3].markdown(tile(m, f"{u[m]:.3f}", wm), unsafe_allow_html=True)
        st.markdown('<p class="note">Baris = aktual, kolom = prediksi. Geser ambang untuk melihat perubahan evaluasi; AUC tidak bergantung pada ambang.</p>',
                    unsafe_allow_html=True)
    else:
        c1, c2 = st.columns([1.5, 1])
        with c1:
            thr = st.slider("Titik ambang pada kurva", 0.1, 0.9, 0.5, 0.05)
            fig = go.Figure()
            for nama, prob, w in [("Regresi Logistik", prob_lr_uji, UNGU), ("Random Forest", prob_rf_uji, JINGGA)]:
                fpr, tpr, _ = roc_curve(y_uji, prob); u = evaluasi_ambang(prob, thr)
                fig.add_scatter(x=fpr, y=tpr, name=f"{nama} (AUC {u['AUC']:.3f})", line=dict(color=w, width=3))
                fig.add_scatter(x=[1 - u["Specificity"]], y=[u["Recall"]], mode="markers", showlegend=False,
                                marker=dict(size=14, color=w, line=dict(width=2, color="white")))
            fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="#bbb"), showlegend=False)
            fig.update_layout(xaxis_title="1 − Specificity", yaxis_title="Sensitivity (Recall)")
            st.plotly_chart(gaya(fig, 390), **PLOT)
        with c2:
            st.markdown('<div class="box">Kurva ROC menggambarkan sensitivitas dan 1 − spesifisitas pada semua ambang. Semakin dekat kurva '
                        'ke pojok kiri atas, semakin baik model. AUC = 0,5 setara tebakan acak, AUC = 1 berarti sempurna.</div>', unsafe_allow_html=True)
            auc_lr, auc_rf = roc_auc_score(y_uji, prob_lr_uji), roc_auc_score(y_uji, prob_rf_uji)
            st.markdown(tile("AUC Regresi Logistik", f"{auc_lr:.3f}", UNGU), unsafe_allow_html=True)
            st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
            st.markdown(tile("AUC Random Forest", f"{auc_rf:.3f}", JINGGA), unsafe_allow_html=True)
            st.markdown(f'<div class="box" style="margin-top:.5rem; border-left-color:{HIJAU}">AUC kedua model berada pada rentang 0,8–0,9 '
                        f'sehingga keduanya tergolong baik dalam membedakan risiko tinggi dan risiko rendah. '
                        f'{"Regresi logistik" if auc_lr > auc_rf else "Random forest"} memiliki AUC sedikit lebih tinggi.</div>',
                        unsafe_allow_html=True)

# ------------------------------------------------------------------- SATURASI OKSIGEN
if menu == "🫁 Saturasi Oksigen":
    k = st.columns(4)
    for kol, (j, v, w) in zip(k, [("Jumlah Data", len(s), UNGU), ("Rata-rata", round(s.mean(), 2), MERAH),
                                  ("Median", round(s.median(), 2), HIJAU), ("Standar Deviasi", round(s.std(), 2), JINGGA)]):
        kol.markdown(tile(j, v, w), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([0.75, 1.55, 0.8, 0.65])
    with c1:
        st.markdown('<div class="judul">Statistik deskriptif</div>', unsafe_allow_html=True)
        st.dataframe(summary_spo2.style.format("{:.3f}"), width="stretch")
    with c2:
        a, b = st.columns([1.3, 1])
        bins = a.slider("Jumlah kelas histogram", 5, 40, 20)
        garis = b.checkbox("Tampilkan garis rata-rata", True)
        fig = go.Figure(go.Histogram(x=s, nbinsx=bins, marker_color=UNGU, opacity=.85))
        if garis:
            fig.add_vline(x=s.mean(), line_dash="dash", line_color=MERAH, line_width=2)
        fig.update_layout(xaxis_title="Saturasi Oksigen (%)", yaxis_title="Frekuensi")
        st.plotly_chart(gaya(fig, 345, "Distribusi Saturasi Oksigen"), **PLOT)
    with c3:
        fig = go.Figure(go.Box(y=s, name="", marker_color=UNGU, fillcolor="#a29bfe"))
        fig.update_layout(yaxis_title="Saturasi Oksigen (%)")
        st.plotly_chart(gaya(fig, 420, "Boxplot Saturasi Oksigen"), **PLOT)
    with c4:
        st.markdown('<div class="judul">Data saturasi oksigen</div>', unsafe_allow_html=True)
        st.dataframe(spo2.set_axis(range(1, len(spo2) + 1)), height=395, width="stretch")

# ------------------------------------------------------------------- PREDIKSI
if menu == "🔍 Prediksi":
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown('<div class="judul">Input karakteristik</div>', unsafe_allow_html=True)
        a, b, c = st.columns(3)
        age = a.number_input("Usia (tahun)", 1, 100, 54)
        trtbps = b.number_input("Tekanan darah (mm Hg)", 50, 250, 130)
        chol = c.number_input("Kolesterol (mg/dl)", 100, 600, 240)
        thalachh = a.number_input("Denyut jantung maks.", 60, 220, 150)
        oldpeak = b.number_input("Oldpeak (mm)", 0.0, 7.0, 1.0, 0.1)
        sex = c.selectbox("Jenis kelamin", list(PILIHAN["sex"]), format_func=PILIHAN["sex"].get)
        cp = a.selectbox("Tipe nyeri dada", list(PILIHAN["cp"]), format_func=PILIHAN["cp"].get)
        fbs = b.selectbox("Gula darah puasa", list(PILIHAN["fbs"]), format_func=PILIHAN["fbs"].get)
        restecg = c.selectbox("Hasil EKG istirahat", list(PILIHAN["restecg"]), format_func=PILIHAN["restecg"].get)
        exng = a.selectbox("Angina akibat olahraga", list(PILIHAN["exng"]), format_func=PILIHAN["exng"].get)
        slp = b.selectbox("Kemiringan segmen ST", list(PILIHAN["slp"]), format_func=PILIHAN["slp"].get)
        caa = c.selectbox("Jumlah pembuluh darah", list(PILIHAN["caa"]), format_func=PILIHAN["caa"].get)
        thall = a.selectbox("Hasil uji thalium", list(PILIHAN["thall"]), format_func=PILIHAN["thall"].get)
        model_pilih = b.selectbox("Pilih model", ["Regresi Logistik", "Random Forest"])
        c.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        tombol = c.button("Lakukan Prediksi", type="primary", width="stretch")
    if tombol:
        baru = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trtbps=trtbps, chol=chol, fbs=fbs, restecg=restecg,
                                  thalachh=thalachh, exng=exng, oldpeak=oldpeak, slp=slp, caa=caa, thall=thall)])
        if model_pilih == "Regresi Logistik":
            prob = float(model_lr.predict(baru).iloc[0])
        else:
            prob = float(model_rf.predict_proba(baru[variabel_terpilih])[0, 1])
        st.session_state["hasil"] = (prob, model_pilih)
    with c2:
        st.markdown('<div class="judul">Hasil prediksi</div>', unsafe_allow_html=True)
        if "hasil" in st.session_state:
            prob, nama = st.session_state["hasil"]
            tinggi = prob >= .5
            a, b = st.columns(2)
            a.markdown(tile("Kategori Hasil", "⚠️ Risiko tinggi" if tinggi else "✅ Risiko rendah", MERAH if tinggi else HIJAU),
                       unsafe_allow_html=True)
            b.markdown(tile(f"Probabilitas Risiko Tinggi · {nama}", f"{prob * 100:.2f}%", UNGU), unsafe_allow_html=True)
            fig = go.Figure(go.Indicator(mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"size": 36}},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": MERAH if tinggi else HIJAU},
                                                "steps": [{"range": [0, 50], "color": "#d1f2eb"}, {"range": [50, 100], "color": "#ffe0e6"}],
                                                "threshold": {"line": {"color": UNGU, "width": 4}, "value": 50}}))
            fig.update_layout(height=250, margin=dict(l=30, r=30, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, **PLOT)
        else:
            st.markdown(tile("Kategori Hasil", "Klik 'Lakukan Prediksi'", "#b2bec3"), unsafe_allow_html=True)
        st.markdown('<p class="note">Hasil klasifikasi merupakan keluaran model penelitian dan bukan diagnosis medis.</p>',
                    unsafe_allow_html=True)
