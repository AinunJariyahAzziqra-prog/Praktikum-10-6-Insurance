
import streamlit as st
import pandas as pd
import joblib
import json
import os
import math

# ==========================================
# 1. KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Prediksi Biaya Asuransi",
    page_icon="",
    layout="centered"
)

st.title("Prediksi Biaya Asuransi Kesehatan")

st.write(
    "Aplikasi ini digunakan untuk memprediksi biaya asuransi "
    "kesehatan menggunakan algoritma Linear Regression."
)

# ==========================================
# 2. LOKASI FILE
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "insurance_pipeline.joblib"
)

METRICS_PATH = os.path.join(
    BASE_DIR,
    "model",
    "metrics.json"
)

# ==========================================
# 3. MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r") as file:
        return json.load(file)


# Memeriksa keberadaan file
if not os.path.exists(MODEL_PATH):
    st.error("File model tidak ditemukan.")
    st.stop()

if not os.path.exists(METRICS_PATH):
    st.error("File metrics.json tidak ditemukan.")
    st.stop()

# Memuat model dan informasi evaluasi
try:
    model = load_model()
    info = load_metrics()

except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.divider()

# ==========================================
# 4. FORM INPUT PENGGUNA
# ==========================================

st.subheader("Masukkan Data Pengguna")

with st.form("form_prediksi"):

    age = st.number_input(
        "Usia",
        min_value=18,
        max_value=100,
        value=30,
        step=1
    )

    sex = st.selectbox(
        "Jenis Kelamin",
        ["male", "female"]
    )

    bmi = st.number_input(
        "BMI (Indeks Massa Tubuh)",
        min_value=1.0,
        max_value=100.0,
        value=25.0,
        step=0.1,
        format="%.2f"
    )

    children = st.number_input(
        "Jumlah Anak",
        min_value=0,
        max_value=10,
        value=1,
        step=1
    )

    smoker = st.selectbox(
        "Status Merokok",
        ["no", "yes"]
    )

    region = st.selectbox(
        "Wilayah",
        ["southwest", "southeast", "northwest", "northeast"]
    )

    submit = st.form_submit_button(
        "Prediksi Biaya Asuransi"
    )

# ==========================================
# 5. VALIDASI DAN PREDIKSI
# ==========================================

if submit:

    if age < 18 or bmi <= 0 or children < 0:
        st.error(
            "Input tidak valid. Periksa kembali data Anda."
        )

    else:

        data_baru = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region
        }])

        try:
            # Melakukan prediksi menggunakan pipeline
            hasil = float(model.predict(data_baru)[0])

            # Memeriksa hasil prediksi
            if not math.isfinite(hasil):

                st.error(
                    "Model menghasilkan nilai yang tidak valid."
                )

            else:

                st.success(
                    "Prediksi berhasil dilakukan!"
                )

                if hasil >= 0:

                    st.metric(
                        label="Prediksi Biaya Asuransi",
                        value=f"${hasil:,.2f}"
                    )

                else:

                    st.warning(
                        "Model menghasilkan estimasi negatif. "
                        "Nilai ini merupakan keterbatasan Linear "
                        "Regression dan bukan biaya asuransi aktual."
                    )

                    st.write(
                        f"Prediksi mentah model: ${hasil:,.2f}"
                    )

                # Menampilkan data pengguna
                st.write("### Data yang Diproses")

                st.dataframe(
                    data_baru,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat prediksi: {e}"
            )

st.divider()

# ==========================================
# 6. INFORMASI MODEL
# ==========================================

st.subheader("Informasi Model")

col1, col2 = st.columns(2)

with col1:

    st.write("**Algoritma**")
    st.write(info["algoritma"])

    st.write("**Dataset**")
    st.write(info["dataset"])

    st.write("**Jumlah Data**")
    st.write(info["jumlah_data"])

with col2:

    st.write("**Jumlah Fitur**")
    st.write(len(info["fitur"]))

    st.write("**Pembagian Data**")
    st.write(info["pembagian_data"])

    st.write("**Target**")
    st.write(info["target"])

# ==========================================
# 7. EVALUASI MODEL
# ==========================================

st.subheader("Evaluasi Model")

c1, c2, c3 = st.columns(3)

c1.metric(
    "MAE",
    f'{info["MAE"]:,.2f}'
)

c2.metric(
    "RMSE",
    f'{info["RMSE"]:,.2f}'
)

c3.metric(
    "R²",
    f'{info["R2"]:.4f}'
)

# ==========================================
# 8. VISUALISASI EVALUASI
# ==========================================

st.write("### Visualisasi Evaluasi")

grafik = pd.DataFrame({
    "Metrik": ["MAE", "RMSE"],
    "Nilai": [
        info["MAE"],
        info["RMSE"]
    ]
})

st.bar_chart(
    grafik,
    x="Metrik",
    y="Nilai"
)

st.caption(
    "MAE dan RMSE menunjukkan besar kesalahan prediksi. "
    "Semakin kecil nilainya semakin baik. "
    "Nilai R² yang semakin mendekati 1 menunjukkan kemampuan "
    "model menjelaskan variasi target yang semakin baik."
)

st.divider()

# ==========================================
# 9. VERSI LIBRARY
# ==========================================

st.subheader("Versi Library")

st.json(info["versi_library"])

st.caption(
    "Proyek Praktikum 10.6 - Prediksi Biaya Asuransi"
)
