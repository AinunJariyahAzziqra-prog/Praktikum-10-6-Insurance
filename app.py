import streamlit as st
import pandas as pd
import joblib
import json
import os

# Konfigurasi halaman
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

# 1. Memuat model menggunakan caching
@st.cache_resource
def load_model():
    return joblib.load("model/insurance_pipeline.joblib")

# 2. Memuat informasi evaluasi
@st.cache_data
def load_metrics():
    with open("model/metrics.json", "r") as file:
        return json.load(file)

# 3. Memeriksa keberadaan file model
model_path = "model/insurance_pipeline.joblib"
metrics_path = "model/metrics.json"

if not os.path.exists(model_path) or not os.path.exists(metrics_path):
    st.error(
        "File model tidak ditemukan. Jalankan train_model.py terlebih dahulu."
    )
    st.stop()

# 4. Memuat model dan informasi
try:
    model = load_model()
    info = load_metrics()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.divider()

# 5. Form input pengguna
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
        step=0.1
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

    submit = st.form_submit_button("Prediksi Biaya Asuransi")

# 6. Validasi dan proses prediksi
if submit:

    if age <= 0 or bmi <= 0 or children < 0:
        st.error("Input tidak valid. Periksa kembali data Anda.")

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
            hasil = model.predict(data_baru)[0]

            if not pd.notna(hasil) or hasil < 0:
                st.error("Prediksi menghasilkan nilai yang tidak valid.")

            else:
                st.success("Prediksi berhasil dilakukan!")

                st.metric(
                    label="Prediksi Biaya Asuransi",
                    value=f"${hasil:,.2f}"
                )

                st.write("### Data yang Diproses")
                st.dataframe(data_baru, use_container_width=True)

        except Exception as e:
            st.error(f"Terjadi kesalahan saat prediksi: {e}")

st.divider()

# 7. Informasi model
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

# 8. Hasil evaluasi
st.subheader("Evaluasi Model")

c1, c2, c3 = st.columns(3)

c1.metric("MAE", f'{info["MAE"]:,.2f}')
c2.metric("RMSE", f'{info["RMSE"]:,.2f}')
c3.metric("R²", f'{info["R2"]:.4f}')

# 9. Visualisasi metrik
st.write("### Visualisasi Evaluasi")

grafik = pd.DataFrame({
    "Metrik": ["MAE", "RMSE"],
    "Nilai": [info["MAE"], info["RMSE"]]
})

st.bar_chart(grafik, x="Metrik", y="Nilai")

st.caption(
    "MAE dan RMSE menunjukkan besar kesalahan prediksi. "
    "Semakin kecil nilainya semakin baik. "
    "Nilai R² yang semakin mendekati 1 menunjukkan kemampuan "
    "model menjelaskan variasi target yang semakin baik."
)

st.divider()

# 10. Informasi versi library
st.subheader("Versi Library")

st.json(info["versi_library"])

st.caption("Proyek Praktikum 10.6 - Prediksi Biaya Asuransi")
