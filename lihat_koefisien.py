
import joblib
import pandas as pd

# Memuat model
pipeline = joblib.load("model/insurance_pipeline.joblib")

# Data pelanggan
data = pd.DataFrame([{
    "age": 20,
    "sex": "female",
    "bmi": 25,
    "children": 0,
    "smoker": "no",
    "region": "southeast"
}])

# Mengambil preprocessing dan model
preprocessor = pipeline[:-1]
model = pipeline.steps[-1][1]

# Melakukan preprocessing
X = preprocessor.transform(data)

if hasattr(X, "toarray"):
    X = X.toarray()

fitur = preprocessor.get_feature_names_out()

# Menghitung kontribusi setiap fitur
print("=== PERHITUNGAN BIAYA ASURANSI ===")
print(f"Intercept = {model.intercept_:.6f}")

total = float(model.intercept_)

for nama, nilai, koef in zip(fitur, X[0], model.coef_):
    kontribusi = nilai * koef
    total += kontribusi

    print(f"\nFitur       : {nama}")
    print(f"Nilai input : {nilai:.6f}")
    print(f"Koefisien   : {koef:.6f}")
    print(f"Perhitungan : {nilai:.6f} x {koef:.6f}")
    print(f"Kontribusi  : {kontribusi:.6f}")

print("\n=== HASIL AKHIR ===")
print(f"Perhitungan manual : {total:.2f}")
print(f"Prediksi pipeline  : {pipeline.predict(data)[0]:.2f}")
