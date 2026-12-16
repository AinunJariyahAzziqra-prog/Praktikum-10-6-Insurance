import os
import json
import pandas as pd
import numpy as np
import sklearn
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Membuat folder model
os.makedirs("model", exist_ok=True)

# 2. Load dataset
df = pd.read_csv("insurance.csv")

print("=== INFORMASI DATASET ===")
print("Ukuran awal:", df.shape)
print(df.head())

# 3. Membersihkan dataset
df = df.drop_duplicates()
df = df.dropna()

print("\nUkuran setelah pembersihan:", df.shape)

# 4. Menentukan fitur dan target
fitur = ["age", "sex", "bmi", "children", "smoker", "region"]
target = "charges"

X = df[fitur]
y = df[target]

# 5. Menentukan kolom numerik dan kategorikal
numerik = ["age", "bmi", "children"]
kategorikal = ["sex", "smoker", "region"]

# 6. Membuat preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("numerik", StandardScaler(), numerik),
        ("kategorikal", OneHotEncoder(handle_unknown="ignore"), kategorikal)
    ]
)

# 7. Membuat pipeline regresi
pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", LinearRegression())
])

# 8. Membagi data latih dan data uji
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nJumlah data latih:", len(X_train))
print("Jumlah data uji:", len(X_test))

# 9. Melatih model
pipeline.fit(X_train, y_train)

# 10. Melakukan prediksi
y_pred = pipeline.predict(X_test)

# 11. Evaluasi model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n=== HASIL EVALUASI MODEL ===")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# 12. Menyimpan pipeline menggunakan Joblib
joblib.dump(pipeline, "model/insurance_pipeline.joblib")

# 13. Menyimpan informasi model dan library
informasi = {
    "dataset": "Medical Cost Personal Dataset",
    "algoritma": "Linear Regression",
    "target": target,
    "fitur": fitur,
    "jumlah_data": len(df),
    "data_latih": len(X_train),
    "data_uji": len(X_test),
    "pembagian_data": "80:20",
    "random_state": 42,
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2),
    "versi_library": {
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__
    }
}

with open("model/metrics.json", "w") as file:
    json.dump(informasi, file, indent=4)

print("\nModel berhasil disimpan!")
print("Lokasi: model/insurance_pipeline.joblib")
print("Informasi: model/metrics.json")
