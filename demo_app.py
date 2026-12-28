from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/knn_pipeline.joblib")
FEATURES = ["variance", "skewness", "curtosis", "entropy"]

st.set_page_config(page_title="ML02 - Phân loại tiền giấy (KNN)", layout="centered")
st.title("Phân loại mẫu tiền giấy bằng KNN")
st.caption("Đồ án cơ sở ngành ML02 — Mô hình KNN (StandardScaler + Euclidean) trên 4 đặc trưng biến đổi Wavelet")

if not MODEL_PATH.exists():
    st.warning("Chưa tìm thấy tệp mô hình `models/knn_pipeline.joblib`. Vui lòng chạy `python main.py` trước.")
    st.stop()

model = joblib.load(MODEL_PATH)

col1, col2 = st.columns(2)
with col1:
    variance = st.number_input("Variance (Phương sai)", value=3.6216, format="%.4f", step=0.1)
    curtosis = st.number_input("Curtosis (Độ nhọn)", value=-2.8073, format="%.4f", step=0.1)
with col2:
    skewness = st.number_input("Skewness (Độ lệch)", value=8.6661, format="%.4f", step=0.1)
    entropy = st.number_input("Entropy", value=-0.44699, format="%.4f", step=0.1)

if st.button("Dự đoán", type="primary"):
    sample = pd.DataFrame([[variance, skewness, curtosis, entropy]], columns=FEATURES)
    pred = int(model.predict(sample)[0])
    proba = model.predict_proba(sample)[0]

    label_text = f"Lớp {pred}"
    st.subheader(f"Kết quả dự đoán: {label_text}")
    m1, m2 = st.columns(2)
    m1.metric("Xác suất Lớp 0", f"{proba[0]:.2%}")
    m2.metric("Xác suất Lớp 1", f"{proba[1]:.2%}")
    st.success(f"Mẫu đầu vào được phân loại vào **{label_text}** với xác suất **{proba[pred]:.2%}**.")
