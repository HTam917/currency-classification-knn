# Phân loại mẫu tiền giấy bằng KNN và đối chứng cây quyết định

Dự án triển khai bài toán phân loại nhị phân trên tập dữ liệu **Banknote Authentication (UCI #00267)** với 4 đặc trưng trích xuất từ biến đổi Wavelet (`variance`, `skewness`, `curtosis`, `entropy`), so sánh mô hình **K-Nearest Neighbors (KNN)** (chuẩn hóa `StandardScaler` trong `Pipeline`) với **Decision Tree**.

## Cấu trúc thư mục

- `data/banknote_authentication.csv`: Tập dữ liệu đầu vào (1.372 mẫu, 5 cột).
- `models/knn_pipeline.joblib`: Pipeline KNN tối ưu đã lưu.
- `outputs/`: Các bảng kết quả CSV, biểu đồ phân tích/đánh giá và ảnh chụp màn hình Demo.
- `main.py`: Tải dữ liệu, EDA, chia tập phân tầng 60/20/20, khảo sát `k`, huấn luyện đối chứng, tính tay KNN và tự kiểm tra (`assert`).
- `demo_app.py`: Ứng dụng web Demo tương tác bằng Streamlit.

## Hướng dẫn tái lập kết quả (Windows PowerShell)

1. Tạo và kích hoạt môi trường ảo `.venv`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Cài đặt thư viện phụ thuộc:

```powershell
pip install -r requirements.txt
playwright install chromium
```

3. Chạy thực nghiệm trọn gói (tạo dữ liệu, mô hình và các kết quả trong `outputs/`):

```powershell
python main.py
```

4. Chạy ứng dụng Demo Streamlit:

```powershell
streamlit run demo_app.py
```
