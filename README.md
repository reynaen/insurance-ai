# InsureAI — Prediksi Biaya Asuransi Kesehatan

**UTS Praktikum Kecerdasan Buatan | Semester Genap 2025/2026**

Aplikasi web Machine Learning untuk memprediksi biaya asuransi kesehatan menggunakan 5 algoritma ML dengan analisis komparatif.

---

## 📋 Informasi Proyek

| Item | Detail |
|------|--------|
| Mata Kuliah | Praktikum Kecerdasan Buatan |
| Semester | 4 (Genap) 2025/2026 |
| Topik | Prediksi Biaya Asuransi Kesehatan |
| Dataset | Medical Cost Personal Dataset (Kaggle) |
| Target | `charges` (biaya asuransi dalam USD) |

---

## 🤖 Algoritma yang Digunakan

| No | Algoritma | Library | Metrik |
|----|-----------|---------|--------|
| 1 | Linear Regression | scikit-learn | MAE, RMSE, R² |
| 2 | Artificial Neural Network (ANN) | TensorFlow/Keras | MAE, RMSE, Loss Curve |
| 3 | RNN / LSTM | TensorFlow/Keras | MAE, RMSE, MAPE |
| 4 | K-Means Clustering | scikit-learn | Inertia, Silhouette |
| 5 | Backpropagation (manual) | NumPy | Loss, Convergence |

---

## 📊 Hasil Evaluasi Model

| Model | MAE | RMSE | R² Score | MAPE |
|-------|-----|------|----------|------|
| Linear Regression | 4,174.97 | 5,809.62 | 0.7826 | 46.66% |
| ANN | 2,536.43 | 4,586.25 | 0.8645 | 28.79% |
| **RNN/LSTM** ★ | **2,644.81** | **4,341.28** | **0.8786** | 34.22% |
| K-Means | — | — | — | Silhouette: 0.2085 |
| Backpropagation | 2,974.91 | 5,040.51 | 0.8363 | 34.05% |

> **Model Terbaik: RNN/LSTM** dengan R² = 0.8786

---

## 🗂️ Struktur Repository

```
insurance-app/
├── data/
│   └── insurance.csv          # Dataset (1,338 records)
├── models/                    # Trained models (.keras, .pkl)
├── notebooks/                 # Jupyter Notebook EDA & Training
├── app/
│   ├── static/
│   │   ├── css/style.css
│   │   ├── js/
│   │   └── plots/             # Generated visualizations
│   ├── templates/             # HTML templates (Jinja2)
│   └── app.py                 # Flask application
├── train_models.py            # Model training script
├── requirements.txt
├── Procfile
└── README.md
```

---

## 🚀 Cara Instalasi & Menjalankan

### Prerequisites
- Python 3.9+
- pip

### Langkah Instalasi

```bash
# 1. Clone repository
git clone https://github.com/reynaen/insurance-ai.git
cd insurance-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train models (jika diperlukan)
python train_models.py

# 4. Jalankan aplikasi
cd app
python app.py
```

Buka browser ke `http://localhost:5000`

### Deployment (Railway/Render)

```bash
# Menggunakan Gunicorn
gunicorn app:app --bind 0.0.0.0:$PORT
```

---

## 🔗 Links

- **Demo Aplikasi**: https://insureai.my.id *(deploy setelah submission)*
- **Repository GitHub**: https://github.com/reynaen/insurance-ai
- **Video YouTube**: https://youtube.com/... *(upload setelah submission)*
- **Laporan PDF**: docs/laporan_uts.pdf

---

## 📦 Dataset

- **Sumber**: [Medical Cost Personal Dataset — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)
- **Lisensi**: CC0: Public Domain
- **Records**: 1,338 baris, 7 kolom
- **Fitur**: age, sex, bmi, children, smoker, region → **charges** (target)

---

## 🛠️ Tech Stack

- **Backend**: Python 3.12, Flask
- **ML**: TensorFlow/Keras, scikit-learn, NumPy, Pandas
- **Visualisasi**: Matplotlib, Seaborn, Chart.js
- **Frontend**: HTML5, CSS3 (custom), JavaScript
- **Deploy**: Railway / Render + domain .my.id

---

*Dibuat untuk UTS Praktikum Kecerdasan Buatan — Teknik Informatika 2025/2026*
