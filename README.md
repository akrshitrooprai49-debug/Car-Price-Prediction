# 🚗 Car Price Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

A complete, end-to-end machine learning project that predicts the resale price
of a used car from its specifications (brand, age, mileage, engine, fuel type,
and more) — including data preprocessing, exploratory data analysis, model
training/comparison, hyperparameter tuning, and an interactive Streamlit web app.

---

## 📖 Project Overview

Buying or selling a used car often comes down to guesswork. This project
builds a regression pipeline that learns from historical car listings to
estimate a fair resale price, and wraps it in a clean, interactive web
application so anyone can get an instant estimate.

The project follows a standard, production-style ML workflow:

```
Raw Data → Cleaning → Feature Engineering → Encoding/Scaling →
Model Training & Comparison → Hyperparameter Tuning → Persistence → Web App
```

---

## ✨ Features

- 🧹 **Robust preprocessing** — missing values, duplicates, incorrect
  datatypes, outliers, and feature engineering (car age, usage intensity, etc.)
- 📊 **In-depth EDA notebook** — distributions, correlation heatmap, pair
  plots, boxplots, scatter plots, and feature importance, each explained
- 🤖 **Four regression models compared** — Linear Regression, Decision Tree,
  Random Forest, Gradient Boosting
- 🎯 **Hyperparameter tuning** via `GridSearchCV` on the best-performing model
- 📈 **Full evaluation suite** — MAE, MSE, RMSE, R², cross-validation,
  learning curves, residual plots, prediction-vs-actual plots
- 💾 **Model persistence** with Joblib — retrain once, predict instantly
- 🖥️ **Polished Streamlit app** — sidebar inputs, validation, reset button,
  confidence messaging, and live model insight charts
- 🧱 **Modular, PEP8-compliant codebase** split across `src/` modules

---

## 📁 Folder Structure

```
Car-Price-Prediction/
│
├── data/
│   └── car_data.csv              # Dataset (synthetic, CarDekho-style schema)
│
├── notebooks/
│   ├── EDA.ipynb                 # Exploratory Data Analysis (executed, with outputs)
│   └── figures/                  # Auto-generated diagnostic plots from training
│
├── models/
│   ├── model.pkl                 # Final tuned model
│   ├── scaler.pkl                # Fitted StandardScaler
│   ├── label_encoders.pkl        # Fitted LabelEncoders per categorical column
│   ├── feature_columns.pkl       # Exact feature order expected by the model
│   ├── model_comparison.csv/.pkl # Model comparison table
│   └── model_metadata.pkl        # Best model name, params, and metrics
│
├── src/
│   ├── preprocess.py             # Cleaning, feature engineering, encoding, scaling
│   ├── train_model.py            # Trains, compares, tunes, evaluates, saves models
│   ├── predict.py                # Loads artifacts and predicts on new input
│   └── utils.py                  # Shared helpers (paths, logging, formatting)
│
├── app.py                        # Streamlit web application
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/Car-Price-Prediction.git
cd Car-Price-Prediction
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 🧾 Requirements

- Python 3.12+
- pandas, numpy, scikit-learn
- matplotlib, seaborn
- joblib
- streamlit
- jupyter / nbformat (for the EDA notebook)

All pinned in [`requirements.txt`](requirements.txt).

---

## ▶️ How to Run

### Step 1 — Train the model
This runs the full preprocessing → training → tuning → evaluation → saving
pipeline, and writes diagnostic plots to `notebooks/figures/`.

```bash
python src/train_model.py
```

### Step 2 — (Optional) Explore the data
```bash
jupyter notebook notebooks/EDA.ipynb
```

### Step 3 — Launch the web app
```bash
streamlit run app.py
```

Then open the URL shown in the terminal (typically `http://localhost:8501`).

### Step 4 — (Optional) Predict from the command line
```bash
python src/predict.py
```

> 💡 **Note on the dataset:** `data/car_data.csv` included here is a
> realistically generated dataset that mirrors the structure and statistical
> patterns of the well-known [CarDekho used-car dataset on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho).
> To use the real CarDekho data instead, download it from Kaggle, rename the
> file to `car_data.csv`, and place it in the `data/` folder — the pipeline
> in `src/preprocess.py` expects the same column names (`name`, `year`,
> `selling_price`, `km_driven`, `fuel`, `seller_type`, `transmission`,
> `owner`, `mileage`, `engine`, `max_power`, `seats`).

---

## 🧠 Model Performance

Four models were trained and compared on the same 80/20 train-test split
(5-fold cross-validated):

| Model              |     MAE (₹) |    RMSE (₹) |    R² Score | CV R² (mean ± std) |
|--------------------|------------:|------------:|------------:|:-------------------:|
| **Gradient Boosting** | **31,684** | **49,867** | **0.9503**  | 0.9539 ± 0.0023 |
| Random Forest       |      38,017 |      60,132 |      0.9277 | 0.9350 ± 0.0024 |
| Decision Tree       |      45,183 |      74,714 |      0.8884 | 0.8945 ± 0.0061 |
| Linear Regression   |      89,171 |     121,938 |      0.7027 | 0.7114 ± 0.0161 |

**Gradient Boosting** was selected as the best model and further tuned with
`GridSearchCV`, achieving an **R² of ~0.95** on the held-out test set. See
`notebooks/figures/` for the full diagnostic plots (model comparison,
feature importance, residuals, prediction-vs-actual, and learning curve).

---

## 💡 Example Prediction

```python
from src.predict import CarPricePredictor

predictor = CarPricePredictor()

sample_car = {
    "brand": "Maruti",
    "year": 2019,
    "km_driven": 45000,
    "fuel": "Petrol",
    "seller_type": "Individual",
    "transmission": "Manual",
    "owner": "First Owner",
    "mileage": 20.5,
    "engine": 1197,
    "max_power": 82.0,
    "seats": 5,
}

result = predictor.predict(sample_car)
print(result["formatted_price"])   # e.g. "₹3.49 Lakh"
```

---

## 🖼️ Screenshots

> Add your own screenshots after running the app locally:

```
docs/screenshot_home.png
docs/screenshot_prediction.png
docs/screenshot_insights.png
```

`streamlit run app.py` → sidebar inputs → **Predict Price** → estimated
price card with confidence message and model insight tabs.

---

## 🛠️ Technologies Used

| Category            | Tools |
|----------------------|-------|
| Language              | Python 3.12+ |
| Data Handling          | Pandas, NumPy |
| Machine Learning       | Scikit-learn |
| Visualization          | Matplotlib, Seaborn |
| Model Persistence      | Joblib |
| Web App                | Streamlit |
| Notebook               | Jupyter |

---

## 🚀 Future Improvements

- Integrate the real CarDekho / Kaggle dataset for production-grade accuracy
- Add SHAP-based explainability to the Streamlit app
- Deploy to Streamlit Community Cloud / Docker / AWS
- Add automated tests (pytest) and CI (GitHub Actions)
- Support batch predictions via CSV upload
- Add a REST API (FastAPI) alongside the Streamlit UI

---

## 👤 Author

**Your Name**
- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-profile](https://linkedin.com/in/your-profile)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
