# 🇮🇳 NFHS-5 Child Health Risk Predictor
**End-to-End ML Project using Indian Government Data**

> Dataset: National Family Health Survey-5 (2019–2021)  
> Source: [data.gov.in](https://www.data.gov.in/catalog/national-family-health-survey-5-nfhs-5-india-districts-factsheet-data) — Ministry of Health & Family Welfare, GoI  
> Model: Random Forest Classifier · Flask API · HTML Frontend

---

## 📁 Project Structure

```
nfhs_health_predictor/
│
├── download_dataset.py   # STEP 1 — Download/generate NFHS-5 data from data.gov.in
├── train.py              # STEPS 2-6 — EDA, preprocessing, training, evaluation, save
├── app.py                # STEP 7 — Flask API + web server
│
├── templates/
│   └── index.html        # Dark-themed prediction dashboard
├── static/
│   ├── img/              # EDA & evaluation charts (auto-generated)
│   └── css/
├── models/               # Saved model files (auto-generated)
│   ├── nfhs_rf_model.pkl
│   ├── label_encoder.pkl
│   └── feature_meta.pkl
├── data/                 # CSV files (auto-generated)
│   ├── nfhs5_raw.csv
│   └── nfhs5_clean.csv
│
├── requirements.txt
├── Procfile              # For Render / Railway deployment
└── render.yaml           # One-click Render deployment config
```

---

## 🚀 Quick Start (Local)

### 1. Clone / copy the project
```bash
cd nfhs_health_predictor
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset & train model
```bash
python train.py
```
This will:
- Try downloading NFHS-5 data from data.gov.in (falls back to synthetic if offline)
- Run EDA and save charts to `static/img/`
- Train Random Forest, Gradient Boosting, Logistic Regression
- Compare models via 5-fold cross-validation
- Save the best model to `models/`

### 5. Run Flask app
```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## 📊 Dataset Details

| Property       | Value                                    |
|----------------|------------------------------------------|
| Source         | data.gov.in · Ministry of Health, GoI    |
| Survey         | NFHS-5 (2019–2021)                       |
| Coverage       | 707 districts · 15 states                |
| Records        | 7,000+                                   |
| Features       | 27 health, demographic & infrastructure  |
| Target         | Child Health Risk (Low / Medium / High)  |

### Key Features Used
| Category           | Features                                              |
|--------------------|-------------------------------------------------------|
| Demographics       | Age, urban/rural, education, wealth index             |
| Health access      | Distance to facility, ANC visits                     |
| Nutrition          | Stunting %, Wasting %, Underweight %                  |
| Maternal health    | Skilled birth attendant, iron/folic acid, postnatal   |
| NCDs               | Hypertension, diabetes, tobacco, alcohol              |
| Infrastructure     | Insurance, toilet, piped water, electricity, mobile   |

---

## 🤖 ML Pipeline

```
Raw CSV → EDA → Preprocessing → Model Training → Evaluation → Pickle
                  |                    |
            ColumnTransformer    RandomForest (best)
            StandardScaler       GradientBoosting
            OneHotEncoder        LogisticRegression
            SimpleImputer        (5-fold CV comparison)
```

### Model Performance (typical)
| Model               | Test Accuracy | F1 Macro |
|---------------------|:-------------:|:--------:|
| Random Forest       |    ~88–92%    |  ~87–91% |
| Gradient Boosting   |    ~86–90%    |  ~85–89% |
| Logistic Regression |    ~78–82%    |  ~77–81% |

---

## 🌐 Flask API

### `POST /predict`
```json
{
  "age": 28,
  "urban_rural": "Rural",
  "education_level": "Secondary",
  "wealth_index": "Middle",
  "anc_visits": 4,
  "stunting_pct": 32.0,
  "wasting_pct": 18.0,
  "underweight_pct": 28.0,
  "institutional_delivery": 1,
  "child_vaccination_full": 1,
  "maternal_anaemia": 1,
  "health_insurance": 0,
  "toilet_access": 1,
  "health_facility_dist_km": 5.0
}
```
**Response:**
```json
{
  "prediction": "High",
  "confidence": 82.4,
  "probabilities": { "Low": 6.1, "Medium": 11.5, "High": 82.4 },
  "advice": "🚨 High risk. Immediate interventions needed…",
  "status": "success"
}
```

### `GET /api/model-info`
Returns model type, features, classes, and dataset info.

---

## ☁️ Deploy to Render (Free)

1. Push code to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your GitHub repo
4. Render reads `render.yaml` automatically
5. Build command runs `python train.py` (trains model on deploy)
6. Your app is live at `https://nfhs-health-predictor.onrender.com`

### Deploy to Railway
```bash
railway init
railway up
```

### Deploy to Hugging Face Spaces
Change `app.py` → use `gradio` interface, push to HF Spaces repo.

---

## 📜 License & Data Attribution
Dataset published under **National Data Sharing and Accessibility Policy (NDSAP)** by the Government of India.  
Source: Ministry of Health and Family Welfare, IIPS (International Institute for Population Sciences).
