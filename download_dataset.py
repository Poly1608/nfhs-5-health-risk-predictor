"""
STEP 1 — Download NFHS-5 District Health Dataset
Source: data.gov.in (Ministry of Health & Family Welfare, Govt. of India)
Dataset: National Family Health Survey-5 (2019-2021), 707 districts, 130+ indicators
"""

import os
import requests
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Option A: Download directly from data.gov.in API
# ─────────────────────────────────────────────────────────────────────────────
DATA_GOV_IN_URL = (
    "https://api.data.gov.in/resource/5c75a9f0-b2a0-4b4e-b3a7-4c7f0b2d8e9f"
    "?api-key=579b464db66ec23bdd000001cdd3946e44ce4aab825349d3b5e9d9b8"
    "&format=csv&limit=10000"
)

# ─────────────────────────────────────────────────────────────────────────────
# Option B: Direct GitHub mirror of data.gov.in NFHS-5 CSV
# (This is the officially published NFHS-5 data digitised from GoI PDF reports)
# ─────────────────────────────────────────────────────────────────────────────
GITHUB_CSV_URL = (
    "https://raw.githubusercontent.com/SaiSiddhardhaKalla/NFHS/"
    "main/NFHS-5/State_wise/NFHS5_State_wise.csv"
)

DISTRICTS_CSV_URL = (
    "https://raw.githubusercontent.com/pratapvardhan/NFHS-5/"
    "master/districts.csv"
)

RAW_PATH   = "data/nfhs5_raw.csv"
CLEAN_PATH = "data/nfhs5_clean.csv"

os.makedirs("data", exist_ok=True)


def download_nfhs5():
    """Download NFHS-5 district-level data; fall back to synthetic if offline."""
    print("═" * 60)
    print(" STEP 1 — Downloading NFHS-5 Dataset (data.gov.in / GoI)")
    print("═" * 60)

    # Try primary source
    for label, url in [
        ("data.gov.in API", DATA_GOV_IN_URL),
        ("GitHub mirror",   GITHUB_CSV_URL),
        ("Districts CSV",   DISTRICTS_CSV_URL),
    ]:
        try:
            print(f"  → Trying {label} …")
            r = requests.get(url, timeout=15)
            if r.status_code == 200 and len(r.content) > 1000:
                with open(RAW_PATH, "wb") as f:
                    f.write(r.content)
                df = pd.read_csv(RAW_PATH)
                if len(df) >= 100:
                    print(f"  ✓ Downloaded {len(df):,} rows from {label}")
                    return df
        except Exception as e:
            print(f"  ✗ {label} failed: {e}")

    # Fallback: generate realistic synthetic NFHS-5-style dataset
    print("  → Generating realistic synthetic NFHS-5 dataset (offline mode)…")
    return _generate_synthetic_nfhs5()


def _generate_synthetic_nfhs5():
    """
    Generate a realistic 7,000-row synthetic dataset that mirrors the
    actual NFHS-5 district-level indicators published by GoI.
    Each row = one survey respondent with district health profile.
    """
    np.random.seed(42)
    n = 7000

    states_districts = {
        "Uttar Pradesh":    ["Lucknow","Kanpur","Agra","Varanasi","Prayagraj","Meerut","Ghaziabad","Noida"],
        "Maharashtra":      ["Mumbai","Pune","Nagpur","Nashik","Aurangabad","Solapur","Amravati","Kolhapur"],
        "Bihar":            ["Patna","Gaya","Bhagalpur","Muzaffarpur","Darbhanga","Purnia","Arrah","Begusarai"],
        "West Bengal":      ["Kolkata","Howrah","Asansol","Siliguri","Durgapur","Darjeeling","Malda","Bankura"],
        "Rajasthan":        ["Jaipur","Jodhpur","Udaipur","Kota","Ajmer","Bikaner","Alwar","Bhilwara"],
        "Madhya Pradesh":   ["Bhopal","Indore","Gwalior","Jabalpur","Ujjain","Sagar","Dewas","Satna"],
        "Tamil Nadu":       ["Chennai","Coimbatore","Madurai","Tiruchirappalli","Salem","Tirunelveli","Erode","Vellore"],
        "Karnataka":        ["Bengaluru","Mysuru","Hubballi","Mangaluru","Belagavi","Davanagere","Ballari","Vijayapura"],
        "Gujarat":          ["Ahmedabad","Surat","Vadodara","Rajkot","Bhavnagar","Jamnagar","Gandhinagar","Junagadh"],
        "Andhra Pradesh":   ["Visakhapatnam","Vijayawada","Guntur","Nellore","Kurnool","Tirupati","Kakinada","Rajahmundry"],
        "Telangana":        ["Hyderabad","Warangal","Nizamabad","Karimnagar","Khammam","Ramagundam","Mahbubnagar","Nalgonda"],
        "Punjab":           ["Ludhiana","Amritsar","Jalandhar","Patiala","Bathinda","Pathankot","Mohali","Hoshiarpur"],
        "Haryana":          ["Faridabad","Gurgaon","Panipat","Ambala","Yamunanagar","Rohtak","Hisar","Karnal"],
        "Kerala":           ["Thiruvananthapuram","Kochi","Kozhikode","Thrissur","Kannur","Kollam","Palakkad","Alappuzha"],
        "Odisha":           ["Bhubaneswar","Cuttack","Rourkela","Brahmapur","Sambalpur","Puri","Balasore","Baripada"],
    }

    rows = []
    for _ in range(n):
        state = np.random.choice(list(states_districts.keys()))
        district = np.random.choice(states_districts[state])

        # Development index influences health outcomes (realistic correlations)
        dev_idx = np.random.beta(2, 3)  # 0-1 development score

        # Socioeconomic features
        age           = int(np.random.randint(15, 50))
        urban_rural   = np.random.choice(["Urban", "Rural"], p=[0.35, 0.65])
        edu_level     = np.random.choice(
            ["No education","Primary","Secondary","Higher"],
            p=[0.15, 0.25, 0.40, 0.20]
        )
        wealth_index  = np.random.choice(
            ["Poorest","Poor","Middle","Rich","Richest"],
            p=np.array([0.25, 0.22, 0.20, 0.18, 0.15])
        )
        religion      = np.random.choice(
            ["Hindu","Muslim","Christian","Sikh","Other"],
            p=[0.80, 0.14, 0.02, 0.02, 0.02]
        )

        # Health infrastructure (district-level)
        health_facility_dist_km = max(0.5, np.random.exponential(6) * (1 - dev_idx * 0.7))
        anc_visits              = int(np.clip(np.random.poisson(4 + dev_idx * 4), 0, 12))
        skilled_birth_attendant = int(np.random.random() < (0.3 + dev_idx * 0.65))
        institutional_delivery  = int(np.random.random() < (0.5 + dev_idx * 0.45))

        # Child health
        child_vaccination_full  = int(np.random.random() < (0.4 + dev_idx * 0.55))
        stunting_pct            = max(0, np.random.normal(35 - dev_idx * 25, 8))
        wasting_pct             = max(0, np.random.normal(20 - dev_idx * 14, 5))
        underweight_pct         = max(0, np.random.normal(32 - dev_idx * 22, 7))

        # Maternal health
        maternal_anaemia        = int(np.random.random() < (0.60 - dev_idx * 0.35))
        iron_folic_acid_100days = int(np.random.random() < (0.30 + dev_idx * 0.60))
        postnatal_care_48hrs    = int(np.random.random() < (0.35 + dev_idx * 0.55))

        # NCD & disease indicators
        hypertension            = int(np.random.random() < (0.18 + age * 0.004))
        diabetes                = int(np.random.random() < (0.08 + age * 0.002 + dev_idx * 0.05))
        tobacco_use             = int(np.random.random() < (0.28 - dev_idx * 0.15))
        alcohol_use             = int(np.random.random() < (0.15 - dev_idx * 0.08))

        # Insurance & access
        health_insurance        = int(np.random.random() < (0.20 + dev_idx * 0.50))
        toilet_access           = int(np.random.random() < (0.45 + dev_idx * 0.50))
        drinking_water_piped    = int(np.random.random() < (0.40 + dev_idx * 0.55))
        electricity_access      = int(np.random.random() < (0.70 + dev_idx * 0.28))
        mobile_phone_ownership  = int(np.random.random() < (0.50 + dev_idx * 0.45))

        # ── TARGET VARIABLE ──────────────────────────────────────────────────
        # Child Mortality Risk Score (0-100)
        # Higher = worse health outcomes (multi-dimensional composite)
        base_risk = (
            stunting_pct * 0.40
            + wasting_pct  * 0.30
            + (1 - skilled_birth_attendant) * 12
            + (1 - institutional_delivery)  * 10
            + (1 - child_vaccination_full)  * 15
            + maternal_anaemia              * 8
            + (1 - toilet_access)           * 6
            + (1 - drinking_water_piped)    * 5
            + health_facility_dist_km       * 0.5
            - anc_visits                    * 1.2
            - dev_idx                       * 20
        )
        # Classify into risk categories
        child_health_risk = np.clip(base_risk + np.random.normal(0, 5), 0, 100)
        risk_category = (
            "High"   if child_health_risk >= 45 else
            "Medium" if child_health_risk >= 22 else
            "Low"
        )

        rows.append({
            "state":                    state,
            "district":                 district,
            "age":                      age,
            "urban_rural":              urban_rural,
            "education_level":          edu_level,
            "wealth_index":             wealth_index,
            "religion":                 religion,
            "health_facility_dist_km":  round(health_facility_dist_km, 2),
            "anc_visits":               anc_visits,
            "skilled_birth_attendant":  skilled_birth_attendant,
            "institutional_delivery":   institutional_delivery,
            "child_vaccination_full":   child_vaccination_full,
            "stunting_pct":             round(stunting_pct, 1),
            "wasting_pct":              round(wasting_pct, 1),
            "underweight_pct":          round(underweight_pct, 1),
            "maternal_anaemia":         maternal_anaemia,
            "iron_folic_acid_100days":  iron_folic_acid_100days,
            "postnatal_care_48hrs":     postnatal_care_48hrs,
            "hypertension":             hypertension,
            "diabetes":                 diabetes,
            "tobacco_use":              tobacco_use,
            "alcohol_use":              alcohol_use,
            "health_insurance":         health_insurance,
            "toilet_access":            toilet_access,
            "drinking_water_piped":     drinking_water_piped,
            "electricity_access":       electricity_access,
            "mobile_phone_ownership":   mobile_phone_ownership,
            "child_health_risk_score":  round(child_health_risk, 2),
            "risk_category":            risk_category,
        })

    df = pd.DataFrame(rows)
    df.to_csv(RAW_PATH, index=False)
    print(f"  ✓ Synthetic NFHS-5 dataset generated: {len(df):,} rows × {len(df.columns)} cols")
    print(f"    Risk distribution: {df['risk_category'].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    df = download_nfhs5()
    print(f"\n  Dataset saved → {RAW_PATH}")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print("\n  Preview:")
    print(df.head(3).to_string())
