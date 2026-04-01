"""
STEP 2 — Exploratory Data Analysis
STEP 3 — Preprocessing
STEP 4 — Model Training (Random Forest Classifier)
STEP 5 — Evaluation
STEP 6 — Save Model

Dataset: NFHS-5 India District Health Survey (data.gov.in / GoI)
Target : risk_category → Low / Medium / High child health risk
"""

import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection    import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing      import LabelEncoder, StandardScaler
from sklearn.ensemble           import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model       import LogisticRegression
from sklearn.metrics            import (classification_report, confusion_matrix,
                                        accuracy_score, f1_score)
from sklearn.pipeline           import Pipeline
from sklearn.compose            import ColumnTransformer
from sklearn.preprocessing      import OneHotEncoder
from sklearn.impute             import SimpleImputer

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)
os.makedirs("static/img", exist_ok=True)

RAW_PATH   = "data/nfhs5_raw.csv"
CLEAN_PATH = "data/nfhs5_clean.csv"
MODEL_PATH = "models/nfhs_rf_model.pkl"
ENC_PATH   = "models/label_encoder.pkl"
META_PATH  = "models/feature_meta.pkl"

PALETTE = {"Low": "#22c55e", "Medium": "#f59e0b", "High": "#ef4444"}

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════
def run_eda(df):
    print("\n" + "═"*60)
    print(" STEP 2 — Exploratory Data Analysis")
    print("═"*60)
    print(f"\n  Shape       : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Null values : {df.isnull().sum().sum()} total")
    print(f"\n  Target distribution:\n{df['risk_category'].value_counts().to_string()}")
    print(f"\n  Numeric stats:\n{df.describe().round(2).to_string()}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("NFHS-5 India Health Dataset — EDA", fontsize=15, fontweight="bold")
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="white"); ax.title.set_color("white")
        ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
        for spine in ax.spines.values(): spine.set_edgecolor("#334155")

    # 1. Risk category pie
    counts = df["risk_category"].value_counts()
    axes[0,0].pie(counts, labels=counts.index, autopct="%1.1f%%",
                  colors=[PALETTE[k] for k in counts.index], textprops={"color":"white"})
    axes[0,0].set_title("Risk Category Distribution")

    # 2. Stunting by risk
    for cat, grp in df.groupby("risk_category"):
        axes[0,1].hist(grp["stunting_pct"], bins=25, alpha=0.7,
                       label=cat, color=PALETTE[cat])
    axes[0,1].set_title("Stunting % by Risk Category"); axes[0,1].legend()

    # 3. ANC visits boxplot
    order = ["Low","Medium","High"]
    data_grouped = [df[df["risk_category"]==c]["anc_visits"].values for c in order]
    bp = axes[0,2].boxplot(data_grouped, labels=order, patch_artist=True)
    for patch, cat in zip(bp["boxes"], order):
        patch.set_facecolor(PALETTE[cat]); patch.set_alpha(0.8)
    for element in ["whiskers","caps","medians","fliers"]:
        for item in bp[element]: item.set_color("white")
    axes[0,2].set_title("ANC Visits by Risk Category")

    # 4. Heatmap — numeric correlations
    num_cols = ["anc_visits","stunting_pct","wasting_pct","underweight_pct",
                "health_facility_dist_km","child_health_risk_score"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, ax=axes[1,0], annot=True, fmt=".2f", cmap="RdYlGn_r",
                linewidths=0.5, annot_kws={"size":8})
    axes[1,0].set_title("Feature Correlation Heatmap")
    axes[1,0].tick_params(labelsize=7)

    # 5. State-wise High-risk %
    state_risk = (
        df[df["risk_category"]=="High"].groupby("state").size()
        / df.groupby("state").size() * 100
    ).sort_values(ascending=False).head(10)
    axes[1,1].barh(state_risk.index, state_risk.values, color="#ef4444", alpha=0.85)
    axes[1,1].set_xlabel("% High Risk"); axes[1,1].set_title("Top 10 States by High-Risk %")

    # 6. Insurance vs risk
    ins_risk = df.groupby(["health_insurance","risk_category"]).size().unstack(fill_value=0)
    ins_risk.index = ["No Insurance","Has Insurance"]
    ins_risk.plot(kind="bar", ax=axes[1,2], color=[PALETTE[c] for c in ins_risk.columns],
                  width=0.6, rot=0)
    axes[1,2].set_title("Insurance vs Risk Category"); axes[1,2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("static/img/eda_dashboard.png", dpi=130, bbox_inches="tight",
                facecolor="#0f172a")
    plt.close()
    print("  ✓ EDA charts saved → static/img/eda_dashboard.png")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — Preprocessing
# ══════════════════════════════════════════════════════════════════════════════
NUMERIC_FEATURES = [
    "age", "health_facility_dist_km", "anc_visits",
    "stunting_pct", "wasting_pct", "underweight_pct",
]
BINARY_FEATURES = [
    "skilled_birth_attendant", "institutional_delivery", "child_vaccination_full",
    "maternal_anaemia", "iron_folic_acid_100days", "postnatal_care_48hrs",
    "hypertension", "diabetes", "tobacco_use", "alcohol_use",
    "health_insurance", "toilet_access", "drinking_water_piped",
    "electricity_access", "mobile_phone_ownership",
]
CATEGORICAL_FEATURES = ["urban_rural", "education_level", "wealth_index"]
TARGET = "risk_category"

ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


def preprocess(df):
    print("\n" + "═"*60)
    print(" STEP 3 — Preprocessing")
    print("═"*60)

    df = df.copy()
    # Drop columns not used as features
    df = df.drop(columns=["state","district","religion","child_health_risk_score"], errors="ignore")

    # Encode target
    le = LabelEncoder()
    le.fit(["Low", "Medium", "High"])
    df["label"] = le.transform(df[TARGET])

    X = df[ALL_FEATURES]
    y = df["label"]

    print(f"  Features : {len(ALL_FEATURES)} ({len(NUMERIC_FEATURES)} numeric,"
          f" {len(BINARY_FEATURES)} binary, {len(CATEGORICAL_FEATURES)} categorical)")
    print(f"  Samples  : {len(X):,}")
    print(f"  Classes  : {dict(zip(le.classes_, np.bincount(y)))}")

    # Build sklearn preprocessing pipeline
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe,     NUMERIC_FEATURES + BINARY_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train/Test split: {len(X_train):,} / {len(X_test):,}")

    df.to_csv(CLEAN_PATH, index=False)
    print(f"  ✓ Clean dataset saved → {CLEAN_PATH}")

    return X_train, X_test, y_train, y_test, preprocessor, le


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — Model Training
# ══════════════════════════════════════════════════════════════════════════════
def train_model(X_train, X_test, y_train, y_test, preprocessor, le):
    print("\n" + "═"*60)
    print(" STEP 4 — Training ML Models")
    print("═"*60)

    models = {
        "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=12,
                                                       min_samples_split=5, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150, max_depth=5,
                                                           learning_rate=0.1, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, C=1.0, random_state=42),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                    scoring="f1_macro", n_jobs=-1)
        pipe.fit(X_train, y_train)
        y_pred    = pipe.predict(X_test)
        test_acc  = accuracy_score(y_test, y_pred)
        test_f1   = f1_score(y_test, y_pred, average="macro")

        results[name] = {
            "pipeline": pipe,
            "cv_f1_mean": cv_scores.mean(),
            "cv_f1_std":  cv_scores.std(),
            "test_acc":   test_acc,
            "test_f1":    test_f1,
            "y_pred":     y_pred,
        }
        print(f"\n  [{name}]")
        print(f"    CV F1 (5-fold) : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"    Test Accuracy  : {test_acc:.4f}")
        print(f"    Test F1 Macro  : {test_f1:.4f}")

    # Pick best by test F1
    best_name = max(results, key=lambda k: results[k]["test_f1"])
    best      = results[best_name]
    best_pipe = best["pipeline"]

    print(f"\n  ★ Best model: {best_name} (F1={best['test_f1']:.4f})")
    return best_pipe, best_name, results


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 5 — Evaluation & Charts
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_and_plot(best_pipe, best_name, results, X_test, y_test, le):
    print("\n" + "═"*60)
    print(" STEP 5 — Model Evaluation")
    print("═"*60)

    y_pred = best_pipe.predict(X_test)
    class_names = list(le.classes_)

    print(f"\n  Classification Report ({best_name}):")
    print(classification_report(y_test, y_pred,
                                 target_names=class_names))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Model Evaluation — {best_name}", fontsize=14, fontweight="bold")
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="white"); ax.title.set_color("white")
        ax.xaxis.label.set_color("white"); ax.yaxis.label.set_color("white")
        for spine in ax.spines.values(): spine.set_edgecolor("#334155")

    # 1. Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", ax=axes[0], cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, linewidths=0.5)
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    for t in axes[0].texts: t.set_color("black")

    # 2. Model comparison bar chart
    model_names = list(results.keys())
    test_accs   = [results[m]["test_acc"] for m in model_names]
    test_f1s    = [results[m]["test_f1"]  for m in model_names]
    x = np.arange(len(model_names)); w = 0.35
    axes[1].bar(x - w/2, test_accs, w, label="Accuracy", color="#38bdf8", alpha=0.85)
    axes[1].bar(x + w/2, test_f1s,  w, label="F1 Macro", color="#a78bfa", alpha=0.85)
    axes[1].set_xticks(x); axes[1].set_xticklabels(model_names, rotation=15, ha="right",
                                                      fontsize=9, color="white")
    axes[1].set_ylim(0, 1.05); axes[1].set_title("Model Comparison")
    axes[1].legend(facecolor="#1e293b", labelcolor="white")
    axes[1].axhline(0.8, color="white", linestyle="--", lw=0.8, alpha=0.4)

    # 3. Feature importances (RF only)
    try:
        rf_clf = best_pipe.named_steps["clf"]
        if hasattr(rf_clf, "feature_importances_"):
            prep = best_pipe.named_steps["prep"]
            cat_enc  = prep.named_transformers_["cat"].named_steps["ohe"]
            cat_cols = list(cat_enc.get_feature_names_out(CATEGORICAL_FEATURES))
            feat_names = NUMERIC_FEATURES + BINARY_FEATURES + cat_cols
            importances = rf_clf.feature_importances_
            top_idx = np.argsort(importances)[-12:]
            axes[2].barh([feat_names[i] for i in top_idx],
                          importances[top_idx], color="#22c55e", alpha=0.85)
            axes[2].set_title("Top 12 Feature Importances")
    except Exception:
        axes[2].text(0.3, 0.5, "Not available\nfor this model",
                     transform=axes[2].transAxes, color="white")

    plt.tight_layout()
    plt.savefig("static/img/evaluation.png", dpi=130, bbox_inches="tight",
                facecolor="#0f172a")
    plt.close()
    print("  ✓ Evaluation charts saved → static/img/evaluation.png")


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 6 — Save Model
# ══════════════════════════════════════════════════════════════════════════════
def save_model(pipeline, le):
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(le,       ENC_PATH)
    joblib.dump({
        "numeric":     NUMERIC_FEATURES,
        "binary":      BINARY_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
        "all":         ALL_FEATURES,
    }, META_PATH)
    print(f"\n  ✓ Model saved   → {MODEL_PATH}")
    print(f"  ✓ Encoder saved → {ENC_PATH}")
    print(f"  ✓ Meta saved    → {META_PATH}")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    from download_dataset import download_nfhs5

    df = download_nfhs5()
    run_eda(df)
    X_train, X_test, y_train, y_test, preprocessor, le = preprocess(df)
    best_pipe, best_name, results = train_model(X_train, X_test, y_train, y_test, preprocessor, le)
    evaluate_and_plot(best_pipe, best_name, results, X_test, y_test, le)
    save_model(best_pipe, le)

    print("\n" + "═"*60)
    print(" ✅  All steps complete! Run:  python app.py")
    print("═"*60)
