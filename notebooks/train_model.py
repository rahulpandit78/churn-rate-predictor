"""
Customer Churn Prediction - Training Pipeline
================================================
Loads the Telco Customer Churn dataset, performs EDA, preprocessing,
feature engineering, trains and evaluates multiple classification
models, then persists the best model + preprocessing artifacts for
the backend API to serve.

Tech stack: Python, Pandas, NumPy, Scikit-learn, Matplotlib
"""

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

import joblib

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "telco_churn.csv"
MODEL_DIR = ROOT / "model"
FIG_DIR = ROOT / "notebooks" / "figures"
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True, parents=True)

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# ----------------------------------------------------------------------
# 2. DATA PREPROCESSING / CLEANING
# ----------------------------------------------------------------------
# TotalCharges has blank strings for brand new customers (tenure=0) -> coerce
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns=["customerID"])
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# ----------------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS (saved as figures for the report/README)
# ----------------------------------------------------------------------
plt.figure(figsize=(5, 4))
df["Churn"].map({1: "Churn", 0: "Stay"}).value_counts().plot(
    kind="bar", color=["#4C72B0", "#DD8452"]
)
plt.title("Class Balance: Churn vs Stay")
plt.ylabel("Customers")
plt.tight_layout()
plt.savefig(FIG_DIR / "class_balance.png", dpi=110)
plt.close()

plt.figure(figsize=(6, 4))
df.boxplot(column="tenure", by="Churn")
plt.title("Tenure (months) by Churn")
plt.suptitle("")
plt.xlabel("Churn (0=Stay, 1=Churn)")
plt.tight_layout()
plt.savefig(FIG_DIR / "tenure_by_churn.png", dpi=110)
plt.close()

plt.figure(figsize=(6, 4))
df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges by Churn")
plt.suptitle("")
plt.xlabel("Churn (0=Stay, 1=Churn)")
plt.tight_layout()
plt.savefig(FIG_DIR / "monthlycharges_by_churn.png", dpi=110)
plt.close()

numeric_corr = df.select_dtypes(include=np.number).corr()
plt.figure(figsize=(5, 4))
plt.imshow(numeric_corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(numeric_corr)), numeric_corr.columns, rotation=90)
plt.yticks(range(len(numeric_corr)), numeric_corr.columns)
plt.colorbar()
plt.title("Numeric Feature Correlation")
plt.tight_layout()
plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=110)
plt.close()

print("EDA figures saved to notebooks/figures/")

# ----------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ----------------------------------------------------------------------
df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)
df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)
df["NumServices"] = (
    (df["OnlineSecurity"] == "Yes").astype(int)
    + (df["OnlineBackup"] == "Yes").astype(int)
    + (df["DeviceProtection"] == "Yes").astype(int)
    + (df["TechSupport"] == "Yes").astype(int)
    + (df["StreamingTV"] == "Yes").astype(int)
    + (df["StreamingMovies"] == "Yes").astype(int)
)

TARGET = "Churn"
y = df[TARGET]
X = df.drop(columns=[TARGET])

categorical_cols = X.select_dtypes(include="object").columns.tolist()
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
print(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")
print(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# ----------------------------------------------------------------------
# 5. TRAIN / TEST SPLIT
# ----------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ----------------------------------------------------------------------
# 6. MODEL TRAINING + EVALUATION (Accuracy, Precision, Recall, F1, ROC-AUC)
# ----------------------------------------------------------------------
candidates = {
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
    ),
}

results = {}
fitted_pipelines = {}

for name, clf in candidates.items():
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1_score": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    results[name] = metrics
    fitted_pipelines[name] = pipe
    print(f"\n=== {name} ===")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(classification_report(y_test, preds, target_names=["Stay", "Churn"]))

# Pick best model by ROC-AUC
best_name = max(results, key=lambda n: results[n]["roc_auc"])
best_pipe = fitted_pipelines[best_name]
print(f"\nBest model: {best_name} (ROC-AUC = {results[best_name]['roc_auc']:.4f})")

# Confusion matrix + ROC curve for the winning model
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_estimator(
    best_pipe, X_test, y_test, display_labels=["Stay", "Churn"], ax=ax, cmap="Blues"
)
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig(FIG_DIR / "confusion_matrix.png", dpi=110)
plt.close()

fig, ax = plt.subplots(figsize=(4.5, 4))
RocCurveDisplay.from_estimator(best_pipe, X_test, y_test, ax=ax)
plt.title(f"ROC Curve - {best_name}")
plt.tight_layout()
plt.savefig(FIG_DIR / "roc_curve.png", dpi=110)
plt.close()

# ----------------------------------------------------------------------
# 7. PERSIST ARTIFACTS FOR THE BACKEND
# ----------------------------------------------------------------------
joblib.dump(best_pipe, MODEL_DIR / "churn_model.joblib")

with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump({"best_model": best_name, "all_results": results}, f, indent=2)

# Save the raw feature schema (needed by the backend to build a correct
# input row / render the form) plus example category values for dropdowns.
schema = {
    "numeric_features": numeric_cols,
    "categorical_features": categorical_cols,
    "categorical_options": {
        col: sorted(X[col].dropna().unique().tolist()) for col in categorical_cols
    },
    "numeric_ranges": {
        col: {"min": float(X[col].min()), "max": float(X[col].max()), "mean": float(X[col].mean())}
        for col in numeric_cols
    },
}
with open(MODEL_DIR / "feature_schema.json", "w") as f:
    json.dump(schema, f, indent=2)

print(f"\nSaved model -> {MODEL_DIR / 'churn_model.joblib'}")
print(f"Saved metrics -> {MODEL_DIR / 'metrics.json'}")
print(f"Saved feature schema -> {MODEL_DIR / 'feature_schema.json'}")
