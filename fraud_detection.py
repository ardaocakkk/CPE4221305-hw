"""
Credit Card Fraud Detection — Comparing Logistic Regression and Random Forest
=============================================================================
Course : CPE4221305 — Introduction to Artificial Intelligence
Topic  : 10 — Machine Learning for Classification
Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

How to run
----------
    pip install numpy pandas scikit-learn matplotlib seaborn
    python fraud_detection.py
"""

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
DATA_PATH = "creditcard.csv"
print(f"Loading data from {DATA_PATH} ...")
df = pd.read_csv(DATA_PATH)
print(f"Loaded shape: {df.shape}")


# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
print("\n--- Exploratory Data Analysis ---")
print("Missing values per column:", df.isnull().sum().sum())
print("\nClass distribution (0 = Normal, 1 = Fraud):")
print(df["Class"].value_counts())
fraud_rate = df["Class"].mean() * 100
print(f"Fraud rate: {fraud_rate:.3f}%  "
      f"(this is why we cannot rely on plain accuracy)")

print("\nSummary of Amount feature:")
print(df["Amount"].describe())

plt.figure(figsize=(6, 4))
sns.countplot(x="Class", data=df)
plt.yscale("log")
plt.title("Class Distribution (log scale)\n0 = Normal, 1 = Fraud")
plt.savefig(OUT_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(8, 4))
sns.histplot(data=df, x="Amount", hue="Class", bins=80,
             log_scale=(False, True), element="step")
plt.title("Transaction Amount Distribution by Class")
plt.xlim(0, 500)  # most transactions are small
plt.savefig(OUT_DIR / "amount_by_class.png", dpi=150, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------------
# 3. PREPROCESSING
# ---------------------------------------------------------------------------
# V1..V28 are already PCA components, so they are roughly on the same scale.
# We only need to standardize Time and Amount.
print("\n--- Preprocessing ---")
df = df.copy()
scaler_amount = StandardScaler()
scaler_time = StandardScaler()
df["Amount"] = scaler_amount.fit_transform(df[["Amount"]])
df["Time"] = scaler_time.fit_transform(df[["Time"]])

X = df.drop("Class", axis=1)
y = df["Class"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)
print(f"Train shape: {X_train.shape}  | frauds in train: {y_train.sum()}")
print(f"Test  shape: {X_test.shape}  | frauds in test:  {y_test.sum()}")


# ---------------------------------------------------------------------------
# 4. TRAIN MODELS
# ---------------------------------------------------------------------------
# class_weight='balanced' tells the model that the fraud class is rare and
# weights it higher during training. This is one of the simplest and
# cleanest ways to address class imbalance.

print("\n--- Training Logistic Regression ---")
t0 = time.time()
lr = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    solver="lbfgs",
    random_state=RANDOM_STATE,
)
lr.fit(X_train, y_train)
lr_train_time = time.time() - t0
print(f"  done in {lr_train_time:.2f} s")

print("\n--- Training Random Forest ---")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
rf_train_time = time.time() - t0
print(f"  done in {rf_train_time:.2f} s")


# ---------------------------------------------------------------------------
# 5. EVALUATION
# ---------------------------------------------------------------------------
def evaluate(name, model, X_te, y_te, train_time):
    t0 = time.time()
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    predict_time = time.time() - t0

    print(f"\n========== {name} ==========")
    print(f"Train time   : {train_time:.2f} s")
    print(f"Predict time : {predict_time:.4f} s")
    print("\nClassification reports:")
    print(classification_report(y_te, y_pred, digits=4,
                                target_names=["Normal", "Fraud"]))

    cm = confusion_matrix(y_te, y_pred)
    auc = roc_auc_score(y_te, y_proba)
    ap = average_precision_score(y_te, y_proba)
    f1 = f1_score(y_te, y_pred)

    tn, fp, fn, tp = cm.ravel()
    print(f"True Negatives : {tn}")
    print(f"False Positives: {fp}  (legit flagged as fraud)")
    print(f"False Negatives: {fn}  (fraud missed!)")
    print(f"True Positives : {tp}")
    print(f"ROC-AUC : {auc:.4f}")
    print(f"PR-AUC  : {ap:.4f}")
    print(f"F1      : {f1:.4f}")

    return {
        "name": name,
        "cm": cm,
        "auc": auc,
        "ap": ap,
        "f1": f1,
        "y_proba": y_proba,
        "train_time": train_time,
        "predict_time": predict_time,
    }


res_lr = evaluate("Logistic Regression", lr, X_test, y_test, lr_train_time)
res_rf = evaluate("Random Forest", rf, X_test, y_test, rf_train_time)


# ---------------------------------------------------------------------------
# 6. VISUALIZATIONS
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, res in zip(axes, [res_lr, res_rf]):
    sns.heatmap(
        res["cm"], annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Normal", "Fraud"],
        yticklabels=["Normal", "Fraud"],
        cbar=False,
    )
    ax.set_title(res["name"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

#  ROC curves
plt.figure(figsize=(7, 5))
for res in [res_lr, res_rf]:
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    plt.plot(fpr, tpr, label=f"{res['name']} (AUC = {res['auc']:.4f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig(OUT_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()

# Precision-Recall curves
plt.figure(figsize=(7, 5))
for res in [res_lr, res_rf]:
    prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
    plt.plot(rec, prec, label=f"{res['name']} (AP = {res['ap']:.4f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves")
plt.legend(loc="lower left")
plt.grid(alpha=0.3)
plt.savefig(OUT_DIR / "pr_curves.png", dpi=150, bbox_inches="tight")
plt.close()

importances = pd.Series(rf.feature_importances_, index=X.columns)
top = importances.sort_values(ascending=True).tail(15)
plt.figure(figsize=(7, 6))
top.plot(kind="barh")
plt.title("Random Forest — Top 15 Feature Importances")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(OUT_DIR / "rf_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()


# ---------------------------------------------------------------------------
# 7. FINAL COMPARISON TABLE
# ---------------------------------------------------------------------------
print("\n\n========================================")
print("        FINAL COMPARISON SUMMARY")
print("========================================")
summary = pd.DataFrame(
    {
        "Logistic Regression": [
            res_lr["f1"], res_lr["auc"], res_lr["ap"],
            res_lr["train_time"], res_lr["predict_time"],
        ],
        "Random Forest": [
            res_rf["f1"], res_rf["auc"], res_rf["ap"],
            res_rf["train_time"], res_rf["predict_time"],
        ],
    },
    index=["F1-Score", "ROC-AUC", "PR-AUC", "Train Time (s)", "Predict Time (s)"],
)
print(summary.round(4).to_string())
summary.round(4).to_csv(OUT_DIR / "summary_metrics.csv")
print(f"\nAll figures and the summary CSV were saved in: {OUT_DIR.resolve()}")


