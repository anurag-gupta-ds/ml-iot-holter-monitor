import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

df = pd.read_csv("features/features_cinc2017_v2.csv")
classes = ["N", "A", "O", "~"]
names = ["Normal", "AF", "Other", "Noisy"]
y = df["label"].map({c: i for i, c in enumerate(classes)}).values
groups = df["record"].values
DROP = ["ptp_raw", "flat_frac", "sat_frac"]   # amplitude-scale dependent
X = df.drop(columns=["record", "window", "label"] + DROP)
print("Features:", X.shape[1], "| Windows:", len(X))

def make_rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                  class_weight="balanced", n_jobs=-1, random_state=42)

def make_xgb():
    return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8,
                         objective="multi:softprob", eval_metric="mlogloss",
                         n_jobs=-1, random_state=42)

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
oof = {"Random Forest": np.zeros(len(y), int), "XGBoost": np.zeros(len(y), int)}
fold_f1 = {k: [] for k in oof}

for k, (tr, te) in enumerate(sgkf.split(X, y, groups), 1):
    assert not set(groups[tr]) & set(groups[te])
    rf = make_rf().fit(X.iloc[tr], y[tr])
    xgb = make_xgb().fit(X.iloc[tr], y[tr],
                         sample_weight=compute_sample_weight("balanced", y[tr]))
    for name, m in [("Random Forest", rf), ("XGBoost", xgb)]:
        pred = m.predict(X.iloc[te])
        oof[name][te] = pred
        fold_f1[name].append(f1_score(y[te], pred, average="macro"))
    print(f"fold {k}: RF macro-F1 {fold_f1['Random Forest'][-1]:.3f} | "
          f"XGB macro-F1 {fold_f1['XGBoost'][-1]:.3f}", flush=True)

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
report = "v3 (amplitude features removed): 5-fold cross-validation, split by recording\n"
for name, pred in oof.items():
    mf = np.array(fold_f1[name])
    report += f"\n===== {name} | macro-F1 per fold: mean {mf.mean():.3f} (std {mf.std():.3f}) =====\n"
    report += classification_report(y, pred, target_names=names, digits=3)
    cm = confusion_matrix(y, pred, normalize="true")
    ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap="Blues", values_format=".2f")
    plt.title(f"{name} (rows = true class)")
    plt.savefig(f"results/confusion_v3_{name.replace(' ', '_').lower()}.png", dpi=120)
    plt.close()
print(report)
open("results/metrics_v3.txt", "w").write(report)

final = make_xgb().fit(X, y, sample_weight=compute_sample_weight("balanced", y))
final.save_model("models/xgb_v3.json")
json.dump(list(X.columns), open("models/feature_names_v3.json", "w"))
imp = pd.Series(final.feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", figsize=(7, 9), title="XGBoost feature importance")
plt.tight_layout()
plt.savefig("results/feature_importance_v3.png", dpi=120)
print("Saved models/xgb_v3.json and results/")