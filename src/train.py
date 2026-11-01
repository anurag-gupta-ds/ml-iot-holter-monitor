import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

df = pd.read_csv("features/features_cinc2017.csv")
classes = ["N", "A", "O", "~"]
names = ["Normal", "AF", "Other", "Noisy"]
y = df["label"].map({c: i for i, c in enumerate(classes)}).values
groups = df["record"].values
X = df.drop(columns=["record", "window", "label"])
print("Features:", list(X.columns))

# Split by record: no recording appears in both train and test
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
train_idx, test_idx = next(sgkf.split(X, y, groups))
X_tr, X_te, y_tr, y_te = X.iloc[train_idx], X.iloc[test_idx], y[train_idx], y[test_idx]
print("Train:", len(X_tr), "Test:", len(X_te))
print("Records shared between train and test:",
      len(set(groups[train_idx]) & set(groups[test_idx])))

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Model 1: Random Forest baseline
rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                            class_weight="balanced", n_jobs=-1, random_state=42)
rf.fit(X_tr, y_tr)
rf_pred = rf.predict(X_te)

# Model 2: XGBoost
sw = compute_sample_weight("balanced", y_tr)
xgb = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    objective="multi:softprob", eval_metric="mlogloss",
                    n_jobs=-1, random_state=42)
xgb.fit(X_tr, y_tr, sample_weight=sw)
xgb_pred = xgb.predict(X_te)

report = ""
for name, pred in [("Random Forest", rf_pred), ("XGBoost", xgb_pred)]:
    report += f"\n===== {name} =====\n"
    report += classification_report(y_te, pred, target_names=names, digits=3)
    cm = confusion_matrix(y_te, pred)
    ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap="Blues", values_format="d")
    plt.title(name)
    plt.savefig(f"results/confusion_{name.replace(' ', '_').lower()}.png", dpi=120)
    plt.close()
print(report)
open("results/metrics.txt", "w").write(report)

# Feature importance (XGBoost)
imp = pd.Series(xgb.feature_importances_, index=X.columns).sort_values()
imp.plot(kind="barh", figsize=(7, 6), title="XGBoost feature importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=120)
plt.close()

xgb.save_model("models/xgb_model.json")
joblib.dump(rf, "models/rf_model.joblib", compress=3)
print("Saved models and results")