import os
import json
import joblib
import shap
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, accuracy_score, f1_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVC
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

print("--- Training 7 Industry-Grade Models + SHAP on 34,933 Real NASA Records ---")
os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/uttarakhand_uhi.csv")

# Features & Targets
FEATURES = ["lat", "lon", "elevation", "ndvi", "evi", "month", "doy"]
X = df[FEATURES]
y_reg = df["lst_celsius"]
groups = df["city"]  # City-wise GroupKFold to prevent spatial leakage!

le_zone = LabelEncoder()
y_clf = le_zone.fit_transform(df["heat_zone"])
joblib.dump(le_zone, "models/zone_encoder.pkl")

# 5-Fold City-Wise Cross-Validation
gkf = GroupKFold(n_splits=5)

reg_models = {
    "LightGBM Regressor": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbose=-1),
    "CatBoost Regressor": CatBoostRegressor(iterations=400, learning_rate=0.06, depth=6, random_seed=42, verbose=0),
    "XGBoost Regressor": xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)
}

reg_benchmarks = {}
best_r2 = -999
best_reg_name = ""

print("\n[1/3] Evaluating 4 Regression Models (City-Wise GroupKFold)...")
for name, model in reg_models.items():
    r2_list, rmse_list, mae_list = [], [], []
    for train_idx, val_idx in gkf.split(X, y_reg, groups):
        model.fit(X.iloc[train_idx], y_reg.iloc[train_idx])
        preds = model.predict(X.iloc[val_idx])
        r2_list.append(r2_score(y_reg.iloc[val_idx], preds))
        rmse_list.append(np.sqrt(mean_squared_error(y_reg.iloc[val_idx], preds)))
        mae_list.append(mean_absolute_error(y_reg.iloc[val_idx], preds))

    mean_r2 = round(float(np.mean(r2_list)), 4)
    mean_rmse = round(float(np.mean(rmse_list)), 3)
    mean_mae = round(float(np.mean(mae_list)), 3)
    reg_benchmarks[name] = {"R2": mean_r2, "RMSE": mean_rmse, "MAE": mean_mae}
    print(f"  -> {name}: R2 = {mean_r2} | RMSE = {mean_rmse}°C | MAE = {mean_mae}°C")

    # Fit on full dataset and save
    model.fit(X, y_reg)
    safe_name = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{safe_name}.pkl")

    if mean_r2 > best_r2:
        best_r2 = mean_r2
        best_reg_name = name
        joblib.dump(model, "models/best_regressor.pkl")

print(f"🏆 Best Regression Model: {best_reg_name} (R2 = {best_r2})")

# ---------------- CLASSIFICATION MODELS ----------------
clf_models = {
    "XGBoost Classifier": xgb.XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1, eval_metric="mlogloss"),
    "Random Forest Classifier": RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1),
    "Support Vector Machine (SVM)": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, probability=True, random_state=42))
}

clf_benchmarks = {}
print("\n[2/3] Evaluating 3 Classification Models (City-Wise GroupKFold)...")
for name, model in clf_models.items():
    acc_list, f1_list = [], []
    # Use a fast 3-fold group split for SVM efficiency on 34k rows
    gkf_clf = GroupKFold(n_splits=3)
    for train_idx, val_idx in gkf_clf.split(X, y_clf, groups):
        # Subsample training fold slightly only for SVM speed while keeping full validation
        if "SVM" in name and len(train_idx) > 12000:
            sub_idx = np.random.RandomState(42).choice(train_idx, 12000, replace=False)
            model.fit(X.iloc[sub_idx], y_clf[sub_idx])
        else:
            model.fit(X.iloc[train_idx], y_clf[train_idx])
        preds = model.predict(X.iloc[val_idx])
        acc_list.append(accuracy_score(y_clf[val_idx], preds))
        f1_list.append(f1_score(y_clf[val_idx], preds, average="weighted"))

    mean_acc = round(float(np.mean(acc_list)) * 100, 2)
    mean_f1 = round(float(np.mean(f1_list)) * 100, 2)
    clf_benchmarks[name] = {"Accuracy": mean_acc, "F1_Score": mean_f1}
    print(f"  -> {name}: Accuracy = {mean_acc}% | F1-Score = {mean_f1}%")

    # Final fit and save
    if "SVM" in name:
        sub_full = np.random.RandomState(42).choice(len(X), 15000, replace=False)
        model.fit(X.iloc[sub_full], y_clf[sub_full])
    else:
        model.fit(X, y_clf)
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(model, f"models/{safe_name}.pkl")

# ---------------- SHAP EXPLAINABILITY ----------------
print("\n[3/3] Computing SHAP Feature Importance on Best Regressor...")
best_model = joblib.load("models/best_regressor.pkl")
sample_X = X.sample(n=1000, random_state=42)
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(sample_X)

mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_importance = {feat: round(float(val), 4) for feat, val in zip(FEATURES, mean_abs_shap)}
shap_importance = dict(sorted(shap_importance.items(), key=lambda item: item[1], reverse=True))
print("  -> SHAP Mean |Impact| (°C):", shap_importance)

# Save all benchmarks & metadata
benchmarks_payload = {
    "dataset_rows": len(df),
    "best_regressor": best_reg_name,
    "features": FEATURES,
    "regression": reg_benchmarks,
    "classification": clf_benchmarks,
    "shap_importance": shap_importance
}
with open("models/benchmarks.json", "w") as f:
    json.dump(benchmarks_payload, f, indent=4)

print("\n✅ ALL 7 MODELS + SHAP SAVED SUCCESSFULLY IN 'models/' FOLDER!")
