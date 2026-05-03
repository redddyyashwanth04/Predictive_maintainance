import pandas as pd
import numpy as np
print
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
import os
print("Current dir:", os.getcwd())
print("📦 Loading dataset...")
df = pd.read_csv("data/improved_ai4i_dataset.csv")

print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ─────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────
print("\n🔧 Preprocessing...")

# Drop unnecessary columns
df.drop(columns=["UDI", "Product ID"], inplace=True)

# Encode machine type (L, M, H → 0, 1, 2)
le_type = LabelEncoder()
df["Type"] = le_type.fit_transform(df["Type"])

# Clean column names (remove spaces and brackets)
df.columns = df.columns.str.replace(r"[\s\[\]]", "_", regex=True).str.replace("__", "_")

print("Columns after cleaning:", df.columns.tolist())

# ─────────────────────────────────────────
# 3. FEATURE DEFINITION
# ─────────────────────────────────────────
feature_cols = [
    "Type",
    "Air_temperature_K_",
    "Process_temperature_K_",
    "Rotational_speed_rpm_",
    "Torque_Nm_",
    "Tool_wear_min_"
]

# Stage 1 target — binary failure
y_binary = df["Machine_failure"]

# Create failure type label
failure_type_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]

def get_failure_type(row):
    for col in failure_type_cols:
        if row[col] == 1:
            return col
    return "No_Failure"

df["Failure_Type"] = df.apply(get_failure_type, axis=1)

X = df[feature_cols]

# ─────────────────────────────────────────
# 4. STAGE 1 — BINARY FAILURE PREDICTION
# ─────────────────────────────────────────
print("\n🤖 Training Stage 1: Failure Prediction...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

stage1_pipeline = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("clf", XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    ))
])

stage1_pipeline.fit(X_train, y_train)
y_pred1 = stage1_pipeline.predict(X_test)

print("\n📊 Stage 1 Results:")
print(classification_report(y_test, y_pred1))
print(f"ROC-AUC: {roc_auc_score(y_test, y_pred1):.4f}")

# ─────────────────────────────────────────
# 5. STAGE 2 — FAULT TYPE CLASSIFICATION
# ─────────────────────────────────────────
print("\n🤖 Training Stage 2: Fault Type Classification...")

# Filter only failed machines
failed_df = df[df["Machine_failure"] == 1].copy()
X_fault = failed_df[feature_cols]

# Re-encode fault types fresh on only failed samples
le_fault = LabelEncoder()
y_fault = le_fault.fit_transform(failed_df["Failure_Type"])

print(f"Fault classes: {le_fault.classes_}")
print(f"Fault samples: {len(y_fault)}")

stage2_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42
    ))
])

stage2_pipeline.fit(X_fault, y_fault)
y_pred2 = stage2_pipeline.predict(X_fault)

print("\n📊 Stage 2 Results (trained on all failure samples):")
print(classification_report(y_fault, y_pred2, target_names=le_fault.classes_))

# ─────────────────────────────────────────
# 6. SAVE MODELS
# ─────────────────────────────────────────
print("\n💾 Saving models...")
os.makedirs("models", exist_ok=True)

joblib.dump(stage1_pipeline, "models/failure_classifier.pkl")
joblib.dump(stage2_pipeline, "models/fault_type_classifier.pkl")
joblib.dump(le_fault, "models/label_encoder_fault.pkl")
joblib.dump(le_type, "models/label_encoder_type.pkl")
joblib.dump(feature_cols, "models/feature_cols.pkl")

print("✅ All models saved successfully!")
print("\n🎉 Training complete! Now run: streamlit run app.py")