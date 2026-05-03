import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, roc_auc_score
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Industrial Equipment Failure Predictor",
    page_icon="🏭",
    layout="wide"
)

# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
@st.cache_resource
def load_models():
    stage1 = joblib.load("models/failure_classifier.pkl")
    stage2 = joblib.load("models/fault_type_classifier.pkl")
    le_fault = joblib.load("models/label_encoder_fault.pkl")
    le_type = joblib.load("models/label_encoder_type.pkl")
    feature_cols = joblib.load("models/feature_cols.pkl")
    return stage1, stage2, le_fault, le_type, feature_cols

# ─────────────────────────────────────────
# PREPROCESS DATA
# ─────────────────────────────────────────
def preprocess(df):
    df = df.copy()
    if "UDI" in df.columns:
        df.drop(columns=["UDI"], inplace=True)
    if "Product ID" in df.columns:
        df.drop(columns=["Product ID"], inplace=True)
    le = LabelEncoder()
    df["Type"] = le.fit_transform(df["Type"])
    df.columns = df.columns.str.replace(r"[\s\[\]]", "_", regex=True).str.replace("__", "_")
    failure_type_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    def get_failure_type(row):
        for col in failure_type_cols:
            if col in row and row[col] == 1:
                return col
        return "No_Failure"
    df["Failure_Type"] = df.apply(get_failure_type, axis=1)
    return df

# ─────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────
stage1_model, stage2_model, le_fault, le_type, feature_cols = load_models()

# ─────────────────────────────────────────
# SIDEBAR — UPLOAD OR USE DEFAULT
# ─────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/factory.png", width=80)
st.sidebar.title("🏭 PredictiveMaint AI")
st.sidebar.markdown("---")

st.sidebar.subheader("📂 Dataset")
uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.sidebar.success(f"✅ Uploaded: {uploaded_file.name}")
    st.sidebar.info(f"Shape: {raw_df.shape[0]} rows × {raw_df.shape[1]} cols")
else:
    try:
        raw_df = pd.read_csv("data/ai4i2020.csv")
        st.sidebar.info("📁 Using default dataset from data folder")
    except FileNotFoundError:
        st.sidebar.error("❌ No dataset found. Please upload a CSV file.")
        st.stop()

df = preprocess(raw_df)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📊 EDA", "🤖 Model Performance", "🔮 Live Predictor", "💡 Insights"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Models:** XGBoost (2-Stage)")
st.sidebar.markdown(f"**Records:** {len(df):,}")

# ─────────────────────────────────────────
# PAGE 1 — OVERVIEW
# ─────────────────────────────────────────
if page == "🏠 Overview":
    st.title("🏭 Industrial Equipment Failure Predictor")
    st.markdown("### Two-Stage ML Pipeline: Detect Failures → Classify Fault Type")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    total = len(df)
    failures = df["Machine_failure"].sum()
    failure_rate = (failures / total) * 100
    fault_types = df[df["Machine_failure"] == 1]["Failure_Type"].nunique()

    col1.metric("Total Records", f"{total:,}")
    col2.metric("Total Failures", f"{failures:,}")
    col3.metric("Failure Rate", f"{failure_rate:.2f}%")
    col4.metric("Fault Types", fault_types)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔄 Two-Stage Pipeline")
        st.markdown(
            "```\n"
            "Sensor Input\n"
            "      ↓\n"
            "Stage 1: Will it fail?\n"
            "      ↓ YES          ↓ NO\n"
            "Stage 2:         Machine\n"
            "Fault Type       Healthy ✅\n"
            "Classification\n"
            "      ↓\n"
            "Fault Identified ⚠️\n"
            "```"
        )

    with col2:
        st.subheader("📋 Dataset Features")
        feature_info = pd.DataFrame({
            "Feature": ["Type", "Air Temperature", "Process Temperature",
                        "Rotational Speed", "Torque", "Tool Wear"],
            "Unit": ["L/M/H", "Kelvin", "Kelvin", "RPM", "Nm", "Minutes"],
            "Description": [
                "Machine quality variant",
                "Ambient air temperature",
                "Process temperature",
                "Rotational speed of tool",
                "Torque applied",
                "Tool wear accumulation"
            ]
        })
        st.dataframe(feature_info, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("📂 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

# ─────────────────────────────────────────
# PAGE 2 — EDA
# ─────────────────────────────────────────
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Failure Distribution")
        failure_counts = df["Machine_failure"].value_counts().reset_index()
        failure_counts.columns = ["Status", "Count"]
        failure_counts["Status"] = failure_counts["Status"].map({0: "No Failure", 1: "Failure"})
        fig = px.pie(failure_counts, names="Status", values="Count",
                     color_discrete_sequence=["#2ecc71", "#e74c3c"])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Fault Type Distribution")
        fault_counts = df[df["Machine_failure"] == 1]["Failure_Type"].value_counts().reset_index()
        fault_counts.columns = ["Fault Type", "Count"]
        fig = px.bar(fault_counts, x="Fault Type", y="Count",
                     color="Count", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Sensor Feature Distributions by Failure Status")
    sensor_cols = ["Air_temperature_K_", "Process_temperature_K_",
                   "Rotational_speed_rpm_", "Torque_Nm_", "Tool_wear_min_"]

    available_sensors = [c for c in sensor_cols if c in df.columns]
    selected_sensor = st.selectbox("Select Sensor", available_sensors)
    fig = px.histogram(df, x=selected_sensor, color="Machine_failure",
                       barmode="overlay",
                       color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
                       labels={"Machine_failure": "Failure"},
                       nbins=50)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Correlation Heatmap")
    corr = df[available_sensors + ["Machine_failure"]].corr()
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                    aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Failure Rate by Machine Type")
    type_map = {0: "Low (L)", 1: "Medium (M)", 2: "High (H)"}
    df["Type_Label"] = df["Type"].map(type_map)
    type_failure = df.groupby("Type_Label")["Machine_failure"].mean().reset_index()
    type_failure.columns = ["Machine Type", "Failure Rate"]
    type_failure["Failure Rate"] = type_failure["Failure Rate"] * 100
    fig = px.bar(type_failure, x="Machine Type", y="Failure Rate",
                 color="Failure Rate", color_continuous_scale="Oranges",
                 labels={"Failure Rate": "Failure Rate (%)"})
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 3 — MODEL PERFORMANCE
# ─────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")
    st.markdown("---")

    X = df[feature_cols]
    y_binary = df["Machine_failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    y_pred = stage1_model.predict(X_test)
    y_prob = stage1_model.predict_proba(X_test)[:, 1]

    st.subheader("Stage 1 — Binary Failure Prediction")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision", f"{precision_score(y_test, y_pred):.2f}")
    col2.metric("Recall", f"{recall_score(y_test, y_pred):.2f}")
    col3.metric("F1 Score", f"{f1_score(y_test, y_pred):.2f}")
    col4.metric("ROC-AUC", f"{roc_auc_score(y_test, y_prob):.2f}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig = px.imshow(cm, text_auto=True,
                        labels=dict(x="Predicted", y="Actual"),
                        x=["No Failure", "Failure"],
                        y=["No Failure", "Failure"],
                        color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"AUC = {roc_auc:.2f}",
                                 line=dict(color="#e74c3c", width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(dash="dash", color="gray")))
        fig.update_layout(xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Stage 2 — Fault Type Classification")

    failed_df = df[df["Machine_failure"] == 1].copy()
    X_fault = failed_df[feature_cols]
    y_fault = le_fault.transform(failed_df["Failure_Type"])
    y_pred_fault = stage2_model.predict(X_fault)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Fault Type Confusion Matrix")
        cm2 = confusion_matrix(y_fault, y_pred_fault)
        fig = px.imshow(cm2, text_auto=True,
                        labels=dict(x="Predicted", y="Actual"),
                        x=le_fault.classes_.tolist(),
                        y=le_fault.classes_.tolist(),
                        color_continuous_scale="Purples")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Per Class F1 Score")
        report = classification_report(y_fault, y_pred_fault,
                                       target_names=le_fault.classes_,
                                       output_dict=True)
        f1_df = pd.DataFrame({
            "Fault Type": le_fault.classes_,
            "F1 Score": [report[c]["f1-score"] for c in le_fault.classes_]
        })
        fig = px.bar(f1_df, x="Fault Type", y="F1 Score",
                     color="F1 Score", color_continuous_scale="Greens")
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# PAGE 4 — LIVE PREDICTOR
# ─────────────────────────────────────────
elif page == "🔮 Live Predictor":
    st.title("🔮 Live Failure Predictor")
    st.markdown("Enter sensor readings below to get a real-time prediction.")
    st.markdown("---")

    tab1, tab2 = st.tabs(["🎛️ Manual Input", "📋 Batch Predict from CSV"])

    # ── MANUAL INPUT ──
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            machine_type = st.selectbox("Machine Type", ["L", "M", "H"])
            air_temp = st.slider("Air Temperature (K)", 295.0, 305.0, 300.0, 0.1)
            process_temp = st.slider("Process Temperature (K)", 305.0, 315.0, 310.0, 0.1)

        with col2:
            rot_speed = st.slider("Rotational Speed (RPM)", 1168, 2886, 1500)
            torque = st.slider("Torque (Nm)", 3.0, 77.0, 40.0, 0.1)
            tool_wear = st.slider("Tool Wear (min)", 0, 253, 100)

        st.markdown("---")

        if st.button("🔍 Predict", use_container_width=True):
            type_encoded = le_type.transform([machine_type])[0]

            input_data = pd.DataFrame([[
                type_encoded, air_temp, process_temp,
                rot_speed, torque, tool_wear
            ]], columns=feature_cols)

            failure_pred = stage1_model.predict(input_data)[0]
            failure_prob = stage1_model.predict_proba(input_data)[0][1]

            st.markdown("### Stage 1 Result")

            if failure_pred == 0:
                st.success(f"✅ Machine is Healthy — Failure Probability: {failure_prob:.2%}")
                st.balloons()
            else:
                st.error(f"⚠️ Failure Detected! — Failure Probability: {failure_prob:.2%}")

                fault_pred = stage2_model.predict(input_data)[0]
                fault_label = le_fault.inverse_transform([fault_pred])[0]
                fault_proba = stage2_model.predict_proba(input_data)[0]

                st.markdown("### Stage 2 Result — Fault Type")
                st.warning(f"🔧 Predicted Fault: **{fault_label}**")

                fault_df = pd.DataFrame({
                    "Fault Type": le_fault.classes_,
                    "Probability": fault_proba
                }).sort_values("Probability", ascending=True)

                fig = px.bar(fault_df, x="Probability", y="Fault Type",
                             orientation="h", color="Probability",
                             color_continuous_scale="Reds")
                st.plotly_chart(fig, use_container_width=True)

    # ── BATCH PREDICT ──
    with tab2:
        st.markdown("Upload a CSV with the same structure as the training dataset to get batch predictions.")
        batch_file = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"], key="batch")

        if batch_file is not None:
            batch_df = pd.read_csv(batch_file)
            batch_processed = preprocess(batch_df)

            if all(col in batch_processed.columns for col in feature_cols):
                X_batch = batch_processed[feature_cols]

                batch_processed["Failure_Prediction"] = stage1_model.predict(X_batch)
                batch_processed["Failure_Probability"] = stage1_model.predict_proba(X_batch)[:, 1]

                fault_preds = stage2_model.predict(X_batch)
                batch_processed["Predicted_Fault_Type"] = le_fault.inverse_transform(fault_preds)

                # Only show fault type where failure is predicted
                batch_processed.loc[
                    batch_processed["Failure_Prediction"] == 0, "Predicted_Fault_Type"
                ] = "No Failure"

                st.success(f"✅ Predictions complete for {len(batch_processed):,} records!")
                st.dataframe(batch_processed[
                    feature_cols + ["Failure_Prediction", "Failure_Probability", "Predicted_Fault_Type"]
                ], use_container_width=True)

                csv = batch_processed.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Predictions as CSV",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )
            else:
                st.error("❌ Uploaded CSV is missing required columns. Please check the dataset format.")

# ─────────────────────────────────────────
# PAGE 5 — INSIGHTS
# ─────────────────────────────────────────
elif page == "💡 Insights":
    st.title("💡 Business Insights & Recommendations")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔍 Key Findings")
        st.markdown("""
        - **Overall failure rate is ~3.4%** which aligns with real industrial settings
        - **Tool Wear Failure (TWF)** is the most common fault type
        - **High torque + low rotational speed** is a strong failure indicator
        - **Tool wear above 200 min** significantly increases failure risk
        - **Medium type machines** have the highest failure rate
        """)

        st.subheader("💰 Cost Impact")
        st.markdown("""
        - Unplanned downtime costs industries **$260,000/hour** on average
        - Predictive maintenance reduces downtime by up to **50%**
        - Early fault detection prevents **catastrophic equipment damage**
        - Reduces maintenance costs by **10–25%** annually
        """)

    with col2:
        st.subheader("✅ Recommendations")
        st.markdown("""
        - **Replace tools** before 200 minutes of wear to prevent TWF
        - **Monitor torque-speed ratio** continuously as primary KPI
        - **Schedule maintenance** for Medium type machines more frequently
        - **Deploy real-time sensors** feeding directly into this pipeline
        - **Retrain models** every quarter with new failure data
        """)

        st.subheader("🚀 Next Steps")
        st.markdown("""
        - Integrate with **IoT sensor streams** for real-time monitoring
        - Add **email/SMS alerts** when failure probability exceeds 70%
        - Build **maintenance scheduling** module
        - Expand dataset with **domain-specific failure logs**
        """)

    st.markdown("---")
    st.subheader("📊 Failure Risk by Tool Wear")
    bins = pd.cut(df["Tool_wear_min_"], bins=5)
    risk = df.groupby(bins, observed=True)["Machine_failure"].mean().reset_index()
    risk.columns = ["Tool Wear Range", "Failure Rate"]
    risk["Tool Wear Range"] = risk["Tool Wear Range"].astype(str)
    risk["Failure Rate"] = risk["Failure Rate"] * 100
    fig = px.bar(risk, x="Tool Wear Range", y="Failure Rate",
                 color="Failure Rate", color_continuous_scale="YlOrRd",
                 labels={"Failure Rate": "Failure Rate (%)"})
    st.plotly_chart(fig, use_container_width=True)