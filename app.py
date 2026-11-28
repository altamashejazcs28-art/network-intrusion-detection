
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import ConfusionMatrixDisplay

st.set_page_config(
    page_title="Network Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("ids_model.joblib")

@st.cache_data
def load_metrics():
    with open("metrics.json", "r") as f:
        return json.load(f)

bundle = load_model()
metrics = load_metrics()

model = bundle["model"]
features = bundle["features"]
model_name = bundle["model_name"]

# ------------------------------------------------
# HEADER
# ------------------------------------------------

st.title("🛡️ Network Intrusion Detection System")

st.markdown(
    "### Machine Learning-Based Intrusion Detection "
    "in Cloud Computing Environments"
)

st.caption(
    "Random Forest | XGBoost | CICIDS2017 | Streamlit"
)

st.divider()

st.info(
    "This application classifies uploaded network flow records "
    "as Normal or Potentially Malicious using a trained ML model."
)

# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------

st.sidebar.title("⚙️ Detection Settings")

threshold = st.sidebar.slider(
    "Attack Detection Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05
)

st.sidebar.write("Selected model:", model_name)

st.sidebar.markdown("---")
st.sidebar.write("Detection threshold:", threshold)

st.sidebar.warning(
    "Predictions are alerts for analyst review, "
    "not automatic network blocking."
)

# ------------------------------------------------
# MODEL PERFORMANCE
# ------------------------------------------------

st.header("📊 Model Performance")

rf = metrics["test_results"]["Random Forest"]
xgb = metrics["test_results"]["XGBoost"]

col1, col2, col3, col4 = st.columns(4)

col1.metric("RF Accuracy", f"{rf['Accuracy']*100:.2f}%")
col2.metric("XGB Accuracy", f"{xgb['Accuracy']*100:.2f}%")
col3.metric("RF F1 Score", f"{rf['F1 Score']*100:.2f}%")
col4.metric("XGB F1 Score", f"{xgb['F1 Score']*100:.2f}%")

st.success(f"Selected Model: {model_name}")

st.subheader("Detailed Model Comparison")

comparison = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "False Positive Rate"
    ],
    "Random Forest": [
        rf["Accuracy"],
        rf["Precision"],
        rf["Recall"],
        rf["F1 Score"],
        rf["False Positive Rate"]
    ],
    "XGBoost": [
        xgb["Accuracy"],
        xgb["Precision"],
        xgb["Recall"],
        xgb["F1 Score"],
        xgb["False Positive Rate"]
    ]
})

st.dataframe(
    comparison.style.format({
        "Random Forest": "{:.4f}",
        "XGBoost": "{:.4f}"
    }),
    use_container_width=True
)

# ------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------

st.subheader("Confusion Matrix")

cm = np.array(
    metrics["test_results"]["Selected Model"]["Confusion Matrix"]
)

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Attack"],
    yticklabels=["Normal", "Attack"],
    ax=ax
)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

st.pyplot(fig)
plt.close(fig)

# ------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------

st.subheader("🔍 Feature Importance")

if hasattr(model, "feature_importances_"):

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=False
    ).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        ax=ax
    )

    ax.set_title("Top 15 Important Network Features")

    st.pyplot(fig)
    plt.close(fig)

# ------------------------------------------------
# CSV UPLOAD
# ------------------------------------------------

st.divider()

st.header("🔎 Network Traffic Detection")

st.write(
    "Upload a CSV containing CICIDS2017-compatible "
    "network flow features."
)

uploaded_file = st.file_uploader(
    "Upload Network Flow CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        original_df = pd.read_csv(uploaded_file)

        original_df.columns = (
            original_df.columns.str.strip()
        )

        st.write("Uploaded dataset:", original_df.shape)

        missing = [
            col for col in features
            if col not in original_df.columns
        ]

        extra = [
            col for col in original_df.columns
            if col not in features
        ]

        if missing:

            st.error(
                "Missing required model features: "
                + ", ".join(missing[:20])
            )

            if len(missing) > 20:
                st.write("And", len(missing)-20, "more.")

            st.stop()

        if extra:
            st.warning(
                f"{len(extra)} extra columns will be ignored."
            )

        # Same feature ordering as training
        X = original_df[features].copy()

        for col in features:
            X[col] = pd.to_numeric(
                X[col],
                errors="coerce"
            )

        X.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        valid_mask = X.notna().all(axis=1)

        X = X.loc[valid_mask].astype("float32")

        result = original_df.loc[valid_mask].copy()

        if len(X) == 0:
            st.error("No valid network flow records found.")
            st.stop()

        if (~valid_mask).any():
            st.warning(
                f"{int((~valid_mask).sum())} invalid rows were excluded."
            )

        # Predict attack probabilities
        probabilities = model.predict_proba(X)[:, 1]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        result["Attack_Probability"] = probabilities

        result["Prediction"] = np.where(
            predictions == 1,
            "Potentially Malicious",
            "Normal"
        )

        # ------------------------------------------------
        # RESULTS SUMMARY
        # ------------------------------------------------

        st.subheader("Detection Results")

        total = len(result)

        attacks = int(predictions.sum())

        normal = total - attacks

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Flows", f"{total:,}")

        c2.metric("Normal Flows", f"{normal:,}")

        c3.metric("Potentially Malicious", f"{attacks:,}")

        if attacks > 0:
            st.error(
                f"⚠️ {attacks} potentially malicious flows detected!"
            )
        else:
            st.success("No potentially malicious flows detected.")

        # ------------------------------------------------
        # PIE CHART
        # ------------------------------------------------

        st.subheader("Traffic Classification")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            [normal, attacks],
            labels=["Normal", "Potentially Malicious"],
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

        # ------------------------------------------------
        # DETECTION TABLE
        # ------------------------------------------------

        st.subheader("Classified Network Flows")

        filter_option = st.selectbox(
            "Filter Results",
            [
                "All Flows",
                "Normal Only",
                "Potentially Malicious Only"
            ]
        )

        if filter_option == "Normal Only":
            display_df = result[
                result["Prediction"] == "Normal"
            ]

        elif filter_option == "Potentially Malicious Only":
            display_df = result[
                result["Prediction"] == "Potentially Malicious"
            ]

        else:
            display_df = result

        st.dataframe(
            display_df,
            use_container_width=True
        )

        # ------------------------------------------------
        # DOWNLOAD RESULTS
        # ------------------------------------------------

        csv_data = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Detection Report",
            data=csv_data,
            file_name="intrusion_detection_results.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(f"Error processing CSV: {str(e)}")

# ------------------------------------------------
# FOOTER
# ------------------------------------------------

st.divider()

st.markdown(
    """
    **Research Project:** Machine Learning-Based Network
    Intrusion Detection in Cloud Computing Environments

    **Dataset:** CICIDS2017

    **Algorithms:** Random Forest and XGBoost

    **Framework:** Streamlit

    **Purpose:** Network flow classification and
    analyst-assisted intrusion detection.

    **Research limitation:** CICIDS2017 is a controlled
    testbed dataset, not traffic collected from a live
    cloud infrastructure. This application performs
    batch classification, not live packet capture.
    """
)
