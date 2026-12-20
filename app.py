
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import hashlib

from scipy.io import loadmat
from scipy.stats import kurtosis
from pathlib import Path
from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# PAGE CONFIGURATION
st.set_page_config(
    page_title="MotorGuard AI",
    page_icon="⚙️",
    layout="wide"
)


# FILE PATHS
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "motor_fault_model.pkl"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"

model = joblib.load(MODEL_PATH)


# SESSION STATE
if "last_processed_file" not in st.session_state:
    st.session_state.last_processed_file = None


# PDF REPORT
def create_pdf_report(prediction, features, confidence=None):

    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    pdf.setTitle("MotorGuard AI Analysis Report")

    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(50, height - 60, "MOTORGUARD AI")

    pdf.setFont("Helvetica", 13)
    pdf.drawString(50, height - 85, "Motor Health Analysis Report")

    pdf.line(50, height - 105, width - 50, height - 105)

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 145, "Motor Health Result")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, height - 175, f"Detected Condition: {prediction}")

    if confidence is not None:
        pdf.drawString(
            50, height - 200,
            f"Model Prediction Confidence: {confidence:.2f}%"
        )

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, height - 250, "Extracted Vibration Features")

    y = height - 285
    pdf.setFont("Helvetica", 11)

    for name, value in features.items():
        pdf.drawString(60, y, f"{name}: {value:.6f}")
        y -= 25

    pdf.line(50, 70, width - 50, 70)

    pdf.setFont("Helvetica", 9)
    pdf.drawString(50, 50, "MotorGuard AI | Dataset-based analysis")

    pdf.save()
    return buffer.getvalue()


# SAVE PREDICTION HISTORY
def save_prediction(filename, prediction, confidence):

    new_record = pd.DataFrame([{
        "Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Dataset": filename,
        "Predicted Condition": prediction,
        "Confidence": (
            f"{confidence:.2f}%"
            if confidence is not None else "Not available"
        )
    }])

    if HISTORY_PATH.exists():
        old_history = pd.read_csv(HISTORY_PATH)
        updated_history = pd.concat(
            [old_history, new_record],
            ignore_index=True
        )
    else:
        updated_history = new_record

    updated_history.to_csv(HISTORY_PATH, index=False)


# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #111c30;
}

h1, h2, h3 {
    color: #60a5fa !important;
}

.status-normal {
    background: #064e3b;
    padding: 20px;
    border-radius: 12px;
    color: white;
}

.status-fault {
    background: #7f1d1d;
    padding: 20px;
    border-radius: 12px;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# HEADER
st.title("⚙️ MotorGuard AI")
st.subheader("Intelligent Motor Health Monitoring System")
st.write("AI-powered vibration analysis and motor fault classification.")

st.divider()


# SIDEBAR
st.sidebar.title("⚙️ MotorGuard AI")
st.sidebar.write("Motor Monitoring Panel")
st.sidebar.markdown("---")
st.sidebar.info("Upload a MATLAB vibration dataset to analyze motor condition.")


# DATASET UPLOAD
st.header("📂 Upload Motor Dataset")

uploaded_file = st.file_uploader(
    "Choose a MATLAB vibration file",
    type=["mat"]
)


if uploaded_file is not None:

    try:

        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.md5(file_bytes).hexdigest()

        data = loadmat(BytesIO(file_bytes))

        de_keys = [
            key for key in data.keys()
            if "DE_time" in key
        ]

        if not de_keys:
            st.error("No DE_time vibration signal found.")
            st.stop()

        vibration = data[de_keys[0]].flatten()
        window_size = 2048

        if len(vibration) < window_size:
            st.error("Not enough vibration readings.")
            st.stop()

        signal = vibration[:window_size]


        # FEATURE EXTRACTION
        features = {
            "Mean": np.mean(signal),
            "RMS": np.sqrt(np.mean(signal ** 2)),
            "Std_Dev": np.std(signal),
            "Maximum": np.max(signal),
            "Minimum": np.min(signal),
            "Peak_to_Peak": np.ptp(signal),
            "Kurtosis": kurtosis(signal)
        }

        feature_df = pd.DataFrame([features])


        # AI PREDICTION
        prediction = model.predict(feature_df)[0]

        confidence = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(feature_df)[0]
            confidence = np.max(probabilities) * 100


        # SAVE HISTORY ONLY ONCE PER UPLOAD
        if st.session_state.last_processed_file != file_hash:

            save_prediction(
                uploaded_file.name,
                prediction,
                confidence
            )

            st.session_state.last_processed_file = file_hash


        # HEALTH RESULT
        st.divider()
        st.header("📊 Motor Health Overview")

        if prediction == "Normal":

            st.markdown(
                f'<div class="status-normal">'
                f'<h2>🟢 MOTOR HEALTH: NORMAL</h2>'
                f'<h3>Predicted Condition: {prediction}</h3>'
                f'</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                f'<div class="status-fault">'
                f'<h2>🔴 MOTOR HEALTH: ABNORMAL</h2>'
                f'<h3>Detected Fault: {prediction}</h3>'
                f'</div>',
                unsafe_allow_html=True
            )


        # CONFIDENCE
        if confidence is not None:
            st.metric(
                "Model Prediction Confidence",
                f"{confidence:.2f}%"
            )


        # FEATURE CARDS
        st.subheader("📈 Vibration Features")

        col1, col2, col3 = st.columns(3)

        col1.metric("RMS", f"{features['RMS']:.4f}")
        col2.metric("Standard Deviation", f"{features['Std_Dev']:.4f}")
        col3.metric("Peak to Peak", f"{features['Peak_to_Peak']:.4f}")


        # VIBRATION GRAPH
        st.subheader("〰️ Vibration Signal Analysis")

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(vibration[:1000])

        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude")
        ax.set_title("Motor Vibration Waveform")
        ax.grid(True, alpha=0.3)

        fig.patch.set_facecolor("#17243a")
        ax.set_facecolor("#17243a")

        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")

        st.pyplot(fig)
        plt.close(fig)


        # FEATURE TABLE
        st.subheader("🔍 Extracted Feature Details")
        st.dataframe(feature_df, use_container_width=True)


        # PDF DOWNLOAD
        st.divider()
        st.subheader("📄 Download Analysis Report")

        pdf_data = create_pdf_report(
            prediction,
            features,
            confidence
        )

        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_data,
            file_name="MotorGuard_AI_Report.pdf",
            mime="application/pdf"
        )

        st.success("Vibration analysis completed successfully!")


    except Exception as e:
        st.error(f"Unable to analyze this file: {e}")


else:
    st.info("👆 Upload a MATLAB (.mat) file to begin motor analysis.")


# LOAD PREDICTION HISTORY
st.divider()
st.header("📜 Prediction History")

if HISTORY_PATH.exists():

    history_df = pd.read_csv(HISTORY_PATH)

    history_df["Date and Time"] = pd.to_datetime(
        history_df["Date and Time"],
        errors="coerce"
    )

    st.metric("Total Predictions", len(history_df))

    # SEARCH AND FILTER
    st.subheader("🔎 Search and Filter")

    search_text = st.text_input(
        "Search Dataset",
        placeholder="Example: 97.mat"
    )

    conditions = ["All"] + sorted(
        history_df["Predicted Condition"].dropna().unique().tolist()
    )

    selected_condition = st.selectbox(
        "Filter by Motor Condition",
        conditions
    )

    valid_dates = history_df["Date and Time"].dropna()

    if not valid_dates.empty:

        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()

        date_range = st.date_input(
            "Filter by Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

    else:
        date_range = ()


    # APPLY FILTERS
    filtered_history = history_df.copy()

    if search_text:
        filtered_history = filtered_history[
            filtered_history["Dataset"].astype(str).str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    if selected_condition != "All":
        filtered_history = filtered_history[
            filtered_history["Predicted Condition"] == selected_condition
        ]

    if len(date_range) == 2:

        start_date, end_date = date_range

        filtered_history = filtered_history[
            filtered_history["Date and Time"].dt.date.between(
                start_date,
                end_date
            )
        ]


    # DISPLAY HISTORY
    st.subheader("📋 Filtered History")

    st.metric("Matching Records", len(filtered_history))

    if not filtered_history.empty:

        display_history = filtered_history.copy()

        display_history["Date and Time"] = (
            display_history["Date and Time"].dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )

        st.dataframe(
            display_history.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv_data = display_history.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Filtered History",
            data=csv_data,
            file_name="MotorGuard_Filtered_History.csv",
            mime="text/csv"
        )

    else:
        st.warning("No matching prediction records found.")


    # MOTOR HEALTH ANALYTICS
    st.divider()
    st.header("📊 Motor Health Analytics Dashboard")

    total_predictions = len(history_df)

    normal_count = (
        history_df["Predicted Condition"] == "Normal"
    ).sum()

    abnormal_count = total_predictions - normal_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Normal Predictions", int(normal_count))
    col3.metric("Abnormal Predictions", int(abnormal_count))


    # FAULT DISTRIBUTION
    st.subheader("⚙️ Fault Distribution")

    condition_counts = history_df[
        "Predicted Condition"
    ].value_counts()

    if not condition_counts.empty:

        fig1, ax1 = plt.subplots(figsize=(7, 5))

        ax1.pie(
            condition_counts.values,
            labels=condition_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax1.set_title("Motor Condition Distribution")

        st.pyplot(fig1)
        plt.close(fig1)


    # FAULT COMPARISON
    st.subheader("📈 Motor Fault Comparison")

    fig2, ax2 = plt.subplots(figsize=(9, 4))

    ax2.bar(
        condition_counts.index,
        condition_counts.values
    )

    ax2.set_xlabel("Motor Condition")
    ax2.set_ylabel("Number of Predictions")
    ax2.set_title("Predictions by Motor Condition")

    ax2.grid(axis="y", alpha=0.3)

    st.pyplot(fig2)
    plt.close(fig2)


    # PREDICTION TREND
    st.subheader("📅 Prediction Trend")

    trend_df = history_df.dropna(
        subset=["Date and Time"]
    ).copy()

    if not trend_df.empty:

        trend_df["Date"] = (
            trend_df["Date and Time"].dt.date
        )

        daily_counts = (
            trend_df.groupby("Date")
            .size()
            .reset_index(name="Predictions")
        )

        fig3, ax3 = plt.subplots(figsize=(10, 4))

        ax3.plot(
            daily_counts["Date"],
            daily_counts["Predictions"],
            marker="o"
        )

        ax3.set_xlabel("Date")
        ax3.set_ylabel("Number of Predictions")
        ax3.set_title("Daily Motor Analysis Trend")

        ax3.grid(True, alpha=0.3)

        plt.xticks(rotation=30)

        st.pyplot(fig3)
        plt.close(fig3)

    else:
        st.info("No valid dates available for trend analysis.")


else:

    st.info(
        "No prediction history available. "
        "Upload a dataset to create your first record."
    )

# CONFUSION MATRIX DISPLAY

st.divider()
st.header("📊 Model Confusion Matrix")

confusion_path = BASE_DIR / "confusion_matrix.csv"

if confusion_path.exists():

    confusion_df = pd.read_csv(
        confusion_path,
        index_col=0
    )

    st.subheader("Actual vs Predicted Motor Conditions")

    st.dataframe(
        confusion_df,
        use_container_width=True
    )

else:
    st.warning("Confusion Matrix file not found.")
# MODEL PERFORMANCE METRICS

st.divider()
st.header("🎯 Model Performance Metrics")

if "confusion_df" in globals():

    cm = confusion_df.values

    total = cm.sum()
    correct = cm.trace()

    accuracy_value = correct / total if total > 0 else 0

    precision_values = []
    recall_values = []
    f1_values = []

    for i in range(len(cm)):

        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    precision_value = sum(precision_values) / len(precision_values)
    recall_value = sum(recall_values) / len(recall_values)
    f1_value = sum(f1_values) / len(f1_values)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy_value * 100:.2f}%")
    col2.metric("Precision", f"{precision_value * 100:.2f}%")
    col3.metric("Recall", f"{recall_value * 100:.2f}%")
    col4.metric("F1 Score", f"{f1_value * 100:.2f}%")

else:
    st.warning("Confusion Matrix data not available.")
# FOOTER
st.divider()

st.caption(
    "MotorGuard AI | Intelligent Motor Health Monitoring System | "
    "Dataset-based demonstration"
)
