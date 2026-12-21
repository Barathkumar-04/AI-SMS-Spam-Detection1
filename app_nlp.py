
# --------------------------------
# AI SMS SPAM DETECTION
# STREAMLIT DASHBOARD
# --------------------------------

import streamlit as st
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json

from train_model import clean_text

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="AI SMS Spam Detector",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------
# LOAD MODEL PERFORMANCE METRICS
# --------------------------------

base_path = os.path.dirname(os.path.abspath(__file__))

metrics_path = os.path.join(base_path, "model_metrics.json")

with open(metrics_path, "r") as file:
    metrics = json.load(file)

# --------------------------------
# CUSTOM CSS
# --------------------------------



st.markdown("""
<style>
/* Improve metric visibility */

[data-testid="stMetricLabel"] {
    color: #b0bec5 !important;
}

[data-testid="stMetricValue"] {
    color: #60a5fa !important;
    font-weight: bold;
}

/* Improve general text visibility */

.stMarkdown {
    color: #f1f5f9;
}
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
    border: 1px solid #60a5fa;
}

.stApp {
    background-color: #0e1117;
    color: white;
}

.main-title {
    font-size: 40px;
    font-weight: bold;
    color: #4da6ff;
}

.subtitle {
    font-size: 18px;
    color: #b0bec5;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}

/* Fix text visibility inside message input */
textarea {
    color: #222222 !important;
    background-color: #ffffff !important;
}

/* Fix placeholder text */
textarea::placeholder {
    color: #777777 !important;
}
textarea {
    color: #222222 !important;
    background-color: #ffffff !important;
    font-size: 16px !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():

    base_path = os.path.dirname(os.path.abspath(__file__))

    model = joblib.load(
        os.path.join(base_path, "sentiment_model.pkl")
    )

    vectorizer = joblib.load(
        os.path.join(base_path, "tfidf_vectorizer.pkl")
    )

    return model, vectorizer


model, vectorizer = load_model()
# --------------------------------
# PREDICTION HISTORY
# --------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# --------------------------------
# HEADER
# --------------------------------
# --------------------------------
# MODEL PERFORMANCE
# --------------------------------

st.subheader("📊 Model Performance")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")

col2.metric("Ham F1-Score", f"{metrics['ham_f1'] * 100:.2f}%")

col3.metric("Spam F1-Score", f"{metrics['spam_f1'] * 100:.2f}%")

col4.metric("Spam Recall", f"{metrics['spam_recall'] * 100:.2f}%")

col5.metric("ROC AUC Score", f"{metrics['roc_auc']:.4f}")

st.caption(
    "Performance measured on the 20% held-out test dataset "
    "using the SMS Spam Collection dataset."
)

st.divider()

# --------------------------------
# CONFUSION MATRIX VISUALIZATION
# --------------------------------

st.subheader("📉 Confusion Matrix")

st.write(
    "Visualization of the model's classification performance "
    "on the test dataset."
)

confusion_matrix_data = metrics["confusion_matrix"]

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(
    confusion_matrix_data,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"],
    ax=ax
)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

st.pyplot(fig)

# --------------------------------
# ROC CURVE VISUALIZATION
# --------------------------------

st.divider()

st.subheader("📈 ROC Curve")

fig_roc, ax_roc = plt.subplots(figsize=(6, 4))

ax_roc.plot(
    metrics["fpr"],
    metrics["tpr"],
    label=f"ROC Curve (AUC = {metrics['roc_auc']:.4f})"
)

ax_roc.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curve - SMS Spam Detection")

ax_roc.legend()
ax_roc.grid(True)

st.pyplot(fig_roc)

st.caption(
    "Rows represent actual classes, and columns represent predicted classes."
)

st.divider()

# --------------------------------
# APPLICATION HEADER
# --------------------------------


st.markdown(
    '<div class="main-title">🛡️ AI SMS Spam Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Powered Text Classification</div>',
    unsafe_allow_html=True
)

st.write(
    "Analyze SMS messages using Natural Language Processing "
    "and Logistic Regression."
)

st.divider()

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("📌 Project Information")

st.sidebar.write("**Algorithm:** Logistic Regression")

st.sidebar.write("**Feature Extraction:** TF-IDF")

st.sidebar.write("**Dataset:** SMS Spam Collection")

st.sidebar.write(
    f"**Model Accuracy:** {metrics['accuracy'] * 100:.2f}%"
)

st.sidebar.divider()

st.sidebar.subheader("🧪 Try Sample Messages")

sample_messages = {
    "Spam Example": "Congratulations! You won a free prize. Claim now!",
    "Legitimate Example": "Hi, are we meeting for lunch today?",
    "Bank Scam Example": "Your account is blocked. Click this link to verify your details."
}

sample_choice = st.sidebar.selectbox(
    "Select a sample",
    ["Choose a sample"] + list(sample_messages.keys())
)

# --------------------------------
# USER INPUT
# --------------------------------

st.subheader("📩 Message Analysis")

default_text = ""

if sample_choice != "Choose a sample":
    default_text = sample_messages[sample_choice]

user_text = st.text_area(
    "Enter an SMS message",
    value=default_text,
    placeholder="Type or paste a message here...",
    height=160
)

analyze_button = st.button(
    "🔍 Analyze Message",
    use_container_width=True
)

# --------------------------------
# PREDICTION
# --------------------------------

if analyze_button:

    if not user_text.strip():

        st.warning("Please enter a message before analyzing.")

    else:

        # Convert message into TF-IDF features
        text_vector = vectorizer.transform([clean_text(user_text)])

        # Predict message
        prediction = model.predict(text_vector)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(text_vector)[0]

        # Get spam probability
        legitimate_probability = probabilities[0]
        spam_probability = probabilities[1]

        # SAVE PREDICTION TO HISTORY
        result_label = "SPAM" if prediction == 1 else "LEGITIMATE"

        st.session_state.prediction_history.append({
            "Time": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Message": user_text,
            "Prediction": result_label,
            "Spam Probability": round(spam_probability * 100, 2),
            "Confidence": round(float(max(probabilities)) * 100, 2)
        })

        st.divider()

        st.subheader("📊 Analysis Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Classification",
                "🚨 SPAM" if prediction == 1 else "✅ LEGITIMATE"
            )

        with col2:
            st.metric(
                "Confidence",
                f"{float(max(probabilities)) * 100:.2f}%"
            )

        with col3:
            st.metric(
                "Message Length",
                f"{len(user_text)} characters"
            )

        st.divider()

        # RESULT DISPLAY

        if prediction == 1:

            st.error(
                "🚨 This message has been classified as SPAM."
            )

            st.warning(
                "Be cautious with unknown links, requests for "
                "money, and messages asking for personal details."
            )

        else:

            st.success(
                "✅ This message has been classified as LEGITIMATE."
            )

            st.info(
                "The model considers this message more likely "
                "to be legitimate. Always use caution with suspicious messages."
            )

        # PROBABILITY VISUALIZATION

        st.subheader("📈 Prediction Probability")

        col1, col2 = st.columns(2)

        with col1:

            st.write("Legitimate")

            st.progress(float(probabilities[0]))

            st.write(f"{float(probabilities[0]) * 100:.2f}%")

        with col2:

            st.write("Spam")

            st.progress(spam_probability)

            st.write(f"{spam_probability * 100:.2f}%")

        # MODEL INFORMATION

        with st.expander("ℹ️ About this prediction"):

            st.write(
                "The application uses a Logistic Regression classifier "
                "trained on the SMS Spam Collection dataset."
            )

            st.write(
                "TF-IDF converts text into numerical features "
                "before the model makes its prediction."
            )

            st.write(
                "The displayed probability is the model's estimated "
                "class probability, not a guarantee that the message "
                "is safe or harmful."
            )


# --------------------------------
# PREDICTION HISTORY
# --------------------------------

st.divider()

st.subheader("📜 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv_data = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Prediction History",
        data=csv_data,
        file_name="sms_prediction_history.csv",
        mime="text/csv"
    )

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()

else:

    st.info("No predictions yet. Analyze a message to build your history.")
# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "AI SMS Spam Detector | Python | NLP | Scikit-learn | Streamlit"
)

st.caption(
    "Educational machine learning project. "
    "Predictions may not always be correct."
)
