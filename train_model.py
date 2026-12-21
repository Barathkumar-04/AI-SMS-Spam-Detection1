
# --------------------------------
# NLP SMS SPAM CLASSIFICATION
# MODEL TRAINING
# --------------------------------

import pandas as pd
import re
import nltk
import joblib
import os
import json

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import roc_curve, roc_auc_score

# --------------------------------
# DOWNLOAD NLTK DATA
# --------------------------------

nltk.download("stopwords")

stop_words = set(stopwords.words("english"))

# --------------------------------
# LOAD LOCAL DATASET
# --------------------------------

print("Loading local dataset...")

dataset_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "SMSSpamCollection"
)

df = pd.read_csv(
    dataset_path,
    sep="\t",
    header=None,
    names=["label", "text"]
)

print("Dataset loaded successfully!")
print("Total messages:", len(df))

print(df.head())
# --------------------------------
# DATA PREPROCESSING
# --------------------------------

def clean_text(text):
    text = text.lower()

    # Keep important spam-related words
    words = re.findall(r"\b[a-zA-Z]+\b", text)

    # Do not remove stopwords, because words like "you", "your",
    # and "now" can be important in spam messages
    return " ".join(words)

print("Cleaning text data...")

df["clean_text"] = df["text"].apply(clean_text)

# --------------------------------
# CONVERT LABELS
# --------------------------------

df["sentiment"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# --------------------------------
# FEATURES AND TARGET
# --------------------------------

X = df["clean_text"]
y = df["sentiment"]

# --------------------------------
# TRAIN TEST SPLIT
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------
# TF-IDF FEATURE EXTRACTION
# --------------------------------

print("Converting text into numerical features...")

vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# --------------------------------
# TRAIN MODEL
# --------------------------------

print("Training Logistic Regression model...")

model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# --------------------------------
# MODEL PREDICTION
# --------------------------------

y_pred = model.predict(X_test_tfidf)

# --------------------------------
# ROC CURVE AND AUC
# --------------------------------

y_prob = model.predict_proba(X_test_tfidf)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc_score = roc_auc_score(y_test, y_prob)

print("ROC AUC Score:", round(auc_score, 4))

# --------------------------------
# MODEL EVALUATION
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"]
))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, y_pred))

# --------------------------------
# SAVE MODEL PERFORMANCE METRICS
# --------------------------------

report = classification_report(
    y_test,
    y_pred,
    target_names=["Ham", "Spam"],
    output_dict=True
)

cm = confusion_matrix(y_test, y_pred)

metrics = {
    "accuracy": float(accuracy),
    "ham_f1": float(report["Ham"]["f1-score"]),
    "spam_f1": float(report["Spam"]["f1-score"]),
    "spam_recall": float(report["Spam"]["recall"]),
    "confusion_matrix": cm.tolist(),
    "roc_auc": float(auc_score),
    "fpr": fpr.tolist(),
    "tpr": tpr.tolist()
}


metrics_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "model_metrics.json"
)

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)

print("Model metrics saved to model_metrics.json")

# --------------------------------
# SAVE TRAINED MODEL
# --------------------------------

base_path = os.path.dirname(os.path.abspath(__file__))

joblib.dump(
    model,
    os.path.join(base_path, "sentiment_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(base_path, "tfidf_vectorizer.pkl")
)

print("\nModel saved successfully!")
print("Project training completed!")