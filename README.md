# AI SMS Spam Detection System

## Project Overview
The AI SMS Spam Detection System is a Machine Learning and Natural Language Processing (NLP) application that automatically identifies whether an SMS message is legitimate (Ham) or spam.

The project uses TF-IDF for text feature extraction and Logistic Regression for classification. A Streamlit dashboard provides an interactive interface where users can enter messages and view prediction results.

## Features
- SMS spam and legitimate message classification
- NLP text preprocessing
- TF-IDF text vectorization
- Logistic Regression machine learning model
- Spam and legitimate probability display
- Interactive Streamlit dashboard
- Model performance metrics
- Confusion matrix visualization
- ROC curve and AUC score
- Prediction history
- CSV export functionality
- Custom dashboard styling

## Technologies Used
- Python
- Machine Learning
- Natural Language Processing (NLP)
- Scikit-learn
- Pandas
- NLTK
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Project Structure
```text
nlp-sentiment-analysis/
│
├── app_nlp.py
├── train_model.py
├── SMSSpamCollection
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── model_metrics.json
├── requirementsnlp.txt
└── README.md
```

## Machine Learning Workflow
1. Load the SMS Spam Collection dataset.
2. Clean and preprocess the text messages.
3. Convert text into numerical features using TF-IDF.
4. Split the dataset into training and testing sets.
5. Train a Logistic Regression classifier.
6. Evaluate model performance using classification metrics.
7. Save the trained model and vectorizer.
8. Deploy the model using Streamlit.

## Model Evaluation
The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC Curve
- ROC-AUC

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd nlp-sentiment-analysis
```

Install the dependencies:

```bash
pip install -r requirementsnlp.txt
```

## Train the Model

```bash
python train_model.py
```

## Run the Streamlit Application

```bash
streamlit run app_nlp.py
```

The application will open in your browser.

## Dataset
The project uses the SMS Spam Collection dataset containing SMS messages labelled as spam or ham.

## Future Improvements
- Experiment with advanced NLP models
- Improve spam detection recall
- Deploy the application to a cloud platform
- Add more real-world SMS testing
- Implement continuous model evaluation

## Author
AI and Machine Learning Project

## License
This project is intended for educational and portfolio purposes.

## 🚀 Live Demo

Try the application here:

[AI SMS Spam Detection Live App]([YOUR_STREAMLIT_APP_URL](https://ai-sms-spam-detection-barath.streamlit.app/))

## Application Screenshots

### Spam Detection
![Spam Detection](images/"C:\Users\USER\OneDrive\Documents\nlp-sentiment-analysis\venv\images\spam message .png")

### Legitimate Message Detection
![Legitimate Detection](images/"C:\Users\USER\OneDrive\Documents\nlp-sentiment-analysis\venv\images\legitimate message .png")
