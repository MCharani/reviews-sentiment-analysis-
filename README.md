# Review Sentiment Analysis System

## Overview

A Machine Learning and NLP project that analyzes customer reviews and predicts whether the sentiment is Positive or Negative.

The system uses TF-IDF Vectorization and Logistic Regression for sentiment classification and provides batch review analysis through a Streamlit web application.

## Features

* Predicts review sentiment (Positive/Negative)
* Supports batch analysis using CSV files
* Displays sentiment statistics
* Visualizes sentiment distribution
* Allows downloading analyzed results

## Tech Stack

* Python
* Pandas
* Scikit-Learn
* Streamlit
* TF-IDF
* Logistic Regression

## Model Performance

* Accuracy: 92.94%

## How to Run

```bash
pip install pandas scikit-learn streamlit joblib matplotlib

python -m streamlit run app.py
```

## Project Structure

* `app.py` – Streamlit application
* `sentiment_analysis.ipynb` – Model training notebook
* `sentiment_model.pkl` – Trained model
* `tfidf_vectorizer.pkl` – Saved TF-IDF vectorizer


