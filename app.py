import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

st.title("Amazon Review Sentiment Analyzer")

st.write("Upload a CSV file containing reviews.")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.write(df.head())

    # Check required column
    if "review" not in df.columns:
        st.error("CSV must contain a column named 'review'")

    else:

        # Convert reviews to vectors
        review_vectors = vectorizer.transform(df["review"].astype(str))

        # Predict sentiment
        predictions = model.predict(review_vectors)

        # Add predictions to dataframe
        df["Sentiment"] = predictions

        st.subheader("Prediction Results")
        st.write(df.head())

        # Statistics
        positive_count = (df["Sentiment"] == "Positive").sum()
        negative_count = (df["Sentiment"] == "Negative").sum()
        total_reviews = len(df)

        st.subheader("Summary")

        st.write(f"Total Reviews: {total_reviews}")
        st.write(f"Positive Reviews: {positive_count}")
        st.write(f"Negative Reviews: {negative_count}")

        st.write(
            f"Positive Percentage: {(positive_count/total_reviews)*100:.2f}%"
        )

        st.write(
            f"Negative Percentage: {(negative_count/total_reviews)*100:.2f}%"
        )

        # Chart
        st.subheader("Sentiment Distribution")

        counts = df["Sentiment"].value_counts()

        fig, ax = plt.subplots()

        counts.plot(kind="bar", ax=ax)

        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Count")
        ax.set_title("Positive vs Negative Reviews")

        st.pyplot(fig)

        # Download results
        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Results",
            data=csv,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )