import streamlit as st
import pickle
import re
import json
import pandas as pd
import matplotlib.pyplot as plt
from transformers import pipeline

# Load ML model
model = pickle.load(open('model/sentiment_model.pkl', 'rb'))
vectorizer = pickle.load(open('model/vectorizer.pkl', 'rb'))

# Load results
with open('model/results.json') as f:
    results = json.load(f)

# Load BERT model (pretrained)
bert_pipeline = pipeline("sentiment-analysis")

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

st.title("📊 Sentiment Analysis System (ML + BERT)")

# 🔥 Model Selection
model_choice = st.selectbox(
    "Choose Model",
    ["Basic Model (SVM)", "Advanced Model (BERT)"]
)

# 🔍 Prediction
st.header("🔍 Predict Sentiment")
user_input = st.text_area("Enter your review:")

if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter text")
    else:

        # 🔹 BASIC MODEL
        if model_choice == "Basic Model (SVM)":
            cleaned = preprocess(user_input)
            data = vectorizer.transform([cleaned])
            prediction = model.predict(data)[0]

            st.subheader("Result (SVM Model):")

            if prediction == "positive":
                st.success("😊 Positive")
            elif prediction == "negative":
                st.error("😡 Negative")
            else:
                st.warning("😐 Neutral")

        # 🔹 BERT MODEL
        else:
            result = bert_pipeline(user_input)[0]
            label = result['label']
            score = result['score']

            st.subheader("Result (BERT Model):")

            # Convert BERT labels
            if label == "POSITIVE":
                st.success(f"😊 Positive (Confidence: {score:.2f})")
            else:
                st.error(f"😡 Negative (Confidence: {score:.2f})")

# 📊 Model Comparison
st.header("📊 Model Performance")

df_results = pd.DataFrame(results).T
st.dataframe(df_results)

# Accuracy Graph
st.subheader("Accuracy Comparison")

fig, ax = plt.subplots()
ax.bar(df_results.index, df_results['accuracy'])
ax.set_ylabel("Accuracy")
plt.xticks(rotation=20)

st.pyplot(fig)