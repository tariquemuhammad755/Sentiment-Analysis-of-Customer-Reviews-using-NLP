import pandas as pd
import re
import os
import pickle
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

print("Training started...")

os.makedirs('model', exist_ok=True)

# Load dataset
df = pd.read_csv('data/twitter.csv', header=None)
df.columns = ['id', 'entity', 'sentiment', 'text']

df = df[['text', 'sentiment']]
df.dropna(inplace=True)

df['sentiment'] = df['sentiment'].str.lower()
df = df[df['sentiment'].isin(['positive', 'negative', 'neutral'])]

# Preprocessing
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

df['cleaned'] = df['text'].apply(preprocess)

# Balance dataset
min_count = df['sentiment'].value_counts().min()
df = df.groupby('sentiment').apply(lambda x: x.sample(min_count)).reset_index(drop=True)

# Features
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1,3), min_df=2)
X = vectorizer.fit_transform(df['cleaned'])
y = df['sentiment']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=300),
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC()
}

best_model = None
best_accuracy = 0

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, average='weighted')
    recall = recall_score(y_test, pred, average='weighted')
    f1 = f1_score(y_test, pred, average='weighted')

    results[name] = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    print(f"\n{name}")
    print("Accuracy:", acc)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model

# Save best model
pickle.dump(best_model, open('model/sentiment_model.pkl', 'wb'))
pickle.dump(vectorizer, open('model/vectorizer.pkl', 'wb'))

# 🔥 Save results to JSON
with open('model/results.json', 'w') as f:
    json.dump(results, f, indent=4)

print("\nBest Model Accuracy:", best_accuracy)
print("Training completed successfully!")