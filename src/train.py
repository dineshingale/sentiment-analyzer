import joblib
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score

def train_model(df: pd.DataFrame):
    
    # separate features and target labels
    X = df['cleaned_text']
    y = df['label']
    
    # split dataset into 80% Training and 20% Testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    
    # vectorize text using TF-IDF (removes words that appear in >70% or <2 reviews)
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_df=0.7, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # initialize and train the Multinomial Naive Bayes Classifier
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # evaluate the model's performance on unseen test data
    y_pred = model.predict(X_test_vec)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # save the trained model assets locally
    os.makedirs('data', exist_ok=True)
    joblib.dump(vectorizer, 'data/tfidf_vectorizer.pkl')
    joblib.dump(model, 'data/naive_bayes_model.pkl')
    print("Successfully saved vectorizer and model to the 'data/' directory.")
    
    return model, vectorizer
