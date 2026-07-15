import joblib
import os
from src.preprocess import TextPreprocessor

class SentimentPredictor:
    def __init__(self):

        # paths to saved artifacts
        self.model_path = 'data/naive_bayes_model.pkl'
        self.vectorizer_path = 'data/tfidf_vectorizer.pkl'
        
        #  check that files exist before proceeding
        if not os.path.exists(self.model_path) or not os.path.exists(self.vectorizer_path):
            raise FileNotFoundError("Model assets missing. Please run main.py to train the model first.")
            
        # load artifacts and initialize the processing module
        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.preprocessor = TextPreprocessor()

    def predict(self, raw_review: str) -> str:
        
        # preprocess text string
        cleaned = self.preprocessor.clean_text(raw_review)
        
        # transform the cleaned text using the existing vocabulary arrays
        vectorized = self.vectorizer.transform([cleaned])
        
        # infer class probability metrics
        prediction = self.model.predict(vectorized)[0]
        

        return prediction