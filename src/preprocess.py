import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# download mandatory NLTK text processing resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

class TextPreprocessor:
    def __init__(self):
        # cache stop words and initialize stemmer for speed
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def clean_text(self, text: str) -> str:
        
        
        if not isinstance(text, str):
            return ""
            
        # remove HTML tags like <br> found in reviews
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # convert to lowercase and strip whitespace
        text = text.lower().strip()
        
        # keep only letters (removes punctuation, special characters, digits)
        text = re.sub(r'[^a-z\s]', '', text)
        
        # tokenize (split text into individual words)
        words = word_tokenize(text)
        
        # filter out stop words and apply Porter Stemming
        cleaned_words = [
            self.stemmer.stem(word) 
            for word in words 
            if word not in self.stop_words
        ]
        
        # rejoin words back into a single string space-separated
        return " ".join(cleaned_words)

    def pipeline(self, df, text_column: str) -> pd.DataFrame:
        
    
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        return df
