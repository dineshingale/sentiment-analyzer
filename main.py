from src.database import fetch_data_from_bigquery
from src.preprocess import TextPreprocessor
from src.train import train_model
from src.predict import SentimentPredictor
from sklearn.metrics import classification_report, accuracy_score

def main():
    
    # fetch and process training data (80% split)
    raw_train_df = fetch_data_from_bigquery(split="train")
    preprocessor = TextPreprocessor()
    processed_train_df = preprocessor.pipeline(raw_train_df, text_column='review')
    
    # train and save the model assets
    train_model(processed_train_df)
   
    
    # fetch completely separate evaluation data (20% split)
    raw_test_df = fetch_data_from_bigquery(split="test")
    
    # instantiate our predictor
    predictor = SentimentPredictor()
    
    # predict on each row from the BigQuery test dataset
    
    y_true = raw_test_df['label'].tolist()
    y_pred = []
    
    for review in raw_test_df['review']:
        prediction = predictor.predict(review)
        y_pred.append(prediction)
        
    # print final validation results
    print("\n--- Final Evaluation on BigQuery Test Split ---")
    print(f"Accuracy Score: {accuracy_score(y_true, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    main()
