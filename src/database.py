import os
import pandas as pd
from google.cloud import bigquery

def fetchdata(split: str = "train") -> pd.DataFrame:

    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "credentials.json"
    client = bigquery.Client()
    
    # Using MOD on a hash of the text to split data cleanly into 80/20 parts
    if split == "train":
        where_clause = "ABS(MOD(FARM_FINGERPRINT(review), 5)) < 4"
        limit = 4000
    else:
        where_clause = "ABS(MOD(FARM_FINGERPRINT(review), 5)) = 4"
        limit = 1000

    query = f"""
        SELECT review, label 
        FROM `bigquery-public-data.imdb.reviews`
        WHERE label IN ('Positive', 'Negative')
          AND {where_clause}
        LIMIT {limit}
    """
    
    query_job = client.query(query)
    df = query_job.to_dataframe()
   
    
    return df