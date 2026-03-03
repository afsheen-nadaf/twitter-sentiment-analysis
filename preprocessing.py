# preprocessing.py
# Task: Load raw Twitter data, clean it, and save the output.

import re
import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.sql.types import StringType
import nltk
from nltk.corpus import stopwords
# FIXED: Imported pandas for a more robust processing strategy
import pandas as pd

def initialize_spark():
    """Initializes and returns a Spark Session."""
    # This configuration is kept as it helps with other potential Spark issues.
    return SparkSession.builder \
        .appName("Twitter Data Preprocessing") \
        .master("local[*]") \
        .config("spark.driver.host", "127.0.0.1") \
        .getOrCreate()

def main():
    """Main execution function."""
    # These environment variables are good practice but the main fix is bypassing the Spark writer.
    project_path = os.getcwd()
    os.environ['HADOOP_HOME'] = project_path
    os.environ['PYSPARK_PYTHON'] = sys.executable
    os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

    spark = initialize_spark()

    # --- Step 1: Load the Dataset using Spark ---
    print("Loading raw tweet dataset from Kaggle...")
    try:
        raw_df = spark.read.csv("twitter_training.csv", header=False, inferSchema=True)
        df = raw_df.select(col("_c0").alias("id"), col("_c3").alias("tweet_content"))
    except Exception as e:
        print("\n--- ERROR ---")
        print("Could not load or process 'twitter_training.csv'.")
        print("Please make sure the file is in the same directory as this script.")
        print(f"Technical Details: {e}")
        print("-------------\n")
        spark.stop()
        return

    df = df.na.drop(subset=["tweet_content"])
    print("Raw DataFrame sample:")
    df.show(5, truncate=False)

    # --- Step 2: Clean Tweets using Pandas for Robustness ---
    print("\nConverting to Pandas DataFrame for robust processing...")
    pandas_df = df.toPandas()

    # Download stopwords once
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))

    # Define a standard Python function for cleaning.
    def clean_tweet_pandas(tweet):
        """Cleans a single tweet text."""
        if tweet is None or not isinstance(tweet, str):
            return None
        tweet = tweet.lower()
        tweet = re.sub(r'https?://\S+|www\.\S+', '', tweet)
        tweet = re.sub(r'@\w+', '', tweet)
        tweet = re.sub(r'#', '', tweet)
        tweet = re.sub(r'[^a-zA-Z\s]', '', tweet)
        words = tweet.split()
        cleaned_words = [word for word in words if word not in stop_words]
        return " ".join(cleaned_words)

    # Apply the cleaning function to the pandas column
    print("Cleaning tweets using Pandas...")
    pandas_df['cleaned_tweet'] = pandas_df['tweet_content'].apply(clean_tweet_pandas)

    print("\nCleaned Pandas DataFrame sample:")
    print(pandas_df[['tweet_content', 'cleaned_tweet']].head())

    # --- Step 3: Save the Cleaned Data using Pandas ---
    output_path = "cleaned_tweets.csv"
    print(f"\nSaving cleaned data to '{output_path}'...")
    
    # DEFINITIVE FIX: Use Pandas to write the CSV. This completely avoids the
    # problematic communication with the Spark/Java backend that was causing the crash.
    pandas_df[['id', 'cleaned_tweet']].to_csv(output_path, index=False, header=True)
    
    print("\nPreprocessing complete. Cleaned data saved successfully.")
    
    # Stop the Spark session now that we are done with it.
    spark.stop()

if __name__ == "__main__":
    main()

