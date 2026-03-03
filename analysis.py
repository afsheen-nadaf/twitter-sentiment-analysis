# person2_analysis.py
# This script handles the sentiment analysis and visualization part of the project.
# It reads the cleaned tweet data, calculates sentiment, and generates a bar chart.

import sys

# --- STAGE 1: IMPORTS & SETUP ---

# Spark-related imports
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf
from pyspark.sql.types import StringType, FloatType

# Sentiment analysis library
# Make sure to install it: pip install textblob
from textblob import TextBlob

# Data visualization libraries
# Make sure to install them: pip install pandas matplotlib seaborn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- STAGE 2: SENTIMENT ANALYSIS FUNCTIONS ---

# This function takes a string of text and returns its polarity score.
# Polarity is a float between -1.0 (very negative) and 1.0 (very positive).
def get_polarity(text):
    """
    Calculates the sentiment polarity of a given text using TextBlob.
    Returns None if the input text is None or empty.
    """
    if text:
        return TextBlob(text).sentiment.polarity
    return 0.0

# This function takes a polarity score and classifies it into a category.
def classify_sentiment(polarity):
    """
    Classifies a polarity score into 'Positive', 'Negative', or 'Neutral'.
    """
    if polarity > 0:
        return 'Positive'
    elif polarity < 0:
        return 'Negative'
    else:
        return 'Neutral'

# --- STAGE 3: SPARK PROCESSING ---

def main():
    # 1. Initialize a Spark Session with a Definitive Python Path
    # This is the most robust way to ensure Spark uses the correct Python executable on Windows.
    # It directly configures the Spark session instead of relying on environment variables.
    python_executable = sys.executable

    spark = SparkSession.builder \
        .appName("Twitter Sentiment Analysis - Part 2") \
        .master("local[*]") \
        .config("spark.python.worker.executable", python_executable) \
        .getOrCreate()

    print("Spark session created successfully.")

    # 2. Load the Cleaned Data
    # This script assumes a 'cleaned_tweets.csv' file exists, created by Person 1.
    # We must specify the schema to avoid issues with data type inference.
    try:
        cleaned_df = spark.read.csv(
            'cleaned_tweets.csv',
            header=True,
            inferSchema=True
        )
        # For robustness, let's assume the cleaned text column is named 'cleaned_tweet'
        # and handle potential missing values.
        cleaned_df = cleaned_df.na.fill({'cleaned_tweet': ''})

    except Exception as e:
        print("Error loading cleaned_tweets.csv.")
        print("Please ensure the file exists and is in the correct directory.")
        print(f"Details: {e}")
        spark.stop()
        return

    print("Cleaned tweet data loaded.")
    cleaned_df.show(5)

    # 3. Register the Python Functions as Spark UDFs (User Defined Functions)
    # This tells Spark how to use our Python functions on its DataFrames.
    get_polarity_udf = udf(get_polarity, FloatType())
    classify_sentiment_udf = udf(classify_sentiment, StringType())

    # 4. Apply the UDFs to the DataFrame
    # We create two new columns: 'polarity' and 'sentiment'.
    sentiment_df = cleaned_df.withColumn(
        "polarity",
        get_polarity_udf(col("cleaned_tweet"))
    )

    final_df = sentiment_df.withColumn(
        "sentiment",
        classify_sentiment_udf(col("polarity"))
    )

    print("Sentiment scores calculated and added to DataFrame:")
    final_df.select("cleaned_tweet", "polarity", "sentiment").show(10)

    # 5. Aggregate the Results
    # Count how many tweets fall into each sentiment category.
    sentiment_counts = final_df.groupBy("sentiment").count()

    print("Aggregated sentiment counts:")
    sentiment_counts.show()

    # --- STAGE 4: VISUALIZATION ---

    # 6. Convert to Pandas for Plotting
    # It's easier to plot with Pandas, and the aggregated data is small.
    pandas_df = sentiment_counts.toPandas()

    # 7. Create and Save the Bar Chart
    plt.figure(figsize=(10, 7))
    sns.set_theme(style="whitegrid")
    plot = sns.barplot(
        x='sentiment',
        y='count',
        data=pandas_df,
        palette={'Positive': 'mediumseagreen', 'Negative': 'indianred', 'Neutral': 'lightslategrey'},
        order=['Positive', 'Negative', 'Neutral'] # Set a consistent order
    )
    plot.set_title('Distribution of Twitter Sentiment', fontsize=16)
    plot.set_xlabel('Sentiment Category', fontsize=12)
    plot.set_ylabel('Number of Tweets', fontsize=12)

    # Save the figure to a file
    plt.savefig('sentiment_distribution.png')

    print("\nVisualization complete! Chart saved as 'sentiment_distribution.png'")

    # 8. Stop the Spark Session
    # Always do this at the end to release resources.
    spark.stop()


if __name__ == '__main__':
    main()

