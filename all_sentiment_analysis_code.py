import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt

df = pd.read_csv("dataset/reviews.csv")

def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["review"].apply(get_sentiment)

print(df)

sentiment_counts = df["Sentiment"].value_counts()

print(sentiment_counts)

plt.figure(figsize=(6,5))
sentiment_counts.plot(kind='bar')

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()

plt.savefig("visuals/sentiment_distribution.png")
plt.show()