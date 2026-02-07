import yfinance as yf
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download sentiment tool
nltk.download('vader_lexicon')

print("Downloading stock data...")
stock = yf.download("AAPL", start="2023-01-01", end="2024-01-01")

# Fake news headlines (for learning)
news = [
    "Market is very optimistic about Apple growth",
    "Investors fear recession and sell stocks",
    "Strong earnings report boosts confidence",
    "Economic uncertainty causes market panic",
    "Apple shares rise on positive outlook"
]

# Sentiment analysis
sia = SentimentIntensityAnalyzer()
scores = []

for text in news:
    score = sia.polarity_scores(text)['compound']
    scores.append(score)

print("\nSentiment Scores:")
for n, s in zip(news, scores):
    print(n, "->", s)

print("\nAverage Sentiment:", sum(scores) / len(scores))
