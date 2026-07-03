import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Read the data
print("Loading reviews...")
df = pd.read_csv('data.csv')
print(f"Loaded {len(df)} reviews\n")

# Create sentiment labels: 1=Positive (rating 4-5), 0=Negative (rating 1-2)
df['sentiment'] = df['rating'].apply(lambda x: 1 if x >= 4 else 0)

print("Sentiment breakdown:")
print(f"Positive reviews: {(df['sentiment'] == 1).sum()}")
print(f"Negative reviews: {(df['sentiment'] == 0).sum()}\n")

# Create a machine learning model
print("Training model...")
vectorizer = TfidfVectorizer(max_features=100)
X = vectorizer.fit_transform(df['review'])
model = LogisticRegression()
model.fit(X, df['sentiment'])
print("Model trained!\n")

# Test with new reviews
test_reviews = [
    "This product is amazing I love it",
    "Terrible waste of money",
    "Pretty good quality",
    "Worst product ever",
    "Perfect excellent service"
]

print("Testing new reviews:")
print("-" * 60)

for review in test_reviews:
    # Convert review to numbers
    X_test = vectorizer.transform([review])
    
    # Predict
    prediction = model.predict(X_test)[0]
    
    # Show result
    if prediction == 1:
        result = "POSITIVE 😊"
    else:
        result = "NEGATIVE 😞"
    
    print(f"Review: {review}")
    print(f"Result: {result}\n")
