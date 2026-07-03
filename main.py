import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

print("="*60)
print("SENTIMENT ANALYSIS - IMPROVED VERSION")
print("="*60)

# Step 1: Load the data
print("\n1. Loading reviews...")
df = pd.read_csv('data.csv')
print(f"   Loaded {len(df)} reviews")

# Step 2: Create labels
# Positive: rating >= 4
# Negative: rating < 4
print("\n2. Creating labels...")
df['sentiment'] = df['rating'].apply(lambda x: 1 if x >= 4 else 0)

print(f"   Positive reviews: {(df['sentiment'] == 1).sum()}")
print(f"   Negative reviews: {(df['sentiment'] == 0).sum()}")

# Step 3: Split data for training and testing
print("\n3. Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    df['review'], df['sentiment'], test_size=0.2, random_state=42
)
print(f"   Training set: {len(X_train)} reviews")
print(f"   Test set: {len(X_test)} reviews")

# Step 4: Train the model
print("\n4. Training model...")
vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)

# Check accuracy
X_test_vec = vectorizer.transform(X_test)
accuracy = model.score(X_test_vec, y_test)
print(f"   Model accuracy on test set: {accuracy*100:.1f}%")

# Step 5: Test with new reviews
print("\n" + "="*60)
print("TESTING NEW REVIEWS")
print("="*60)

test_reviews = [
    "This product is amazing I love it",
    "Terrible waste of money",
    "Pretty good quality",
    "Worst product ever",
    "Perfect excellent service",
    "Broken does not work",
    "Best purchase ever"
]

for review in test_reviews:
    # Convert review to numbers
    X_new = vectorizer.transform([review])
    
    # Get prediction and confidence
    prediction = model.predict(X_new)[0]
    confidence = model.predict_proba(X_new)[0]
    
    # Show result
    if prediction == 1:
        result = "POSITIVE 😊"
        conf = confidence[1] * 100
    else:
        result = "NEGATIVE 😞"
        conf = confidence[0] * 100
    
    print(f"\nReview: {review}")
    print(f"Result: {result} ({conf:.0f}% confident)")

print("\n" + "="*60)
