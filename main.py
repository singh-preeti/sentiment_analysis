"""Main application - Run this file to analyze sentiments!"""

from src.data_loader import load_data, show_sample
from src.preprocessor import preprocess
from src.analyzer import SentimentAnalyzer


def main():
    """
    Main function - runs the entire sentiment analysis pipeline.
    """
    print("\n" + "="*80)
    print("       🎯 SENTIMENT ANALYSIS APPLICATION 🎯")
    print("="*80)
    
    # Step 1: Load data
    print("\n📥 Step 1: Loading data...")
    data = load_data('data/products.csv')
    show_sample(data)
    
    # Step 2: Map ratings to sentiment labels
    # Ratings 1-2 = Negative, 3 = Neutral, 4-5 = Positive
    print("\n🏷️  Step 2: Converting ratings to sentiment labels...")
    data['sentiment'] = data['rating'].apply(
        lambda x: 0 if x <= 2 else (1 if x == 3 else 2)
    )
    
    sentiment_names = {0: 'Negative 😞', 1: 'Neutral 😐', 2: 'Positive 😊'}
    print("\nSentiment distribution in our data:")
    for sentiment_id, name in sentiment_names.items():
        count = (data['sentiment'] == sentiment_id).sum()
        percentage = (count / len(data)) * 100
        print(f"  {name}: {count} reviews ({percentage:.0f}%)")
    
    # Step 3: Clean and prepare text
    print("\n🧹 Step 3: Cleaning text...")
    data['processed_review'] = data['review'].apply(preprocess)
    print("✓ Text cleaned (removed punctuation, stopwords, etc.)")
    
    # Step 4: Train the sentiment analyzer
    print("\n🤖 Step 4: Training sentiment analyzer...")
    analyzer = SentimentAnalyzer()
    analyzer.train(data['processed_review'].values, data['sentiment'].values)
    
    # Step 5: Test with new reviews
    print("\n" + "="*80)
    print("🧪 TEST: Analyzing new reviews")
    print("="*80)
    
    test_reviews = [
        "This product is absolutely amazing I love it so much",
        "Terrible quality waste of money very disappointed",
        "Its okay nothing special but acceptable",
        "Best purchase ever highly recommended",
        "Broke after one day very angry about this"
    ]
    
    for review in test_reviews:
        # Clean the review
        cleaned_review = preprocess(review)
        
        # Get sentiment
        prediction, sentiment_name, confidence = analyzer.predict(cleaned_review)
        
        # Display results
        print(f"\n📝 Review: {review}")
        print(f"  Sentiment: {sentiment_name} (Confidence: {confidence:.1f}%)")
    
    print("\n" + "="*80)
    print("✅ Analysis complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
