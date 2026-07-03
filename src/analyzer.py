"""Analyze sentiment of text using machine learning."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


class SentimentAnalyzer:
    """
    A simple sentiment analyzer that uses machine learning.
    
    The model learns from examples to classify text as positive, negative, or neutral.
    """
    
    def __init__(self):
        """
        Initialize the analyzer with a vectorizer and model.
        
        - Vectorizer: Converts text into numbers that the model can understand
        - Model: Logistic Regression - a simple and effective classifier
        """
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.model = LogisticRegression(max_iter=200)
        self.is_trained = False
    
    def train(self, texts, labels):
        """
        Train the sentiment analyzer on examples.
        
        Args:
            texts (list): List of review texts
            labels (list): List of sentiment labels (0=negative, 1=neutral, 2=positive)
        """
        # Convert text to numbers
        X = self.vectorizer.fit_transform(texts)
        
        # Split into training (80%) and testing (20%) data
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42
        )
        
        # Train the model
        self.model.fit(X_train, y_train)
        
        # Check how well it works
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✓ Model trained successfully!")
        print(f"  Accuracy: {accuracy * 100:.1f}%")
        print(f"\n📊 Detailed Results:")
        print(classification_report(
            y_test, y_pred,
            target_names=['Negative 😞', 'Neutral 😐', 'Positive 😊']
        ))
        
        self.is_trained = True
    
    def predict(self, text):
        """
        Predict the sentiment of a text.
        
        Args:
            text (str): The review text to analyze
        
        Returns:
            tuple: (sentiment_label, sentiment_name, confidence)
                - sentiment_label: 0 (negative), 1 (neutral), 2 (positive)
                - sentiment_name: Human-readable name
                - confidence: How confident the model is (0-100%)
        """
        if not self.is_trained:
            raise Exception("Model not trained yet! Call train() first.")
        
        # Convert text to numbers using the same vectorizer
        X = self.vectorizer.transform([text])
        
        # Get prediction and confidence
        prediction = self.model.predict(X)[0]
        confidence = max(self.model.predict_proba(X)[0]) * 100
        
        # Map number to sentiment name
        sentiment_names = {
            0: '😞 Negative',
            1: '😐 Neutral',
            2: '😊 Positive'
        }
        
        return prediction, sentiment_names[prediction], confidence
