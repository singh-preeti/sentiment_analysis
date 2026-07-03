"""Clean and prepare text for sentiment analysis."""

import string
from nltk.corpus import stopwords
import nltk

# Download stopwords if not already available
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')


def clean_text(text):
    """
    Clean text by removing special characters and extra spaces.
    
    Args:
        text (str): Raw text to clean
    
    Returns:
        str: Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra spaces
    text = ' '.join(text.split())
    
    return text


def remove_stopwords(text):
    """
    Remove common words that don't add meaning (like 'the', 'is', 'a').
    
    Args:
        text (str): Cleaned text
    
    Returns:
        str: Text without stopwords
    """
    stop_words = set(stopwords.words('english'))
    words = text.split()
    filtered_words = [word for word in words if word not in stop_words]
    return ' '.join(filtered_words)


def preprocess(text):
    """
    Apply all cleaning steps to text.
    
    Args:
        text (str): Raw text
    
    Returns:
        str: Fully processed text
    """
    text = clean_text(text)
    text = remove_stopwords(text)
    return text


def preprocess_batch(texts):
    """
    Process multiple texts at once.
    
    Args:
        texts (list): List of text strings
    
    Returns:
        list: List of processed texts
    """
    return [preprocess(text) for text in texts]
