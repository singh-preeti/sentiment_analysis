# Sentiment Analysis Application

A simple sentiment analysis application that analyzes product reviews and classifies them as positive, negative, or neutral.

## Project Structure

```
sentiment_analysis/
├── data/
│   └── products.csv          # Sample product reviews dataset
├── src/
│   ├── data_loader.py        # Load CSV data
│   ├── preprocessor.py       # Clean and prepare text
│   └── analyzer.py           # Analyze sentiment
├── main.py                   # Run the application
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## What This App Does

1. **Loads Data**: Reads product reviews from a CSV file
2. **Cleans Text**: Removes punctuation, converts to lowercase, removes unnecessary words
3. **Analyzes Sentiment**: Uses a simple machine learning model to classify reviews as:
   - ⭐ **Positive** (rating 4-5)
   - ⭐⭐⭐ **Neutral** (rating 3)
   - ☹️ **Negative** (rating 1-2)

## Installation

```bash
# Install required packages
pip install -r requirements.txt
```

## Usage

```bash
# Run the application
python main.py
```

## What You'll Learn

- How to load CSV data with pandas
- How to clean and prepare text for analysis
- How to use scikit-learn for machine learning
- Basic sentiment classification
