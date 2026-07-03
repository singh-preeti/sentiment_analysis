"""Load data from CSV file."""

import pandas as pd


def load_data(filepath):
    """
    Load product reviews from a CSV file.
    
    Args:
        filepath (str): Path to the CSV file
    
    Returns:
        DataFrame: Pandas dataframe with the data
    """
    data = pd.read_csv(filepath)
    print(f"✓ Loaded {len(data)} reviews")
    return data


def show_sample(data):
    """
    Display first few reviews.
    
    Args:
        data (DataFrame): The data to display
    """
    print("\n📄 Sample Reviews:")
    print("-" * 80)
    for idx, row in data.head(3).iterrows():
        print(f"Product: {row['product_name']}")
        print(f"Review: {row['review']}")
        print(f"Rating: {row['rating']}/5")
        print("-" * 80)
