"""
Data loading and preprocessing utilities for MLP training.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_heart_disease_data():
    """
    Load the Heart Disease dataset from UCI repository.
    
    Returns:
        pd.DataFrame: Heart disease dataset
    """
    # UCI Heart Disease dataset URL
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    # Column names for the dataset
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    
    try:
        # Load the dataset
        df = pd.read_csv(url, names=column_names, na_values='?')
        print(f"Dataset loaded successfully: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading dataset from URL: {e}")
        print("Creating a sample dataset for demonstration...")
        # Create sample data if download fails
        return create_sample_heart_data()


def create_sample_heart_data():
    """
    Create a sample heart disease dataset for demonstration.
    
    Returns:
        pd.DataFrame: Sample dataset
    """
    np.random.seed(42)
    n_samples = 300
    
    data = {
        'age': np.random.randint(30, 80, n_samples),
        'sex': np.random.randint(0, 2, n_samples),
        'cp': np.random.randint(0, 4, n_samples),
        'trestbps': np.random.randint(90, 200, n_samples),
        'chol': np.random.randint(150, 400, n_samples),
        'fbs': np.random.randint(0, 2, n_samples),
        'restecg': np.random.randint(0, 3, n_samples),
        'thalach': np.random.randint(80, 200, n_samples),
        'exang': np.random.randint(0, 2, n_samples),
        'oldpeak': np.random.uniform(0, 6, n_samples),
        'slope': np.random.randint(0, 3, n_samples),
        'ca': np.random.randint(0, 4, n_samples),
        'thal': np.random.randint(0, 4, n_samples),
    }
    
    df = pd.DataFrame(data)
    # Create target based on some features (simplified simulation)
    df['target'] = ((df['age'] > 55) & (df['chol'] > 250)).astype(int)
    
    return df


def preprocess_data(df, test_size=0.2, random_state=42):
    """
    Preprocess the dataset for training.
    
    Args:
        df (pd.DataFrame): Input dataset
        test_size (float): Proportion of test set
        random_state (int): Random seed for reproducibility
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    # Handle missing values
    df = df.dropna()
    
    # Convert target to binary (0: no disease, 1: disease)
    # Original dataset: 0 = no disease, 1-4 = disease
    df['target'] = (df['target'] > 0).astype(int)
    
    # Separate features and target
    X = df.drop('target', axis=1).values
    y = df['target'].values.reshape(-1, 1)  # Reshape for compatibility
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Standardize features (z-score normalization)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"\nDataset preprocessed:")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Class distribution (train): {np.bincount(y_train.flatten())}")
    
    return X_train, X_test, y_train, y_test


def load_iris_data():
    """
    Load IRIS dataset for binary classification (alternative dataset).
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    from sklearn.datasets import load_iris
    
    iris = load_iris()
    X = iris.data
    # Binary classification: Setosa (0) vs Non-Setosa (1)
    y = (iris.target != 0).astype(int).reshape(-1, 1)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"\nIRIS dataset loaded (binary classification):")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Test data loading
    print("Testing Heart Disease dataset loading...")
    df = load_heart_disease_data()
    X_train, X_test, y_train, y_test = preprocess_data(df)
    print("\n✓ Data loading and preprocessing successful!")
