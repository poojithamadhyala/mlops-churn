# src/data_pipeline.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

# Absolute path to your CSV
RAW_FILE = r"C:\Users\POOJITHA\Desktop\ProjectPP\mlOps-churn\data\raw\teleco_churn.csv"
PROCESSED_DATA_FOLDER = r"C:\Users\POOJITHA\Desktop\ProjectPP\mlOps-churn\data\processed"

def load_data(file_path):
    """Load CSV data"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"CSV file not found at {file_path}. Please check the path."
        )
    df = pd.read_csv(file_path)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def preprocess_data(df):
    """Clean and encode data"""
    # Drop customerID column if exists
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    
    # Fill missing values (example: TotalCharges)
    df = df.fillna(0)

    # Encode categorical columns
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Split features and target
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # Train/test split (stratified to maintain churn ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, label_encoders

def save_processed_data(X_train, X_test, y_train, y_test, folder=PROCESSED_DATA_FOLDER):
    """Save processed CSVs"""
    os.makedirs(folder, exist_ok=True)
    X_train.to_csv(os.path.join(folder, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(folder, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(folder, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(folder, "y_test.csv"), index=False)
    print(f"Processed data saved to {folder}")

if __name__ == "__main__":
    try:
        df = load_data(RAW_FILE)
    except FileNotFoundError as e:
        print(e)
        exit(1)

    X_train, X_test, y_train, y_test, _ = preprocess_data(df)
    save_processed_data(X_train, X_test, y_train, y_test)
