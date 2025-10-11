# Dataset Setup Script for Credit Card Fraud Detection

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import urllib.request
import zipfile
import sys

def check_dataset():
    """Check if dataset exists and provide guidance"""
    dataset_path = "creditcard.csv"
    
    print("🔍 Checking for dataset...")
    
    if os.path.exists(dataset_path):
        print(f"✅ Dataset found: {dataset_path}")
        df = pd.read_csv(dataset_path)
        print(f"📊 Dataset shape: {df.shape}")
        print(f"📈 Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
        return True
    else:
        print("❌ Dataset not found: creditcard.csv")
        print("\n📥 HOW TO GET THE DATASET:")
        print("="*50)
        print("1. Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("2. Click 'Download' (requires Kaggle account)")
        print("3. Extract creditcard.csv to this directory")
        print("4. Run this script again")
        print("\n💡 Alternative: Run with --synthetic flag to generate synthetic data")
        return False

def generate_synthetic_data(n_samples=10000, fraud_rate=0.002):
    """Generate synthetic credit card transaction data"""
    print(f"🔬 Generating {n_samples} synthetic transactions...")
    
    np.random.seed(42)
    
    # Normal transactions (majority)
    n_normal = int(n_samples * (1 - fraud_rate))
    n_fraud = n_samples - n_normal
    
    # Time feature (seconds in a day)
    time_normal = np.random.uniform(0, 86400, n_normal)
    time_fraud = np.random.uniform(0, 86400, n_fraud)
    
    # Amount feature (normal transactions: smaller amounts, fraud: larger amounts)
    amount_normal = np.random.lognormal(mean=3, sigma=1, size=n_normal)
    amount_fraud = np.random.lognormal(mean=5, sigma=1.5, size=n_fraud)
    
    # V1-V28 features (PCA components)
    # Normal transactions: centered around 0
    v_features_normal = np.random.randn(n_normal, 28)
    
    # Fraud transactions: slightly different distribution
    v_features_fraud = np.random.randn(n_fraud, 28) + np.random.randn(28) * 0.5
    
    # Create DataFrames
    normal_data = pd.DataFrame({
        'Time': time_normal,
        'Amount': amount_normal,
        'Class': 0
    })
    
    fraud_data = pd.DataFrame({
        'Time': time_fraud,
        'Amount': amount_fraud,
        'Class': 1
    })
    
    # Add V features
    for i in range(28):
        normal_data[f'V{i+1}'] = v_features_normal[:, i]
        fraud_data[f'V{i+1}'] = v_features_fraud[:, i]
    
    # Combine and shuffle
    df = pd.concat([normal_data, fraud_data], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Normalize Amount
    scaler = StandardScaler()
    df['Amount'] = scaler.fit_transform(df[['Amount']])
    
    # Reorder columns to match original dataset
    columns_order = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    df = df[columns_order]
    
    # Save synthetic dataset
    df.to_csv('creditcard_synthetic.csv', index=False)
    
    print(f"✅ Synthetic dataset created: creditcard_synthetic.csv")
    print(f"📊 Shape: {df.shape}")
    print(f"📈 Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
    
    return df

def prepare_processed_data(dataset_path):
    """Prepare processed train/test datasets"""
    print(f"🔄 Processing dataset: {dataset_path}")
    
    # Load data
    df = pd.read_csv(dataset_path)
    
    # Basic preprocessing (same as 01_preprocess.py)
    print("Preprocessing steps:")
    print(f"  • Original shape: {df.shape}")
    print(f"  • Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
    
    # Drop Time column for model training (keep for analysis)
    X = df.drop(columns=['Class', 'Time'])
    y = df['Class']
    
    # Scale Amount feature
    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])
    
    # Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"  • Training set: {X_train.shape[0]} samples")
    print(f"  • Test set: {X_test.shape[0]} samples")
    
    # Save processed datasets
    train_data = X_train.copy()
    train_data['Class'] = y_train
    test_data = X_test.copy() 
    test_data['Class'] = y_test
    
    train_data.to_csv('train_processed.csv', index=False)
    test_data.to_csv('test_processed.csv', index=False)
    
    print("✅ Processed datasets saved:")
    print("  • train_processed.csv")
    print("  • test_processed.csv")
    
    return X_train, X_test, y_train, y_test

def main():
    """Main function to setup dataset"""
    print("🎯 Credit Card Fraud Detection - Dataset Setup")
    print("=" * 50)
    
    # Check command line arguments
    if "--synthetic" in sys.argv:
        print("🔬 Generating synthetic data...")
        df = generate_synthetic_data()
        prepare_processed_data('creditcard_synthetic.csv')
        
    elif "--help" in sys.argv or "-h" in sys.argv:
        print("\nUsage:")
        print("  python setup_dataset.py              # Check for real dataset")
        print("  python setup_dataset.py --synthetic  # Generate synthetic data")
        print("  python setup_dataset.py --help       # Show this help")
        
    else:
        # Try to find real dataset
        if check_dataset():
            prepare_processed_data('creditcard.csv')
        else:
            print("\n🤖 Want to start with synthetic data?")
            print("Run: python setup_dataset.py --synthetic")
    
    print("\n🎉 Dataset setup complete!")
    print("\n📋 Next Steps:")
    print("1. Train models: python \"what i have\\02_baseline.py\"")
    print("2. Start API: python \"what i have\\api.py\"")
    print("3. Test system: python \"what i have\\test_api.py\"")
    print("4. Run streaming: python streaming\\kafka_producer.py")

if __name__ == "__main__":
    main()