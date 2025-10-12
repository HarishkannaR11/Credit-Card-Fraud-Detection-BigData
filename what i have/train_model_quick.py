#!/usr/bin/env python3
"""
Quick Model Training Script
Generates synthetic credit card data and trains a compatible Random Forest model
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

def generate_synthetic_data(n_samples=10000):
    """Generate synthetic credit card transaction data"""
    print(f"Generating {n_samples} synthetic credit card transactions...")
    
    np.random.seed(42)  # For reproducible results
    
    # Generate features similar to the PCA-transformed features in the original dataset
    data = {}
    
    # Time feature (seconds)
    data['Time'] = np.random.uniform(0, 172800, n_samples)  # 48 hours worth
    
    # Generate V1-V28 (PCA features) - normal distribution with different scales
    for i in range(1, 29):
        if i <= 14:
            # First half - smaller variance
            data[f'V{i}'] = np.random.normal(0, 1.5, n_samples)
        else:
            # Second half - larger variance  
            data[f'V{i}'] = np.random.normal(0, 2.5, n_samples)
    
    # Amount feature (transaction amounts)
    data['Amount'] = np.random.lognormal(mean=3, sigma=1.5, size=n_samples)
    data['Amount'] = np.clip(data['Amount'], 0, 25000)  # Clip extreme values
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Generate fraud labels (approximately 0.2% fraud rate - realistic)
    fraud_probability = 0.002
    df['Class'] = np.random.binomial(1, fraud_probability, n_samples)
    
    # Make fraud transactions more distinctive
    fraud_mask = df['Class'] == 1
    if fraud_mask.sum() > 0:
        # Fraud transactions often have:
        # - Higher amounts on average
        df.loc[fraud_mask, 'Amount'] *= np.random.uniform(1.5, 5, fraud_mask.sum())
        
        # - Different patterns in PCA features
        for i in [1, 2, 3, 11, 12, 14]:
            df.loc[fraud_mask, f'V{i}'] += np.random.normal(2, 1, fraud_mask.sum())
    
    return df

def train_model(df):
    """Train Random Forest model on the data"""
    print("Training Random Forest model...")
    
    # Prepare features and target
    feature_cols = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    X = df[feature_cols]
    y = df['Class']
    
    print(f"Dataset shape: {X.shape}")
    print(f"Fraud rate: {y.mean():.4f} ({y.sum()} fraud out of {len(y)} transactions)")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced',  # Handle class imbalance
        n_jobs=-1
    )
    
    rf_model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_score = rf_model.score(X_train_scaled, y_train)
    test_score = rf_model.score(X_test_scaled, y_test)
    
    print(f"Training accuracy: {train_score:.4f}")
    print(f"Test accuracy: {test_score:.4f}")
    
    # Predict probabilities on test set
    y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate some basic metrics
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
    
    y_pred = rf_model.predict(X_test_scaled)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.5
    
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    
    return rf_model, scaler

def save_model(model, scaler, model_path="rf_model.joblib"):
    """Save the trained model"""
    print(f"Saving model to {model_path}...")
    
    # Create a model package with both model and scaler
    model_package = {
        'model': model,
        'scaler': scaler,
        'feature_names': ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'],
        'version': '1.0.0',
        'description': 'Random Forest Credit Card Fraud Detection Model'
    }
    
    joblib.dump(model_package, model_path)
    print(f"✅ Model saved successfully!")
    
    return model_package

def main():
    """Main training pipeline"""
    print("=" * 60)
    print("   CREDIT CARD FRAUD DETECTION - MODEL TRAINING")  
    print("=" * 60)
    print()
    
    # Generate data
    df = generate_synthetic_data(n_samples=20000)
    
    # Train model
    model, scaler = train_model(df)
    
    # Save model
    model_package = save_model(model, scaler)
    
    print()
    print("=" * 60)
    print("   TRAINING COMPLETE!")
    print("=" * 60)
    print()
    print("✅ Model trained and saved as 'rf_model.joblib'")
    print("✅ Ready to use with the fraud detection API")
    print()
    print("Next steps:")
    print("1. Start the API: python api.py")
    print("2. Test predictions: curl http://localhost:5000/health")
    
    return model_package

if __name__ == "__main__":
    main()