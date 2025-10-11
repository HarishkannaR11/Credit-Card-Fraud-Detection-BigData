#!/usr/bin/env python3
"""
Credit Card Fraud Detection - Model Status Checker
This script checks the current status of ML models and provides guidance for running them.
"""

import os
import sys
import json
from datetime import datetime

def check_model_files():
    """Check if trained model files exist"""
    print("🔍 CHECKING MODEL FILES...")
    print("=" * 50)
    
    model_files = {
        "Random Forest Model": "what i have/rf_model.joblib",
        "Training Data": "train_processed.csv",
        "Test Data": "test_processed.csv", 
        "Original Dataset": "creditcard.csv",
        "Synthetic Dataset": "creditcard_synthetic.csv"
    }
    
    results = {}
    for name, path in model_files.items():
        exists = os.path.exists(path)
        size = os.path.getsize(path) if exists else 0
        results[name] = {"exists": exists, "path": path, "size": size}
        
        status = "✅" if exists else "❌"
        size_str = f"({size/1024/1024:.1f}MB)" if size > 1024*1024 else f"({size/1024:.1f}KB)" if size > 1024 else f"({size}B)"
        
        print(f"{status} {name}: {path}")
        if exists:
            print(f"    Size: {size_str}")
        print()
    
    return results

def analyze_model_performance():
    """Analyze the current model capabilities"""
    print("🤖 MODEL ANALYSIS...")
    print("=" * 50)
    
    try:
        import joblib
        import pandas as pd
        import numpy as np
        from sklearn.metrics import classification_report
        
        # Load model
        model_path = "what i have/rf_model.joblib"
        if os.path.exists(model_path):
            print("📊 Loading Random Forest model...")
            model = joblib.load(model_path)
            
            print(f"✅ Model Type: {type(model).__name__}")
            print(f"✅ Model Parameters:")
            for param, value in model.get_params().items():
                print(f"    {param}: {value}")
            
            # Check feature importance if available
            if hasattr(model, 'feature_importances_'):
                print(f"✅ Feature Importance Available: {len(model.feature_importances_)} features")
                
            # Load test data to evaluate
            if os.path.exists("test_processed.csv"):
                print("\n📈 Model Performance on Test Set:")
                test_data = pd.read_csv("test_processed.csv")
                X_test = test_data.drop('Class', axis=1)
                y_test = test_data['Class']
                
                # Predictions
                predictions = model.predict(X_test)
                probabilities = model.predict_proba(X_test)[:, 1]
                
                print(f"    Test samples: {len(X_test)}")
                print(f"    Fraud cases: {y_test.sum()} ({y_test.mean()*100:.2f}%)")
                print(f"    Predicted fraud: {predictions.sum()} ({predictions.mean()*100:.2f}%)")
                print(f"    Average fraud probability: {probabilities.mean():.4f}")
                print(f"    Max fraud probability: {probabilities.max():.4f}")
                
        else:
            print("❌ No trained model found at: what i have/rf_model.joblib")
            
    except ImportError as e:
        print(f"❌ Missing required packages: {e}")
        return False
    except Exception as e:
        print(f"❌ Error analyzing model: {e}")
        return False
    
    return True

def get_ml_algorithms_info():
    """Get information about ML algorithms used"""
    print("\n🧠 MACHINE LEARNING ALGORITHMS USED...")
    print("=" * 50)
    
    algorithms = {
        "Random Forest Classifier": {
            "file": "what i have/02_baseline.py",
            "description": "Ensemble method using multiple decision trees",
            "strengths": ["Handles imbalanced data well", "Feature importance", "Robust to outliers"],
            "parameters": ["n_estimators=200", "class_weight='balanced'", "random_state=42"],
            "use_case": "Primary fraud detection model"
        },
        "Logistic Regression": {
            "file": "what i have/02_baseline.py", 
            "description": "Linear model for binary classification",
            "strengths": ["Fast inference", "Interpretable", "Good baseline"],
            "parameters": ["max_iter=1000", "class_weight='balanced'", "solver='saga'"],
            "use_case": "Baseline comparison model"
        },
        "XGBoost (Optional)": {
            "file": "models/advanced_models.py",
            "description": "Gradient boosting framework",
            "strengths": ["High performance", "Feature importance", "Handles missing values"],
            "parameters": ["n_estimators=100", "learning_rate=0.1", "max_depth=6"],
            "use_case": "Advanced model for better accuracy"
        }
    }
    
    for name, info in algorithms.items():
        print(f"📊 {name}")
        print(f"    Description: {info['description']}")
        print(f"    File: {info['file']}")
        print(f"    Use Case: {info['use_case']}")
        print(f"    Key Parameters: {', '.join(info['parameters'])}")
        print(f"    Strengths: {', '.join(info['strengths'])}")
        
        # Check if file exists
        if os.path.exists(info['file']):
            print(f"    Status: ✅ Available")
        else:
            print(f"    Status: ❌ Not found")
        print()

def provide_next_steps():
    """Provide guidance on next steps"""
    print("🚀 NEXT STEPS & HOW TO RUN...")
    print("=" * 50)
    
    steps = [
        {
            "step": "1. Setup Dataset",
            "command": "python setup_dataset.py --synthetic",
            "description": "Generate synthetic data for testing"
        },
        {
            "step": "2. Train Models", 
            "command": 'python "what i have/02_baseline.py"',
            "description": "Train Random Forest and Logistic Regression models"
        },
        {
            "step": "3. Test Model Performance",
            "command": 'python "what i have/fraud_detection_rf.py"', 
            "description": "Evaluate model with precision-recall analysis"
        },
        {
            "step": "4. Start API Server",
            "command": 'python "what i have/api.py"',
            "description": "Start Flask API for real-time predictions"
        },
        {
            "step": "5. Test API Endpoint",
            "command": 'python "what i have/test_api.py"',
            "description": "Test the API with sample transactions"
        },
        {
            "step": "6. Start Streaming (Advanced)",
            "command": "docker-compose up -d",
            "description": "Run full enterprise pipeline with Kafka"
        }
    ]
    
    for step_info in steps:
        print(f"📋 {step_info['step']}")
        print(f"    Command: {step_info['command']}")
        print(f"    Purpose: {step_info['description']}")
        print()
    
    print("🔧 TROUBLESHOOTING TIPS:")
    print("• If packages are missing: pip install -r requirements.txt")
    print("• If API port is busy: Change port in api.py (default: 5000)")  
    print("• For Docker issues: Ensure Docker Desktop is running")
    print("• For performance: Use real dataset from Kaggle instead of synthetic")

def check_system_readiness():
    """Check if the system is ready to run"""
    print("🎯 SYSTEM READINESS CHECK...")
    print("=" * 50)
    
    checks = {
        "Python Environment": True,
        "Required Packages": False,
        "Dataset Available": False,
        "Model Trained": False,
        "API Ready": False
    }
    
    # Check packages
    try:
        import pandas, sklearn, joblib, numpy, flask
        checks["Required Packages"] = True
        print("✅ Required packages installed")
    except ImportError:
        print("❌ Missing required packages")
    
    # Check dataset
    if os.path.exists("train_processed.csv") and os.path.exists("test_processed.csv"):
        checks["Dataset Available"] = True
        print("✅ Processed dataset available")
    else:
        print("❌ Processed dataset not found")
    
    # Check model
    if os.path.exists("what i have/rf_model.joblib"):
        checks["Model Trained"] = True
        print("✅ Trained model available")
    else:
        print("❌ No trained model found")
    
    # Check API readiness
    if checks["Required Packages"] and checks["Model Trained"]:
        checks["API Ready"] = True
        print("✅ API ready to start")
    else:
        print("❌ API not ready (missing dependencies)")
    
    print(f"\n📊 Overall Readiness: {sum(checks.values())}/{len(checks)} checks passed")
    
    if all(checks.values()):
        print("🎉 System is READY! You can start using the fraud detection system.")
    else:
        print("⚠️  System needs setup. Follow the Next Steps section above.")
    
    return checks

if __name__ == "__main__":
    print("🛡️  CREDIT CARD FRAUD DETECTION - MODEL STATUS")
    print("=" * 60)
    print(f"📅 Check Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Run all checks
    model_files = check_model_files()
    model_analysis = analyze_model_performance() 
    get_ml_algorithms_info()
    system_status = check_system_readiness()
    provide_next_steps()
    
    print("\n" + "=" * 60)
    print("✅ Model status check complete!")
    print("📚 For detailed documentation, see README.md")