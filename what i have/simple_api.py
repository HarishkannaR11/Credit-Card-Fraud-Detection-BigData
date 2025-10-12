#!/usr/bin/env python3
"""
Simple and Robust Fraud Detection API
Compatible with the newly trained Random Forest model
"""

from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import sqlite3
import time
import os
from threading import Lock

app = Flask(__name__)

# Global variables
model_package = None
model = None
scaler = None
feature_names = None

def load_model():
    """Load the trained model package"""
    global model_package, model, scaler, feature_names
    
    MODEL_PATH = 'rf_model.joblib'
    
    try:
        print(f"Loading model from {MODEL_PATH}...")
        model_package = joblib.load(MODEL_PATH)
        
        # Handle both old and new model formats
        if isinstance(model_package, dict):
            # New format with scaler and metadata
            model = model_package['model']
            scaler = model_package.get('scaler')
            feature_names = model_package.get('feature_names', 
                                            ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'])
            print(f"✅ New model format loaded (version: {model_package.get('version', 'unknown')})")
        else:
            # Old format - just the model
            model = model_package
            scaler = None
            feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            print("✅ Legacy model format loaded")
        
        print(f"Model type: {type(model).__name__}")
        print(f"Expected features: {len(feature_names)}")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

# Load model on startup
model_loaded = load_model()

# Simple metrics
metrics = {
    'total_predictions': 0,
    'fraud_detected': 0,
    'legitimate_detected': 0,
    'start_time': datetime.now()
}

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    uptime = datetime.now() - metrics['start_time']
    
    return jsonify({
        'status': 'healthy' if model_loaded and model else 'error',
        'model_loaded': model_loaded and model is not None,
        'uptime': str(uptime).split('.')[0],  # Remove microseconds
        'total_predictions': metrics['total_predictions'],
        'fraud_rate': metrics['fraud_detected'] / max(metrics['total_predictions'], 1),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_fraud():
    """Main prediction endpoint"""
    try:
        if not model_loaded or not model:
            return jsonify({
                'error': 'Model not loaded',
                'status': 'error'
            }), 500
        
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'No JSON data provided',
                'status': 'error'
            }), 400
        
        # Create feature vector
        features = []
        for feature_name in feature_names:
            if feature_name in data:
                features.append(float(data[feature_name]))
            else:
                # Use default values for missing features
                if feature_name == 'Time':
                    features.append(0.0)
                elif feature_name == 'Amount':
                    features.append(100.0)  # Default amount
                else:
                    features.append(0.0)  # Default for V1-V28
        
        # Convert to numpy array and reshape
        X = np.array(features).reshape(1, -1)
        
        # Apply scaling if available
        if scaler is not None:
            X = scaler.transform(X)
        
        # Make prediction
        start_time = time.time()
        prediction = model.predict(X)[0]
        prediction_proba = model.predict_proba(X)[0]
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Update metrics
        metrics['total_predictions'] += 1
        if prediction == 1:
            metrics['fraud_detected'] += 1
            risk_level = "HIGH"
        else:
            metrics['legitimate_detected'] += 1
            risk_level = "LOW"
        
        # Determine fraud probability
        fraud_prob = prediction_proba[1] if len(prediction_proba) > 1 else 0.0
        
        # Prepare response
        response = {
            'is_fraud': bool(prediction == 1),
            'fraud_probability': round(float(fraud_prob), 4),
            'legitimate_probability': round(float(prediction_proba[0]), 4),
            'risk_score': risk_level,
            'processing_time_ms': round(processing_time, 2),
            'prediction_id': metrics['total_predictions'],
            'timestamp': datetime.now().isoformat(),
            'model_version': model_package.get('version', '1.0.0') if isinstance(model_package, dict) else '1.0.0'
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({
            'error': f'Prediction failed: {str(e)}',
            'status': 'error'
        }), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get prediction statistics"""
    uptime = datetime.now() - metrics['start_time']
    
    return jsonify({
        'uptime_seconds': int(uptime.total_seconds()),
        'total_predictions': metrics['total_predictions'],
        'fraud_detected': metrics['fraud_detected'],
        'legitimate_detected': metrics['legitimate_detected'],
        'fraud_rate': round(metrics['fraud_detected'] / max(metrics['total_predictions'], 1), 4),
        'predictions_per_minute': round(metrics['total_predictions'] / max(uptime.total_seconds() / 60, 1), 2),
        'model_status': 'healthy' if model_loaded and model else 'error',
        'features_expected': len(feature_names) if feature_names else 0
    })

@app.route('/test', methods=['GET'])
def test_prediction():
    """Test endpoint with sample data"""
    # Sample legitimate transaction
    sample_data = {
        'Time': 100,
        'V1': -1.36,
        'V2': -0.07,
        'V3': 2.54,
        'V4': 1.38,
        'V5': -0.34,
        'V6': 0.46,
        'V7': 0.24,
        'V8': 0.10,
        'V9': 0.36,
        'V10': 0.09,
        'V11': -0.55,
        'V12': -0.62,
        'V13': -0.99,
        'V14': -0.31,
        'V15': 1.47,
        'V16': -0.47,
        'V17': 0.21,
        'V18': 0.03,
        'V19': 0.40,
        'V20': 0.25,
        'V21': -0.02,
        'V22': 0.28,
        'V23': -0.11,
        'V24': 0.07,
        'V25': 0.07,
        'V26': -0.19,
        'V27': 0.03,
        'V28': 0.01,
        'Amount': 149.62
    }
    
    # Create a fake request object
    class FakeRequest:
        def get_json(self):
            return sample_data
    
    # Temporarily replace request object
    original_request = request
    try:
        app.test_request_context().push()
        with app.test_client():
            result = predict_fraud()
            return result
    finally:
        pass

@app.route('/', methods=['GET'])
def home():
    """Home endpoint with API information"""
    return jsonify({
        'name': 'Credit Card Fraud Detection API',
        'version': '1.0.0',
        'status': 'running',
        'model_loaded': model_loaded and model is not None,
        'endpoints': {
            '/health': 'GET - Health check',
            '/predict': 'POST - Fraud prediction (requires JSON with transaction data)',
            '/stats': 'GET - Prediction statistics',
            '/test': 'GET - Test prediction with sample data'
        },
        'sample_request': {
            'url': '/predict',
            'method': 'POST',
            'body': {
                'Time': 100,
                'V1': -1.36,
                'V2': -0.07,
                'Amount': 149.62
            }
        }
    })

if __name__ == '__main__':
    print("=" * 60)
    print("   CREDIT CARD FRAUD DETECTION API")
    print("=" * 60)
    print(f"Model loaded: {model_loaded}")
    if model_loaded:
        print(f"Model type: {type(model).__name__}")
        print(f"Scaler available: {scaler is not None}")
        print(f"Features expected: {len(feature_names) if feature_names else 0}")
    print()
    print("API Endpoints:")
    print("  🏠 Home:         http://localhost:5000/")
    print("  ❤️  Health:      http://localhost:5000/health")  
    print("  🔮 Predict:     http://localhost:5000/predict (POST)")
    print("  📊 Stats:       http://localhost:5000/stats")
    print("  🧪 Test:        http://localhost:5000/test")
    print()
    print("Starting server...")
    
    app.run(host='0.0.0.0', port=5000, debug=True)