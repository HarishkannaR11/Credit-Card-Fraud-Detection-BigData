"""
Enhanced Flask API with validation, authentication, and monitoring
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sqlite3
import time
import os
from threading import Lock
import logging
from marshmallow import Schema, fields, ValidationError
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
import hashlib
import jwt
from functools import wraps

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all domains

# Configuration
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'your-secret-key-change-this')
MODEL_PATH = os.getenv('MODEL_PATH', 'rf_model.joblib')
DB_PATH = os.getenv('DB_PATH', 'model_metrics.db')
API_KEY = os.getenv('API_KEY', 'your-api-key')

# Prometheus metrics
prediction_counter = Counter('fraud_predictions_total', 'Total predictions made', ['prediction_type'])
prediction_histogram = Histogram('fraud_prediction_duration_seconds', 'Time spent on predictions')
fraud_rate_gauge = Gauge('fraud_detection_rate', 'Current fraud detection rate')
api_requests = Counter('api_requests_total', 'Total API requests', ['method', 'endpoint', 'status'])

# Load model
try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
    model_status = 'healthy'
except Exception as e:
    logger.error(f"Error loading model: {e}")
    model = None
    model_status = 'error'

# Thread-safe metrics storage
metrics_lock = Lock()
metrics = {
    'total_predictions': 0,
    'fraud_detected': 0,
    'legitimate_detected': 0,
    'fraud_rate': 0.0,
    'last_prediction_time': None,
    'average_confidence': 0.0,
    'predictions_per_hour': 0,
    'model_status': model_status,
    'uptime_start': datetime.now().isoformat()
}

# Validation schemas
class PredictionSchema(Schema):
    features = fields.List(fields.Float(), required=True, validate=lambda x: len(x) == 30)

class AuthSchema(Schema):
    username = fields.Str(required=True)
    password = fields.Str(required=True)

prediction_schema = PredictionSchema()
auth_schema = AuthSchema()

def init_database():
    """Initialize SQLite database for storing metrics"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            prediction INTEGER,
            fraud_probability REAL,
            legitimate_probability REAL,
            confidence REAL,
            processing_time_ms REAL,
            client_ip TEXT,
            user_agent TEXT
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS api_usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            endpoint TEXT,
            method TEXT,
            status_code INTEGER,
            response_time_ms REAL,
            client_ip TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def require_api_key(f):
    """Decorator for API key authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        if not api_key or api_key != API_KEY:
            api_requests.labels(method=request.method, endpoint=request.endpoint, status='401').inc()
            return jsonify({'error': 'Invalid or missing API key'}), 401
        return f(*args, **kwargs)
    return decorated_function

def log_api_usage(endpoint, method, status_code, response_time):
    """Log API usage to database"""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO api_usage 
            (endpoint, method, status_code, response_time_ms, client_ip)
            VALUES (?, ?, ?, ?, ?)
        ''', (endpoint, method, status_code, response_time, request.remote_addr))
        
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Error logging API usage: {e}")

@app.before_request
def before_request():
    """Log request start time"""
    request.start_time = time.time()

@app.after_request
def after_request(response):
    """Log API usage after request"""
    if hasattr(request, 'start_time'):
        response_time = (time.time() - request.start_time) * 1000
        log_api_usage(
            request.endpoint or 'unknown',
            request.method,
            response.status_code,
            response_time
        )
        
        # Update Prometheus metrics
        api_requests.labels(
            method=request.method,
            endpoint=request.endpoint or 'unknown',
            status=str(response.status_code)
        ).inc()
    
    return response

def log_prediction(prediction, probabilities, processing_time):
    """Log individual prediction to database"""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        fraud_prob = float(probabilities[1]) if len(probabilities) > 1 else 0.0
        legit_prob = float(probabilities[0]) if len(probabilities) > 0 else 0.0
        confidence = max(fraud_prob, legit_prob)
        
        cursor.execute('''
            INSERT INTO predictions 
            (prediction, fraud_probability, legitimate_probability, confidence, 
             processing_time_ms, client_ip, user_agent)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (int(prediction), fraud_prob, legit_prob, confidence, 
              processing_time * 1000, request.remote_addr, 
              request.headers.get('User-Agent', 'Unknown')))
        
        conn.commit()
        conn.close()
    except Exception as e:
        logger.error(f"Error logging prediction: {e}")

def update_metrics(prediction, probabilities):
    """Update in-memory metrics"""
    global metrics
    with metrics_lock:
        metrics['total_predictions'] += 1
        
        if prediction == 1:
            metrics['fraud_detected'] += 1
            prediction_counter.labels(prediction_type='fraud').inc()
        else:
            metrics['legitimate_detected'] += 1
            prediction_counter.labels(prediction_type='legitimate').inc()
        
        metrics['fraud_rate'] = metrics['fraud_detected'] / metrics['total_predictions']
        metrics['last_prediction_time'] = datetime.now().isoformat()
        
        # Update Prometheus gauge
        fraud_rate_gauge.set(metrics['fraud_rate'])
        
        # Update average confidence
        confidence = max(probabilities) if len(probabilities) > 0 else 0.0
        current_avg = metrics.get('average_confidence', 0.0)
        total = metrics['total_predictions']
        metrics['average_confidence'] = ((current_avg * (total - 1)) + confidence) / total

@app.route('/predict', methods=['POST'])
@require_api_key
@prediction_histogram.time()
def predict():
    """Main prediction endpoint with validation"""
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Validate input data
        try:
            data = prediction_schema.load(request.json)
        except ValidationError as err:
            return jsonify({'error': 'Validation error', 'details': err.messages}), 400
        
        start_time = time.time()
        
        features = np.array(data['features']).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        processing_time = time.time() - start_time
        
        # Update metrics and log
        update_metrics(prediction, probabilities)
        log_prediction(prediction, probabilities, processing_time)
        
        response = {
            'prediction': int(prediction),
            'prediction_label': 'fraud' if prediction == 1 else 'legitimate',
            'fraud_probability': float(probabilities[1]) if len(probabilities) > 1 else 0.0,
            'legitimate_probability': float(probabilities[0]) if len(probabilities) > 0 else 0.0,
            'confidence': float(max(probabilities)),
            'processing_time_ms': processing_time * 1000,
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0',
            'api_version': '2.0'
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/predict/batch', methods=['POST'])
@require_api_key
def predict_batch():
    """Batch prediction endpoint"""
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        if 'batch' not in data or not isinstance(data['batch'], list):
            return jsonify({'error': 'Missing or invalid batch data'}), 400
        
        results = []
        start_time = time.time()
        
        for i, transaction in enumerate(data['batch']):
            try:
                validated = prediction_schema.load({'features': transaction})
                features = np.array(validated['features']).reshape(1, -1)
                
                prediction = model.predict(features)[0]
                probabilities = model.predict_proba(features)[0]
                
                results.append({
                    'index': i,
                    'prediction': int(prediction),
                    'fraud_probability': float(probabilities[1]) if len(probabilities) > 1 else 0.0,
                    'confidence': float(max(probabilities))
                })
                
                # Update metrics for each prediction
                update_metrics(prediction, probabilities)
                
            except ValidationError:
                results.append({
                    'index': i,
                    'error': 'Invalid features'
                })
        
        processing_time = time.time() - start_time
        
        return jsonify({
            'results': results,
            'total_processed': len(data['batch']),
            'processing_time_ms': processing_time * 1000,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Metrics endpoint for monitoring"""
    with metrics_lock:
        current_metrics = metrics.copy()
    
    # Add uptime calculation
    uptime_start = datetime.fromisoformat(current_metrics['uptime_start'])
    uptime_seconds = (datetime.now() - uptime_start).total_seconds()
    current_metrics['uptime_seconds'] = uptime_seconds
    current_metrics['uptime_hours'] = uptime_seconds / 3600
    
    return jsonify(current_metrics)

@app.route('/metrics/prometheus', methods=['GET'])
def prometheus_metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

@app.route('/health', methods=['GET'])
def health_check():
    """Enhanced health check endpoint"""
    health_status = {
        'status': 'healthy' if model else 'unhealthy',
        'model_loaded': model is not None,
        'database_accessible': os.path.exists(DB_PATH),
        'timestamp': datetime.now().isoformat(),
        'version': '2.0',
        'uptime_seconds': (datetime.now() - datetime.fromisoformat(metrics['uptime_start'])).total_seconds()
    }
    
    # Check database connection
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute('SELECT 1')
        conn.close()
        health_status['database_status'] = 'healthy'
    except Exception as e:
        health_status['database_status'] = f'error: {str(e)}'
        health_status['status'] = 'unhealthy'
    
    status_code = 200 if health_status['status'] == 'healthy' else 503
    return jsonify(health_status), status_code

@app.route('/auth/token', methods=['POST'])
def get_token():
    """Generate JWT token for authentication"""
    try:
        data = auth_schema.load(request.json)
    except ValidationError as err:
        return jsonify({'error': 'Validation error', 'details': err.messages}), 400
    
    # Simple authentication (replace with proper user validation)
    if data['username'] == 'admin' and data['password'] == 'password':
        token = jwt.encode({
            'username': data['username'],
            'exp': datetime.utcnow() + timedelta(hours=24)
        }, app.config['SECRET_KEY'], algorithm='HS256')
        
        return jsonify({'token': token})
    else:
        return jsonify({'error': 'Invalid credentials'}), 401

@app.errorhandler(404)
def not_found(error):
    """Custom 404 handler"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Custom 500 handler"""
    logger.error(f"Internal server error: {error}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Initialize database
    init_database()
    logger.info("Enhanced API server starting...")
    logger.info(f"Model loaded: {model is not None}")
    logger.info(f"Database: {DB_PATH}")
    
    # Run the app
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_ENV') == 'development'
    
    app.run(host='0.0.0.0', port=port, debug=debug)