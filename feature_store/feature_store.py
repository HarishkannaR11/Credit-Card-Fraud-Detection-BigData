"""
Feature Store for Credit Card Fraud Detection
Computes and caches rolling features for real-time inference
"""

import redis
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from prometheus_client import Counter, Histogram, Gauge, generate_latest
import threading
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureStore:
    def __init__(self, 
                 redis_host: str = "localhost",
                 redis_port: int = 6379,
                 redis_db: int = 0,
                 ttl_hours: int = 24):
        
        self.redis_client = redis.Redis(
            host=redis_host,
            port=redis_port, 
            db=redis_db,
            decode_responses=True
        )
        self.ttl_seconds = ttl_hours * 3600
        
        # Prometheus metrics
        self.feature_requests = Counter('feature_store_requests_total', 
                                      'Total feature requests', ['feature_type'])
        self.feature_computation_time = Histogram('feature_store_computation_seconds',
                                                'Feature computation time', ['feature_type'])
        self.cache_hits = Counter('feature_store_cache_hits_total', 'Cache hits')
        self.cache_misses = Counter('feature_store_cache_misses_total', 'Cache misses')
        
        logger.info("Feature Store initialized")
    
    def _get_cache_key(self, user_id: str, feature_name: str) -> str:
        """Generate cache key for feature"""
        return f"features:{user_id}:{feature_name}"
    
    def _get_transaction_key(self, user_id: str) -> str:
        """Generate key for user transactions"""
        return f"transactions:{user_id}"
    
    def store_transaction(self, transaction: Dict[str, Any]) -> bool:
        """Store transaction for feature computation"""
        try:
            user_id = transaction.get('user_id', 'unknown')
            transaction_data = {
                'timestamp': transaction.get('timestamp', datetime.now().isoformat()),
                'amount': float(transaction.get('amount', 0)),
                'merchant_category': transaction.get('merchant_category', ''),
                'transaction_type': transaction.get('transaction_type', ''),
                'location': transaction.get('location', {}),
                'prediction': transaction.get('prediction', 0),
                'fraud_probability': transaction.get('fraud_probability', 0.0)
            }
            
            # Store as list with timestamps
            key = self._get_transaction_key(user_id)
            self.redis_client.lpush(key, json.dumps(transaction_data))
            
            # Keep only last 1000 transactions per user
            self.redis_client.ltrim(key, 0, 999)
            
            # Set TTL
            self.redis_client.expire(key, self.ttl_seconds)
            
            # Trigger feature computation in background
            threading.Thread(
                target=self._compute_user_features_async,
                args=(user_id,),
                daemon=True
            ).start()
            
            return True
            
        except Exception as e:
            logger.error(f"Error storing transaction: {e}")
            return False
    
    def get_user_features(self, user_id: str, feature_names: List[str] = None) -> Dict[str, Any]:
        """Get computed features for a user"""
        if feature_names is None:
            feature_names = [
                'transaction_count_1h',
                'transaction_count_24h', 
                'avg_amount_1h',
                'avg_amount_24h',
                'max_amount_1h',
                'fraud_rate_24h',
                'velocity_score',
                'location_risk_score'
            ]
        
        features = {}
        
        for feature_name in feature_names:
            self.feature_requests.labels(feature_type=feature_name).inc()
            
            cache_key = self._get_cache_key(user_id, feature_name)
            cached_value = self.redis_client.get(cache_key)
            
            if cached_value:
                self.cache_hits.inc()
                features[feature_name] = json.loads(cached_value)
            else:
                self.cache_misses.inc()
                # Compute feature on-demand
                computed_value = self._compute_feature(user_id, feature_name)
                features[feature_name] = computed_value
                
                # Cache the result
                self.redis_client.setex(
                    cache_key, 
                    self.ttl_seconds, 
                    json.dumps(computed_value)
                )
        
        return features
    
    def _compute_user_features_async(self, user_id: str):
        """Compute all features for a user asynchronously"""
        try:
            feature_names = [
                'transaction_count_1h',
                'transaction_count_24h',
                'avg_amount_1h', 
                'avg_amount_24h',
                'max_amount_1h',
                'fraud_rate_24h',
                'velocity_score',
                'location_risk_score'
            ]
            
            for feature_name in feature_names:
                with self.feature_computation_time.labels(feature_type=feature_name).time():
                    computed_value = self._compute_feature(user_id, feature_name)
                    
                    cache_key = self._get_cache_key(user_id, feature_name)
                    self.redis_client.setex(
                        cache_key,
                        self.ttl_seconds,
                        json.dumps(computed_value)
                    )
                    
        except Exception as e:
            logger.error(f"Error computing features for user {user_id}: {e}")
    
    def _compute_feature(self, user_id: str, feature_name: str) -> Any:
        """Compute specific feature for user"""
        try:
            # Get user transactions
            transactions = self._get_user_transactions(user_id)
            
            if not transactions:
                return self._get_default_feature_value(feature_name)
            
            now = datetime.now()
            
            if feature_name == 'transaction_count_1h':
                return self._count_transactions_in_window(transactions, now, hours=1)
            
            elif feature_name == 'transaction_count_24h':
                return self._count_transactions_in_window(transactions, now, hours=24)
            
            elif feature_name == 'avg_amount_1h':
                return self._avg_amount_in_window(transactions, now, hours=1)
            
            elif feature_name == 'avg_amount_24h':
                return self._avg_amount_in_window(transactions, now, hours=24)
            
            elif feature_name == 'max_amount_1h':
                return self._max_amount_in_window(transactions, now, hours=1)
            
            elif feature_name == 'fraud_rate_24h':
                return self._fraud_rate_in_window(transactions, now, hours=24)
            
            elif feature_name == 'velocity_score':
                return self._compute_velocity_score(transactions, now)
            
            elif feature_name == 'location_risk_score':
                return self._compute_location_risk_score(transactions, now)
            
            else:
                return self._get_default_feature_value(feature_name)
                
        except Exception as e:
            logger.error(f"Error computing feature {feature_name}: {e}")
            return self._get_default_feature_value(feature_name)
    
    def _get_user_transactions(self, user_id: str) -> List[Dict[str, Any]]:
        """Get user transactions from Redis"""
        key = self._get_transaction_key(user_id)
        transaction_strings = self.redis_client.lrange(key, 0, -1)
        
        transactions = []
        for tx_str in transaction_strings:
            try:
                tx = json.loads(tx_str)
                tx['timestamp'] = datetime.fromisoformat(tx['timestamp'])
                transactions.append(tx)
            except Exception as e:
                logger.error(f"Error parsing transaction: {e}")
                continue
        
        return transactions
    
    def _count_transactions_in_window(self, transactions: List[Dict], now: datetime, hours: int) -> int:
        """Count transactions in time window"""
        cutoff = now - timedelta(hours=hours)
        return len([tx for tx in transactions if tx['timestamp'] >= cutoff])
    
    def _avg_amount_in_window(self, transactions: List[Dict], now: datetime, hours: int) -> float:
        """Average transaction amount in time window"""
        cutoff = now - timedelta(hours=hours)
        amounts = [tx['amount'] for tx in transactions if tx['timestamp'] >= cutoff]
        return np.mean(amounts) if amounts else 0.0
    
    def _max_amount_in_window(self, transactions: List[Dict], now: datetime, hours: int) -> float:
        """Maximum transaction amount in time window"""
        cutoff = now - timedelta(hours=hours)
        amounts = [tx['amount'] for tx in transactions if tx['timestamp'] >= cutoff]
        return max(amounts) if amounts else 0.0
    
    def _fraud_rate_in_window(self, transactions: List[Dict], now: datetime, hours: int) -> float:
        """Fraud rate in time window"""
        cutoff = now - timedelta(hours=hours)
        window_transactions = [tx for tx in transactions if tx['timestamp'] >= cutoff]
        
        if not window_transactions:
            return 0.0
        
        fraud_count = len([tx for tx in window_transactions if tx.get('prediction', 0) == 1])
        return fraud_count / len(window_transactions)
    
    def _compute_velocity_score(self, transactions: List[Dict], now: datetime) -> float:
        """Compute velocity score based on transaction frequency and amounts"""
        if len(transactions) < 2:
            return 0.0
        
        # Get transactions from last hour
        cutoff = now - timedelta(hours=1)
        recent_transactions = [tx for tx in transactions if tx['timestamp'] >= cutoff]
        
        if len(recent_transactions) < 2:
            return 0.0
        
        # Calculate velocity features
        count_score = min(len(recent_transactions) / 10.0, 1.0)  # Normalize to 10 transactions
        
        amounts = [tx['amount'] for tx in recent_transactions]
        amount_variance = np.var(amounts) if len(amounts) > 1 else 0.0
        amount_score = min(amount_variance / 1000.0, 1.0)  # Normalize variance
        
        # Time intervals between transactions
        timestamps = sorted([tx['timestamp'] for tx in recent_transactions])
        intervals = [(timestamps[i] - timestamps[i-1]).total_seconds() 
                    for i in range(1, len(timestamps))]
        
        if intervals:
            avg_interval = np.mean(intervals)
            interval_score = max(0, 1 - (avg_interval / 3600))  # Lower score for longer intervals
        else:
            interval_score = 0.0
        
        # Combine scores
        velocity_score = (count_score + amount_score + interval_score) / 3.0
        return min(velocity_score, 1.0)
    
    def _compute_location_risk_score(self, transactions: List[Dict], now: datetime) -> float:
        """Compute location-based risk score"""
        cutoff = now - timedelta(hours=24)
        recent_transactions = [tx for tx in transactions if tx['timestamp'] >= cutoff]
        
        if not recent_transactions:
            return 0.0
        
        # Extract locations
        locations = []
        for tx in recent_transactions:
            location = tx.get('location', {})
            if location:
                locations.append(location)
        
        if len(locations) < 2:
            return 0.0
        
        # Simple location risk: count unique locations in 24h
        unique_locations = len(set(
            f"{loc.get('country', 'unknown')}_{loc.get('city', 'unknown')}" 
            for loc in locations
        ))
        
        # Risk score based on location diversity
        risk_score = min(unique_locations / 5.0, 1.0)  # Normalize to 5 locations
        return risk_score
    
    def _get_default_feature_value(self, feature_name: str) -> Any:
        """Get default value for feature"""
        defaults = {
            'transaction_count_1h': 0,
            'transaction_count_24h': 0,
            'avg_amount_1h': 0.0,
            'avg_amount_24h': 0.0,
            'max_amount_1h': 0.0,
            'fraud_rate_24h': 0.0,
            'velocity_score': 0.0,
            'location_risk_score': 0.0
        }
        return defaults.get(feature_name, 0.0)

# Flask API for Feature Store
app = Flask(__name__)
feature_store = FeatureStore()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        feature_store.redis_client.ping()
        return jsonify({
            'status': 'healthy',
            'redis_connected': True,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'redis_connected': False,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/features/<user_id>', methods=['GET'])
def get_features(user_id: str):
    """Get features for a user"""
    feature_names = request.args.getlist('features')
    features = feature_store.get_user_features(user_id, feature_names if feature_names else None)
    
    return jsonify({
        'user_id': user_id,
        'features': features,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/transactions', methods=['POST'])
def store_transaction():
    """Store a transaction for feature computation"""
    try:
        transaction = request.json
        success = feature_store.store_transaction(transaction)
        
        if success:
            return jsonify({'message': 'Transaction stored successfully'}), 201
        else:
            return jsonify({'error': 'Failed to store transaction'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/features/<user_id>/compute', methods=['POST'])
def compute_features(user_id: str):
    """Trigger feature computation for a user"""
    try:
        threading.Thread(
            target=feature_store._compute_user_features_async,
            args=(user_id,),
            daemon=True
        ).start()
        
        return jsonify({'message': f'Feature computation triggered for user {user_id}'})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/metrics', methods=['GET'])
def prometheus_metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(), 200, {'Content-Type': 'text/plain; charset=utf-8'}

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8091, debug=False)