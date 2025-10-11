"""
Kafka Consumer for Real-time Credit Card Fraud Detection
Consumes transactions from Kafka, performs real-time predictions, and sends alerts
"""

import json
import time
import joblib
import numpy as np
from datetime import datetime
from kafka import KafkaConsumer, KafkaProducer
import logging
import threading
import sqlite3
from collections import defaultdict, deque
import requests

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FraudDetectionConsumer:
    def __init__(self, 
                 bootstrap_servers=['localhost:9092'],
                 input_topic='transactions',
                 alert_topic='fraud-alerts',
                 model_path='rf_model.joblib',
                 api_endpoint=None):
        """Initialize Kafka consumer for fraud detection"""
        
        self.input_topic = input_topic
        self.alert_topic = alert_topic
        self.api_endpoint = api_endpoint
        
        # Initialize Kafka consumer
        self.consumer = KafkaConsumer(
            input_topic,
            bootstrap_servers=bootstrap_servers,
            value_deserializer=lambda x: json.loads(x.decode('utf-8')),
            key_deserializer=lambda x: x.decode('utf-8') if x else None,
            auto_offset_reset='latest',  # Start from latest messages
            enable_auto_commit=True,
            group_id='fraud-detection-consumer'
        )
        
        # Initialize Kafka producer for alerts
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda x: json.dumps(x).encode('utf-8'),
            key_serializer=lambda x: x.encode('utf-8') if x else None
        )
        
        # Load ML model
        try:
            self.model = joblib.load(model_path)
            logger.info(f"Model loaded successfully from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.model = None
        
        # Statistics tracking
        self.stats = {
            'total_processed': 0,
            'fraud_detected': 0,
            'legitimate_detected': 0,
            'processing_times': deque(maxlen=1000),
            'start_time': time.time()
        }
        
        # Threading for periodic stats
        self.running = True
        self.stats_thread = threading.Thread(target=self._periodic_stats)
        self.stats_thread.daemon = True
        
        logger.info(f"Fraud Detection Consumer initialized")
        logger.info(f"Input topic: {input_topic}, Alert topic: {alert_topic}")
    
    def extract_features(self, transaction):
        """Extract features from transaction for ML prediction"""
        try:
            # Expected features based on the model (adjust as needed)
            feature_names = ['time', 'v1', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'v8', 'v9', 'v10',
                           'v11', 'v12', 'v13', 'v14', 'v15', 'v16', 'v17', 'v18', 'v19', 'v20',
                           'v21', 'v22', 'v23', 'v24', 'v25', 'v26', 'v27', 'v28', 'amount']
            
            features = []
            for feature in feature_names:
                value = transaction.get(feature, 0.0)
                features.append(float(value))
            
            return np.array(features).reshape(1, -1)
            
        except Exception as e:
            logger.error(f"Error extracting features: {e}")
            return None
    
    def predict_fraud(self, transaction):
        """Predict if transaction is fraudulent"""
        start_time = time.time()
        
        try:
            if self.model is None:
                return None, None, 0.0
            
            # Extract features
            features = self.extract_features(transaction)
            if features is None:
                return None, None, 0.0
            
            # Make prediction
            prediction = self.model.predict(features)[0]
            probabilities = self.model.predict_proba(features)[0]
            
            processing_time = time.time() - start_time
            
            return int(prediction), probabilities, processing_time
            
        except Exception as e:
            logger.error(f"Error in prediction: {e}")
            return None, None, 0.0
    
    def predict_via_api(self, transaction):
        """Alternative: Use API endpoint for prediction"""
        if not self.api_endpoint:
            return None, None, 0.0
        
        try:
            features = self.extract_features(transaction)
            if features is None:
                return None, None, 0.0
            
            payload = {'features': features.flatten().tolist()}
            response = requests.post(
                f"{self.api_endpoint}/predict",
                json=payload,
                timeout=5.0
            )
            
            if response.status_code == 200:
                result = response.json()
                return (result.get('prediction'), 
                       [result.get('legitimate_probability', 0.0), result.get('fraud_probability', 0.0)],
                       result.get('processing_time_ms', 0.0) / 1000.0)
            else:
                logger.error(f"API prediction failed: {response.status_code}")
                return None, None, 0.0
                
        except Exception as e:
            logger.error(f"Error in API prediction: {e}")
            return None, None, 0.0
    
    def send_fraud_alert(self, transaction, prediction, probabilities, processing_time):
        """Send fraud alert to Kafka topic"""
        try:
            alert = {
                'alert_id': f"alert_{int(time.time() * 1000)}",
                'transaction_id': transaction.get('transaction_id'),
                'timestamp': datetime.now().isoformat(),
                'fraud_probability': float(probabilities[1]) if len(probabilities) > 1 else 0.0,
                'confidence': float(max(probabilities)) if len(probabilities) > 0 else 0.0,
                'processing_time_ms': processing_time * 1000,
                'transaction_amount': transaction.get('amount', 0.0),
                'transaction_time': transaction.get('timestamp'),
                'severity': 'HIGH' if probabilities[1] > 0.9 else 'MEDIUM' if probabilities[1] > 0.7 else 'LOW'
            }
            
            # Send alert
            self.producer.send(
                self.alert_topic,
                key=alert['alert_id'],
                value=alert
            )
            
            logger.warning(f"🚨 FRAUD ALERT: {alert['alert_id']} - Probability: {alert['fraud_probability']:.3f}")
            
        except Exception as e:
            logger.error(f"Error sending fraud alert: {e}")
    
    def process_transaction(self, transaction):
        """Process a single transaction"""
        try:
            # Make prediction (use API if available, otherwise local model)
            if self.api_endpoint:
                prediction, probabilities, processing_time = self.predict_via_api(transaction)
            else:
                prediction, probabilities, processing_time = self.predict_fraud(transaction)
            
            if prediction is None:
                logger.error("Prediction failed")
                return
            
            # Update statistics
            self.stats['total_processed'] += 1
            self.stats['processing_times'].append(processing_time)
            
            if prediction == 1:  # Fraud detected
                self.stats['fraud_detected'] += 1
                self.send_fraud_alert(transaction, prediction, probabilities, processing_time)
            else:
                self.stats['legitimate_detected'] += 1
            
            # Log periodic updates
            if self.stats['total_processed'] % 100 == 0:
                fraud_rate = (self.stats['fraud_detected'] / self.stats['total_processed']) * 100
                avg_processing = np.mean(list(self.stats['processing_times'])) * 1000
                logger.info(f"Processed {self.stats['total_processed']} transactions, "
                          f"Fraud rate: {fraud_rate:.2f}%, "
                          f"Avg processing: {avg_processing:.2f}ms")
            
        except Exception as e:
            logger.error(f"Error processing transaction: {e}")
    
    def _periodic_stats(self):
        """Print periodic statistics"""
        while self.running:
            time.sleep(30)  # Print stats every 30 seconds
            if self.stats['total_processed'] > 0:
                elapsed = time.time() - self.stats['start_time']
                tps = self.stats['total_processed'] / elapsed
                fraud_rate = (self.stats['fraud_detected'] / self.stats['total_processed']) * 100
                avg_processing = np.mean(list(self.stats['processing_times'])) * 1000 if self.stats['processing_times'] else 0
                
                logger.info("="*60)
                logger.info(f"📊 FRAUD DETECTION STATS (Last {elapsed:.0f}s)")
                logger.info(f"   Total Transactions: {self.stats['total_processed']}")
                logger.info(f"   Fraud Detected: {self.stats['fraud_detected']}")
                logger.info(f"   Legitimate: {self.stats['legitimate_detected']}")
                logger.info(f"   Fraud Rate: {fraud_rate:.2f}%")
                logger.info(f"   Processing Rate: {tps:.1f} TPS")
                logger.info(f"   Avg Processing Time: {avg_processing:.2f}ms")
                logger.info("="*60)
    
    def start_consuming(self):
        """Start consuming transactions from Kafka"""
        logger.info("Starting fraud detection consumer...")
        self.stats_thread.start()
        
        try:
            for message in self.consumer:
                if not self.running:
                    break
                
                transaction = message.value
                self.process_transaction(transaction)
                
        except KeyboardInterrupt:
            logger.info("Stopping consumer...")
        finally:
            self.running = False
            self.consumer.close()
            self.producer.close()
            logger.info("Consumer stopped")

class AlertMonitor:
    """Separate class to monitor fraud alerts"""
    
    def __init__(self, bootstrap_servers=['localhost:9092'], alert_topic='fraud-alerts'):
        self.consumer = KafkaConsumer(
            alert_topic,
            bootstrap_servers=bootstrap_servers,
            value_deserializer=lambda x: json.loads(x.decode('utf-8')),
            key_deserializer=lambda x: x.decode('utf-8') if x else None,
            auto_offset_reset='latest',
            group_id='alert-monitor'
        )
        logger.info(f"Alert Monitor initialized for topic: {alert_topic}")
    
    def start_monitoring(self):
        """Start monitoring fraud alerts"""
        logger.info("🔍 Starting fraud alert monitoring...")
        
        try:
            for message in self.consumer:
                alert = message.value
                logger.warning(f"🚨 FRAUD ALERT RECEIVED:")
                logger.warning(f"   Alert ID: {alert.get('alert_id')}")
                logger.warning(f"   Transaction ID: {alert.get('transaction_id')}")
                logger.warning(f"   Fraud Probability: {alert.get('fraud_probability', 0):.3f}")
                logger.warning(f"   Severity: {alert.get('severity', 'UNKNOWN')}")
                logger.warning(f"   Amount: ${alert.get('transaction_amount', 0):.2f}")
                
        except KeyboardInterrupt:
            logger.info("Stopping alert monitor...")
        finally:
            self.consumer.close()

def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Credit Card Fraud Detection Consumer')
    parser.add_argument('--mode', choices=['detect', 'monitor'], default='detect',
                       help='Mode: detect fraud or monitor alerts')
    parser.add_argument('--input-topic', type=str, default='transactions',
                       help='Input topic for transactions')
    parser.add_argument('--alert-topic', type=str, default='fraud-alerts',
                       help='Output topic for fraud alerts')
    parser.add_argument('--model-path', type=str, default='rf_model.joblib',
                       help='Path to trained ML model')
    parser.add_argument('--api-endpoint', type=str,
                       help='API endpoint for predictions (alternative to local model)')
    parser.add_argument('--bootstrap-servers', type=str, default='localhost:9092',
                       help='Kafka bootstrap servers')
    
    args = parser.parse_args()
    
    if args.mode == 'detect':
        consumer = FraudDetectionConsumer(
            bootstrap_servers=args.bootstrap_servers.split(','),
            input_topic=args.input_topic,
            alert_topic=args.alert_topic,
            model_path=args.model_path,
            api_endpoint=args.api_endpoint
        )
        consumer.start_consuming()
        
    elif args.mode == 'monitor':
        monitor = AlertMonitor(
            bootstrap_servers=args.bootstrap_servers.split(','),
            alert_topic=args.alert_topic
        )
        monitor.start_monitoring()

if __name__ == '__main__':
    main()