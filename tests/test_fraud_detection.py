"""
Unit tests for the fraud detection system
"""

import pytest
import numpy as np
import pandas as pd
import json
import tempfile
import os
from unittest.mock import Mock, patch
import sys

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestDataProcessing:
    """Test data preprocessing functions"""
    
    def test_load_data(self):
        """Test data loading functionality"""
        # Create sample CSV data
        sample_data = {
            'Time': [1, 2, 3, 4, 5],
            'V1': [0.1, 0.2, 0.3, 0.4, 0.5],
            'V2': [-0.1, -0.2, -0.3, -0.4, -0.5],
            'Amount': [10.0, 20.0, 30.0, 40.0, 50.0],
            'Class': [0, 0, 1, 0, 1]
        }
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            df = pd.DataFrame(sample_data)
            df.to_csv(f.name, index=False)
            temp_file = f.name
        
        try:
            # Test loading
            from preprocess.data_preprocessing import load_data
            loaded_df = load_data(temp_file)
            
            assert len(loaded_df) == 5
            assert 'Class' in loaded_df.columns
            assert loaded_df['Class'].sum() == 2  # Two fraud cases
        finally:
            os.unlink(temp_file)
    
    def test_feature_scaling(self):
        """Test feature scaling"""
        from preprocess.feature_engineering import scale_features
        
        # Create sample data
        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        scaled_X = scale_features(X)
        
        # Check if scaling worked (mean should be close to 0, std close to 1)
        assert abs(scaled_X.mean()) < 0.1
        assert abs(scaled_X.std() - 1.0) < 0.1

class TestMLModels:
    """Test machine learning models"""
    
    def test_model_training(self):
        """Test model training functions"""
        from preprocess.models import train_random_forest
        
        # Create sample training data
        X_train = np.random.randn(100, 10)
        y_train = np.random.randint(0, 2, 100)
        
        # Train model
        model = train_random_forest(X_train, y_train)
        
        # Test prediction
        X_test = np.random.randn(10, 10)
        predictions = model.predict(X_test)
        
        assert len(predictions) == 10
        assert all(p in [0, 1] for p in predictions)
    
    def test_model_evaluation(self):
        """Test model evaluation"""
        from preprocess.evaluation import evaluate_model
        from sklearn.ensemble import RandomForestClassifier
        
        # Create sample data
        X_train = np.random.randn(100, 10)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.randn(50, 10)
        y_test = np.random.randint(0, 2, 50)
        
        # Train simple model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate
        metrics = evaluate_model(model, X_test, y_test)
        
        # Check if all metrics are present
        required_metrics = ['precision', 'recall', 'f1', 'roc_auc']
        for metric in required_metrics:
            assert metric in metrics
            assert 0 <= metrics[metric] <= 1

class TestKafkaStreaming:
    """Test Kafka streaming components"""
    
    def test_transaction_generation(self):
        """Test transaction data generation"""
        sys.path.append('streaming')
        from streaming.kafka_producer import TransactionProducer
        
        # Mock Kafka producer
        with patch('streaming.kafka_producer.KafkaProducer'):
            producer = TransactionProducer()
            
            # Test normal transaction
            normal_txn = producer.generate_transaction(is_fraud=False)
            assert normal_txn['class'] == 0
            assert 'transaction_id' in normal_txn
            assert 'timestamp' in normal_txn
            
            # Test fraud transaction  
            fraud_txn = producer.generate_transaction(is_fraud=True)
            assert fraud_txn['class'] == 1
    
    def test_feature_extraction(self):
        """Test feature extraction from transactions"""
        sys.path.append('streaming')
        from streaming.kafka_consumer import FraudDetectionConsumer
        
        # Mock consumer initialization
        with patch('streaming.kafka_consumer.KafkaConsumer'), \
             patch('streaming.kafka_consumer.KafkaProducer'), \
             patch('streaming.kafka_consumer.joblib.load'):
            
            consumer = FraudDetectionConsumer()
            
            # Create sample transaction
            transaction = {
                'time': 12345,
                'amount': 100.0,
                'v1': 0.1, 'v2': 0.2, 'v3': 0.3,
                'class': 0
            }
            
            # Add remaining V features
            for i in range(4, 29):
                transaction[f'v{i}'] = 0.1 * i
            
            features = consumer.extract_features(transaction)
            
            assert features is not None
            assert features.shape[1] == 30  # Expected number of features

class TestAPI:
    """Test Flask API endpoints"""
    
    @pytest.fixture
    def app(self):
        """Create test Flask app"""
        sys.path.append('what i have')
        
        # Mock model loading
        with patch('api.joblib.load') as mock_load:
            mock_model = Mock()
            mock_model.predict.return_value = [0]
            mock_model.predict_proba.return_value = [[0.8, 0.2]]
            mock_load.return_value = mock_model
            
            import api
            api.app.config['TESTING'] = True
            return api.app.test_client()
    
    def test_health_endpoint(self, app):
        """Test health check endpoint"""
        response = app.get('/health')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'status' in data
        assert 'model_loaded' in data
    
    def test_prediction_endpoint(self, app):
        """Test prediction endpoint"""
        # Create sample prediction request
        features = [0.1] * 30  # 30 features
        payload = {'features': features}
        
        response = app.post('/predict', 
                          json=payload,
                          content_type='application/json')
        
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'prediction' in data
        assert 'fraud_probability' in data
        assert 'confidence' in data
    
    def test_metrics_endpoint(self, app):
        """Test metrics endpoint"""
        response = app.get('/metrics')
        assert response.status_code == 200
        
        data = json.loads(response.data)
        assert 'total_predictions' in data
        assert 'fraud_detected' in data

class TestIntegration:
    """Integration tests"""
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline from data to prediction"""
        # This would test the entire pipeline:
        # Data loading -> Preprocessing -> Model training -> Prediction
        
        # Create sample dataset
        sample_data = pd.DataFrame({
            'Time': range(100),
            'Amount': np.random.uniform(1, 1000, 100),
            'Class': np.random.randint(0, 2, 100)
        })
        
        # Add V1-V28 features
        for i in range(1, 29):
            sample_data[f'V{i}'] = np.random.randn(100)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv') as f:
            sample_data.to_csv(f.name, index=False)
            temp_file = f.name
        
        try:
            # Test pipeline components
            from preprocess.data_preprocessing import load_data, split_data
            from preprocess.feature_engineering import scale_features
            from preprocess.models import train_random_forest
            from preprocess.evaluation import evaluate_model
            
            # Load and split data
            df = load_data(temp_file)
            X = df.drop('Class', axis=1)
            y = df['Class']
            
            # Scale features
            X_scaled = scale_features(X)
            
            # Split data
            X_train, X_test, y_train, y_test = split_data(X_scaled, y)
            
            # Train model
            model = train_random_forest(X_train, y_train)
            
            # Evaluate
            metrics = evaluate_model(model, X_test, y_test)
            
            # Basic assertions
            assert metrics['precision'] >= 0
            assert metrics['recall'] >= 0
            assert metrics['f1'] >= 0
            
        finally:
            os.unlink(temp_file)

if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v'])