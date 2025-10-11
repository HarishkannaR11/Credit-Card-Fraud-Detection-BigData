"""
Kafka Producer for Credit Card Transaction Streaming
Simulates real-time credit card transactions and sends them to Kafka
"""

import json
import time
import random
import numpy as np
from datetime import datetime, timedelta
from kafka import KafkaProducer
import pandas as pd
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TransactionProducer:
    def __init__(self, bootstrap_servers=['localhost:9092'], topic='transactions'):
        """Initialize Kafka producer"""
        self.topic = topic
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda x: json.dumps(x).encode('utf-8'),
            key_serializer=lambda x: x.encode('utf-8') if x else None
        )
        logger.info(f"Kafka producer initialized for topic: {topic}")
    
    def generate_transaction(self, is_fraud=False):
        """Generate a synthetic credit card transaction"""
        
        # Base transaction features (similar to creditcard.csv structure)
        transaction = {
            'transaction_id': f"txn_{int(time.time() * 1000)}_{random.randint(1000, 9999)}",
            'timestamp': datetime.now().isoformat(),
            'time': time.time() % 86400,  # Time in seconds from start of day
        }
        
        if is_fraud:
            # Fraudulent transaction patterns
            transaction.update({
                'amount': random.uniform(1000, 10000),  # Higher amounts
                'v1': random.normalvariate(-2, 1),      # Anomalous PCA features
                'v2': random.normalvariate(3, 1.5),
                'v3': random.normalvariate(-1.5, 1),
                'v4': random.normalvariate(2, 1),
                'v5': random.normalvariate(-1, 1),
                'v6': random.normalvariate(1.5, 1),
                'v7': random.normalvariate(-2, 1),
                'v8': random.normalvariate(0.5, 1),
                'v9': random.normalvariate(-1.5, 1),
                'v10': random.normalvariate(-2.5, 1),
                'class': 1  # Fraud label
            })
            # Add remaining V features (V11-V28)
            for i in range(11, 29):
                transaction[f'v{i}'] = random.normalvariate(-1 if i % 2 else 1, 1.2)
        else:
            # Normal transaction patterns
            transaction.update({
                'amount': random.uniform(1, 500),       # Normal amounts
                'v1': random.normalvariate(0, 1),       # Normal PCA features
                'v2': random.normalvariate(0, 1),
                'v3': random.normalvariate(0, 1),
                'v4': random.normalvariate(0, 1),
                'v5': random.normalvariate(0, 1),
                'v6': random.normalvariate(0, 1),
                'v7': random.normalvariate(0, 1),
                'v8': random.normalvariate(0, 1),
                'v9': random.normalvariate(0, 1),
                'v10': random.normalvariate(0, 1),
                'class': 0  # Normal label
            })
            # Add remaining V features (V11-V28)
            for i in range(11, 29):
                transaction[f'v{i}'] = random.normalvariate(0, 1)
        
        # Normalize amount (as done in preprocessing)
        transaction['amount'] = (transaction['amount'] - 88.35) / 250.12
        
        return transaction
    
    def simulate_transaction_stream(self, transactions_per_second=10, fraud_rate=0.02, duration_seconds=None):
        """
        Simulate continuous stream of transactions
        
        Args:
            transactions_per_second: Number of transactions to generate per second
            fraud_rate: Probability of generating fraudulent transaction (0.02 = 2%)
            duration_seconds: How long to run (None = infinite)
        """
        
        logger.info(f"Starting transaction simulation...")
        logger.info(f"Rate: {transactions_per_second} TPS, Fraud Rate: {fraud_rate*100}%")
        
        start_time = time.time()
        transaction_count = 0
        fraud_count = 0
        
        try:
            while True:
                if duration_seconds and (time.time() - start_time) > duration_seconds:
                    break
                
                # Generate batch of transactions
                for _ in range(transactions_per_second):
                    is_fraud = random.random() < fraud_rate
                    transaction = self.generate_transaction(is_fraud=is_fraud)
                    
                    # Send to Kafka
                    self.producer.send(
                        self.topic,
                        key=transaction['transaction_id'],
                        value=transaction
                    )
                    
                    transaction_count += 1
                    if is_fraud:
                        fraud_count += 1
                    
                    if transaction_count % 100 == 0:
                        logger.info(f"Sent {transaction_count} transactions ({fraud_count} fraudulent)")
                
                # Wait for next second
                time.sleep(1.0)
                
        except KeyboardInterrupt:
            logger.info("Stopping transaction simulation...")
        finally:
            self.producer.flush()
            self.producer.close()
            
            elapsed = time.time() - start_time
            logger.info(f"Simulation completed:")
            logger.info(f"  Total transactions: {transaction_count}")
            logger.info(f"  Fraudulent transactions: {fraud_count}")
            logger.info(f"  Duration: {elapsed:.1f} seconds")
            logger.info(f"  Average TPS: {transaction_count/elapsed:.1f}")

    def send_batch_from_file(self, file_path, batch_size=100, delay_seconds=1):
        """Send transactions from existing CSV file in batches"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Loading {len(df)} transactions from {file_path}")
            
            for i in range(0, len(df), batch_size):
                batch = df.iloc[i:i+batch_size]
                
                for _, row in batch.iterrows():
                    transaction = {
                        'transaction_id': f"file_txn_{i}_{random.randint(1000, 9999)}",
                        'timestamp': datetime.now().isoformat(),
                    }
                    
                    # Add all columns from the CSV
                    for col in df.columns:
                        transaction[col.lower()] = float(row[col]) if pd.notnull(row[col]) else 0.0
                    
                    self.producer.send(
                        self.topic,
                        key=transaction['transaction_id'],
                        value=transaction
                    )
                
                logger.info(f"Sent batch {i//batch_size + 1}, transactions: {i+1}-{min(i+batch_size, len(df))}")
                time.sleep(delay_seconds)
                
            self.producer.flush()
            logger.info("Completed sending file-based transactions")
            
        except Exception as e:
            logger.error(f"Error sending batch from file: {e}")
        finally:
            self.producer.close()

def main():
    """Main execution function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Credit Card Transaction Kafka Producer')
    parser.add_argument('--mode', choices=['simulate', 'file'], default='simulate',
                       help='Mode: simulate real-time or send from file')
    parser.add_argument('--file', type=str, help='CSV file path for file mode')
    parser.add_argument('--tps', type=int, default=10, help='Transactions per second')
    parser.add_argument('--fraud-rate', type=float, default=0.02, help='Fraud rate (0.02 = 2%)')
    parser.add_argument('--duration', type=int, help='Duration in seconds (default: infinite)')
    parser.add_argument('--topic', type=str, default='transactions', help='Kafka topic')
    parser.add_argument('--bootstrap-servers', type=str, default='localhost:9092',
                       help='Kafka bootstrap servers')
    
    args = parser.parse_args()
    
    # Initialize producer
    producer = TransactionProducer(
        bootstrap_servers=args.bootstrap_servers.split(','),
        topic=args.topic
    )
    
    if args.mode == 'simulate':
        producer.simulate_transaction_stream(
            transactions_per_second=args.tps,
            fraud_rate=args.fraud_rate,
            duration_seconds=args.duration
        )
    elif args.mode == 'file':
        if not args.file:
            logger.error("File path required for file mode")
            return
        producer.send_batch_from_file(args.file)

if __name__ == '__main__':
    main()