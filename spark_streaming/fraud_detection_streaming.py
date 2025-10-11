"""
Spark Structured Streaming Job for Real-time Fraud Detection
Consumes from Kafka, applies ML model, and produces predictions to output topic
"""

import json
import logging
from typing import Dict, Any
import pickle
import os
from datetime import datetime

try:
    from pyspark.sql import SparkSession, DataFrame
    from pyspark.sql.functions import col, lit, current_timestamp, from_json, when, udf, unix_timestamp, to_json, struct
    from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, TimestampType, LongType, ArrayType
    from pyspark.ml.feature import VectorAssembler
    import pyspark.sql.functions as F
    from pyspark.sql.streaming import StreamingQuery
    PYSPARK_AVAILABLE = True
except ImportError:
    print("PySpark not available. Install with: pip install pyspark")
    # Define dummy classes/functions for when PySpark isn't available
    class DummyType:
        def __init__(self, *args, **kwargs): pass
        def __call__(self, *args, **kwargs): return self
        def __getattr__(self, name): return self
    
    SparkSession = DummyType()
    DataFrame = DummyType()
    VectorAssembler = DummyType()
    StreamingQuery = DummyType()
    StructType = DummyType()
    StructField = DummyType()
    StringType = DummyType()
    DoubleType = DummyType()
    IntegerType = DummyType()
    TimestampType = DummyType()
    LongType = DummyType()
    ArrayType = DummyType()
    F = DummyType()
    col = DummyType()
    lit = DummyType()
    current_timestamp = DummyType()
    from_json = DummyType()
    when = DummyType()
    udf = DummyType()
    unix_timestamp = DummyType()
    to_json = DummyType()
    struct = DummyType()
    PYSPARK_AVAILABLE = False

# Prometheus metrics (using py4j to expose to JVM)
try:
    from prometheus_client import Counter, Histogram, Gauge, start_http_server
    PROMETHEUS_AVAILABLE = True
except ImportError:
    print("Prometheus client not available. Install with: pip install prometheus_client")
    PROMETHEUS_AVAILABLE = False
    Counter = None
    Histogram = None 
    Gauge = None
    start_http_server = None

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FraudDetectionStreaming:
    def __init__(self, 
                 kafka_bootstrap_servers: str = "localhost:9092",
                 input_topic: str = "transactions.raw",
                 output_topic: str = "transactions.scored",
                 model_path: str = "./models/latest/rf_model.pkl",
                 checkpoint_location: str = "./checkpoint",
                 metrics_port: int = 8090):
        
        self.kafka_servers = kafka_bootstrap_servers
        self.input_topic = input_topic
        self.output_topic = output_topic
        self.model_path = model_path
        self.checkpoint_location = checkpoint_location
        self.metrics_port = metrics_port
        
        # Prometheus metrics
        self.processed_counter = Counter('fraud_streaming_processed_total', 
                                       'Total transactions processed')
        self.fraud_counter = Counter('fraud_streaming_fraud_detected_total', 
                                   'Total fraud cases detected')
        self.processing_histogram = Histogram('fraud_streaming_processing_seconds', 
                                            'Processing time per batch')
        self.model_accuracy_gauge = Gauge('fraud_streaming_model_accuracy', 
                                        'Current model accuracy')
        self.kafka_lag_gauge = Gauge('fraud_streaming_kafka_lag_seconds', 
                                   'Kafka consumer lag')
        
        # Initialize Spark Session
        self.spark = SparkSession.builder \
            .appName("FraudDetectionStreaming") \
            .config("spark.sql.streaming.checkpointLocation", checkpoint_location) \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
            .config("spark.sql.streaming.statefulOperator.checkCorrectness.enabled", "false") \
            .getOrCreate()
        
        # Set log level
        self.spark.sparkContext.setLogLevel("WARN")
        
        # Load ML model
        self.load_model()
        
        # Start Prometheus metrics server
        start_http_server(self.metrics_port)
        logger.info(f"Prometheus metrics server started on port {self.metrics_port}")
    
    def load_model(self):
        """Load the ML model with versioning support"""
        try:
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                logger.info(f"Model loaded from {self.model_path}")
            else:
                # Fallback to default model location
                fallback_path = "what i have/rf_model.joblib"
                if os.path.exists(fallback_path):
                    import joblib
                    self.model = joblib.load(fallback_path)
                    logger.info(f"Model loaded from fallback: {fallback_path}")
                else:
                    raise FileNotFoundError(f"Model not found at {self.model_path} or {fallback_path}")
            
            # Get model metadata
            self.feature_names = getattr(self.model, 'feature_names_in_', None)
            if self.feature_names is None:
                # Default feature names for credit card dataset
                self.feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise e
    
    def create_input_schema(self):
        """Define schema for incoming Kafka messages"""
        return StructType([
            StructField("transaction_id", StringType(), True),
            StructField("timestamp", StringType(), True),
            StructField("time", DoubleType(), True),
            StructField("amount", DoubleType(), True),
        ] + [StructField(f"v{i}", DoubleType(), True) for i in range(1, 29)] + [
            StructField("class", IntegerType(), True)  # For validation if available
        ])
    
    def create_output_schema(self):
        """Define schema for output predictions"""
        return StructType([
            StructField("transaction_id", StringType(), False),
            StructField("timestamp", StringType(), False),
            StructField("prediction", IntegerType(), False),
            StructField("fraud_probability", DoubleType(), False),
            StructField("confidence", DoubleType(), False),
            StructField("model_version", StringType(), False),
            StructField("processing_time", LongType(), False)
        ])
    
    def parse_kafka_message(self, df, df_type=None):
        """Parse Kafka message from JSON"""
        # Parse JSON message
        parsed_df = df.select(
            from_json(col("value").cast("string"), self.create_input_schema()).alias("data"),
            col("timestamp").alias("kafka_timestamp"),
            col("partition"),
            col("offset")
        ).select("data.*", "kafka_timestamp", "partition", "offset")
        
        return parsed_df
    
    def create_features_vector(self, df):
        """Create feature vector for ML prediction"""
        # Ensure we have all required features
        feature_cols = []
        for feature in self.feature_names:
            if feature.lower() == 'time':
                feature_cols.append('time')
            elif feature.lower() == 'amount':
                feature_cols.append('amount')
            elif feature.lower().startswith('v'):
                feature_cols.append(feature.lower())
        
        # Create feature vector
        assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
        return assembler.transform(df)
    
    @F.udf(returnType=ArrayType(DoubleType()))
    def predict_udf(self, features_vector):
        """UDF for making predictions"""
        try:
            import numpy as np
            
            # Convert Spark vector to numpy array
            features_array = np.array(features_vector.toArray())
            features_reshaped = features_array.reshape(1, -1)
            
            # Make prediction
            prediction = self.model.predict(features_reshaped)[0]
            probabilities = self.model.predict_proba(features_reshaped)[0]
            
            return [float(prediction), float(probabilities[1]), float(max(probabilities))]
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return [0.0, 0.0, 0.5]  # Default values
    
    def make_predictions(self, df):
        """Apply ML model to make fraud predictions"""
        # Add processing timestamp
        df_with_timestamp = df.withColumn("processing_start", current_timestamp())
        
        # Create features vector
        df_with_features = self.create_features_vector(df_with_timestamp)
        
        # Make predictions using broadcast model
        predictions_df = df_with_features.withColumn(
            "prediction_results", 
            self.predict_udf(col("features"))
        )
        
        # Extract prediction components
        result_df = predictions_df.select(
            col("transaction_id"),
            col("timestamp"),
            col("prediction_results").getItem(0).cast("int").alias("prediction"),
            col("prediction_results").getItem(1).alias("fraud_probability"),
            col("prediction_results").getItem(2).alias("confidence"),
            lit("v1.0").alias("model_version"),
            ((unix_timestamp() - unix_timestamp(col("processing_start"))) * 1000).cast("long").alias("processing_time")
        )
        
        return result_df
    
    def write_to_kafka(self, df, output_topic: str):
        """Write predictions to output Kafka topic"""
        
        # Convert DataFrame to JSON
        kafka_df = df.select(
            col("transaction_id").alias("key"),
            to_json(struct([col(c) for c in df.columns])).alias("value")
        )
        
        # Write to Kafka
        query = kafka_df.writeStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", self.kafka_servers) \
            .option("topic", output_topic) \
            .option("checkpointLocation", f"{self.checkpoint_location}/kafka_sink") \
            .trigger(processingTime="10 seconds") \
            .start()
        
        return query
    
    def update_metrics(self, batch_df, batch_id: int):
        """Update Prometheus metrics"""
        try:
            # Count total processed
            count = batch_df.count()
            self.processed_counter.inc(count)
            
            # Count fraud cases
            fraud_count = batch_df.filter(col("prediction") == 1).count()
            self.fraud_counter.inc(fraud_count)
            
            logger.info(f"Batch {batch_id}: Processed {count} transactions, {fraud_count} fraud detected")
            
        except Exception as e:
            logger.error(f"Error updating metrics: {e}")
    
    def start_streaming(self):
        """Start the streaming job"""
        logger.info("Starting fraud detection streaming job...")
        
        # Read from Kafka
        input_df = self.spark.readStream \
            .format("kafka") \
            .option("kafka.bootstrap.servers", self.kafka_servers) \
            .option("subscribe", self.input_topic) \
            .option("startingOffsets", "latest") \
            .option("failOnDataLoss", "false") \
            .load()
        
        # Parse messages
        parsed_df = self.parse_kafka_message(input_df)
        
        # Make predictions
        predictions_df = self.make_predictions(parsed_df)
        
        # Write to output topic
        output_query = self.write_to_kafka(predictions_df, self.output_topic)
        
        # Console sink for debugging (optional)
        console_query = predictions_df.writeStream \
            .outputMode("append") \
            .format("console") \
            .option("truncate", "false") \
            .option("numRows", 10) \
            .trigger(processingTime="30 seconds") \
            .start()
        
        # Metrics update
        metrics_query = predictions_df.writeStream \
            .foreachBatch(self.update_metrics) \
            .option("checkpointLocation", f"{self.checkpoint_location}/metrics") \
            .trigger(processingTime="10 seconds") \
            .start()
        
        logger.info("Streaming queries started")
        
        try:
            # Wait for termination
            output_query.awaitTermination()
        except KeyboardInterrupt:
            logger.info("Stopping streaming job...")
            output_query.stop()
            console_query.stop()
            metrics_query.stop()
            self.spark.stop()

def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fraud Detection Streaming Job')
    parser.add_argument('--kafka-servers', default='localhost:9092', 
                       help='Kafka bootstrap servers')
    parser.add_argument('--input-topic', default='transactions.raw',
                       help='Input Kafka topic')
    parser.add_argument('--output-topic', default='transactions.scored', 
                       help='Output Kafka topic')
    parser.add_argument('--model-path', default='./models/latest/rf_model.pkl',
                       help='Path to ML model')
    parser.add_argument('--checkpoint-location', default='./checkpoint',
                       help='Spark checkpoint location')
    parser.add_argument('--metrics-port', type=int, default=8090,
                       help='Prometheus metrics port')
    
    args = parser.parse_args()
    
    # Create and start streaming job
    streaming_job = FraudDetectionStreaming(
        kafka_bootstrap_servers=args.kafka_servers,
        input_topic=args.input_topic,
        output_topic=args.output_topic,
        model_path=args.model_path,
        checkpoint_location=args.checkpoint_location,
        metrics_port=args.metrics_port
    )
    
    streaming_job.start_streaming()

if __name__ == "__main__":
    main()