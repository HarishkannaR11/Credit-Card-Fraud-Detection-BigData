#!/bin/bash

# Comprehensive deployment script for Credit Card Fraud Detection System

set -e  # Exit on any error

echo "🚀 Starting Credit Card Fraud Detection System Deployment"
echo "=================================================="

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to wait for service to be ready
wait_for_service() {
    local service_name=$1
    local url=$2
    local max_attempts=30
    local attempt=1
    
    echo "⏳ Waiting for $service_name to be ready..."
    
    while [ $attempt -le $max_attempts ]; do
        if curl -f -s "$url" >/dev/null 2>&1; then
            echo "✅ $service_name is ready!"
            return 0
        fi
        
        echo "   Attempt $attempt/$max_attempts - $service_name not ready yet..."
        sleep 10
        attempt=$((attempt + 1))
    done
    
    echo "❌ $service_name failed to start within timeout"
    return 1
}

# Check prerequisites
echo "🔍 Checking prerequisites..."

if ! command_exists docker; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

if ! command_exists docker-compose; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

echo "✅ Prerequisites check passed"

# Create necessary directories
echo "📁 Creating necessary directories..."
mkdir -p monitoring/grafana/provisioning/datasources
mkdir -p monitoring/grafana/provisioning/dashboards
mkdir -p data/models

# Copy model file if it exists
if [ -f "what i have/rf_model.joblib" ]; then
    cp "what i have/rf_model.joblib" data/models/
    echo "✅ Model file copied"
else
    echo "⚠️  Model file not found. You may need to train a model first."
fi

# Setup environment variables
echo "⚙️  Setting up environment..."
if [ ! -f ".env" ]; then
    cat > .env << EOF
# Kafka Configuration
KAFKA_BOOTSTRAP_SERVERS=localhost:9092

# API Configuration
SECRET_KEY=$(openssl rand -hex 32)
API_KEY=$(openssl rand -hex 16)
MODEL_PATH=/app/models/rf_model.joblib

# Database
DB_PATH=/app/data/model_metrics.db

# Flask Configuration
FLASK_ENV=production
PORT=5000

# Monitoring
GRAFANA_ADMIN_PASSWORD=admin123
EOF
    echo "✅ Environment file created"
else
    echo "✅ Environment file already exists"
fi

# Build and start services
echo "🐳 Building and starting Docker containers..."
docker-compose down --volumes --remove-orphans 2>/dev/null || true

# Build images
docker-compose build --no-cache

# Start infrastructure services first
echo "🚀 Starting infrastructure services..."
docker-compose up -d zookeeper kafka

# Wait for Kafka to be ready
echo "⏳ Waiting for Kafka to initialize..."
sleep 30

# Create Kafka topics
echo "📝 Creating Kafka topics..."
docker-compose exec kafka kafka-topics --create --topic transactions --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1 --if-not-exists
docker-compose exec kafka kafka-topics --create --topic fraud-alerts --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1 --if-not-exists

echo "✅ Kafka topics created"

# Start application services
echo "🚀 Starting application services..."
docker-compose up -d fraud-api prometheus grafana

# Wait for services to be ready
wait_for_service "Fraud Detection API" "http://localhost:5000/health"
wait_for_service "Prometheus" "http://localhost:9090"
wait_for_service "Grafana" "http://localhost:3000"

# Start streaming services
echo "🚀 Starting streaming services..."
docker-compose up -d transaction-producer fraud-consumer

# Final status check
echo ""
echo "🎉 Deployment completed successfully!"
echo "=================================================="
echo ""
echo "📊 Service URLs:"
echo "   • Fraud Detection API: http://localhost:5000"
echo "   • API Health Check: http://localhost:5000/health"
echo "   • Grafana Dashboard: http://localhost:3000 (admin/admin123)"
echo "   • Prometheus: http://localhost:9090"
echo ""
echo "🔧 Management Commands:"
echo "   • View logs: docker-compose logs -f [service-name]"
echo "   • Stop all services: docker-compose down"
echo "   • Restart service: docker-compose restart [service-name]"
echo "   • Scale producer: docker-compose up -d --scale transaction-producer=2"
echo ""
echo "🧪 Test the API:"
echo "   curl -X POST http://localhost:5000/predict \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -H 'X-API-Key: your-api-key' \\"
echo "     -d '{\"features\": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0]}'"
echo ""
echo "📱 Monitor fraud alerts:"
echo "   docker-compose exec fraud-consumer python streaming/kafka_consumer.py --mode monitor"
echo ""

# Show running containers
echo "📦 Running containers:"
docker-compose ps

echo "✨ System is ready for fraud detection!"