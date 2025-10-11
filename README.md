# Credit Card Fraud Detection - Big Data Project

A comprehensive real-time credit card fraud detection system using machine learning, big data technologies, and streaming data processing.

## 🏗️ Architecture Overview

```
┌─────────────────┐    ┌──────────────┐    ┌─────────────────┐
│   Data Sources  │───▶│    Kafka     │───▶│  Spark Streaming│
│  (Transactions) │    │   Producer   │    │   Processing    │
└─────────────────┘    └──────────────┘    └─────────────────┘
                                                      │
                                                      ▼
┌─────────────────┐    ┌──────────────┐    ┌─────────────────┐
│   Grafana       │◀───│     API      │◀───│   ML Models     │
│  Dashboards     │    │   Service    │    │ (RF, LR, XGB)   │
└─────────────────┘    └──────────────┘    └─────────────────┘
                              │                       │
                              ▼                       ▼
                    ┌──────────────┐    ┌─────────────────┐
                    │   SQLite     │    │      HDFS       │
                    │   Metrics    │    │  Model Storage  │
                    └──────────────┘    └─────────────────┘
```

## 🚀 Features

### ✅ Completed
- **Data Preprocessing**: Automated feature scaling, train-test split, and data preparation
- **ML Models**: Random Forest, Logistic Regression with class imbalance handling
- **Spark Integration**: Big data processing with PySpark MLlib
- **REST API**: Flask-based prediction service with metrics tracking
- **Real-time Metrics**: SQLite-based logging with thread-safe operations
- **HDFS Integration**: Distributed storage for datasets and models

### 🔧 In Progress / Planned
- **Kafka Streaming**: Real-time transaction processing pipeline
- **Enhanced Monitoring**: Grafana dashboards and alerting
- **Model Optimization**: Hyperparameter tuning and cross-validation
- **Containerization**: Docker deployment with orchestration
- **CI/CD Pipeline**: Automated testing and deployment

## 📋 Prerequisites

- Python 3.8+
- Apache Spark 3.x
- Apache Kafka 2.8+
- Hadoop/HDFS cluster
- Docker (optional)

## � **QUICK START (3 Steps)**

### **Step 1: Get Dataset** 📥
- **Download**: `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Place in**: Project root directory
- **Alternative**: Run `python setup_dataset.py --synthetic` for synthetic data

### **Step 2: Run Setup** ⚡
**Windows PowerShell:**
```powershell
# Run the automated setup script
.\setup_windows.ps1
# Choose option 1 for quick start
```

**Manual Setup:**
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Setup dataset
python setup_dataset.py

# 3. Train model
python "what i have\02_baseline.py" 

# 4. Start API
python "what i have\api.py"
```

### **Step 3: Test System** 🧪
```bash
# Test the API
python "what i have\test_api.py"

# Check health
curl http://localhost:5000/health
```

## �🛠️ Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/HarishkannaR11/Credit-Card-Fraud-Detection-BigData.git
cd Credit-Card-Fraud-Detection-BigData
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Setup Hadoop/HDFS
```bash
# Start Hadoop services
start-dfs.sh
start-yarn.sh

# Create HDFS directories
hdfs dfs -mkdir -p /user/krisharish/creditcard_data
```

### 4. Setup Kafka
```bash
# Start Zookeeper
bin/zookeeper-server-start.sh config/zookeeper.properties

# Start Kafka Server
bin/kafka-server-start.sh config/server.properties

# Create topics
bin/kafka-topics.sh --create --topic transactions --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1
bin/kafka-topics.sh --create --topic fraud-alerts --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
```

## 🎯 Usage

### Data Preprocessing
```bash
python "what i have/01_preprocess.py"
```

### Train Models
```bash
# Baseline models
python "what i have/02_baseline.py"

# Spark MLlib training
python "what i have/rf_spark.py"
```

### Start API Service
```bash
python "what i have/api.py"
```

### Test API
```bash
python "what i have/test_api.py"
```

### Kafka Streaming (New)
```bash
# Start producer
python streaming/kafka_producer.py

# Start consumer
python streaming/kafka_consumer.py
```

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Make fraud prediction |
| `/metrics` | GET | Get current metrics |
| `/health` | GET | Health check |
| `/metrics/detailed` | GET | Detailed metrics from DB |

### Example Request
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, -0.5, 1.2, ..., 0.8]}'
```

## 📈 Monitoring

- **Grafana Dashboard**: http://localhost:3000
- **API Metrics**: http://localhost:5000/metrics
- **Health Status**: http://localhost:5000/health

## 🧪 Model Performance

| Model | ROC-AUC | PR-AUC | Precision | Recall |
|-------|---------|--------|-----------|--------|
| Random Forest | 0.97+ | 0.85+ | 0.90+ | 0.82+ |
| Logistic Regression | 0.95+ | 0.80+ | 0.88+ | 0.78+ |

## 🔧 Configuration

### Environment Variables
```bash
export KAFKA_BOOTSTRAP_SERVERS=localhost:9092
export HDFS_NAMENODE=hdfs://localhost:9000
export MODEL_PATH=rf_model.joblib
```

## 🐳 Docker Deployment

```bash
# Build and run
docker-compose up -d
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👥 Authors

- **Harishkanna R** - *Initial work* - [HarishkannaR11](https://github.com/HarishkannaR11)

## 🙏 Acknowledgments

- Credit Card Fraud Detection Dataset
- Apache Spark and Kafka communities
- Scikit-learn and Flask frameworks 
