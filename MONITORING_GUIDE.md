# 📍 **OUTPUT FILES & MONITORING LOCATIONS GUIDE**

## 🗂️ **OUTPUT FILES LOCATIONS**

### **📊 Model Training Outputs**
```
📁 what i have/
├── 🤖 rf_model.joblib           # Trained Random Forest model
├── 📈 model_metrics.db          # Model performance metrics database
├── 🖼️ RF_BDT9.png             # Model visualization chart
└── 📋 json.json                 # Training results and metrics
```

### **📈 Data Processing Outputs**
```
📁 Project Root/
├── 📊 creditcard_synthetic.csv  # Generated synthetic dataset
├── 🔄 train_processed.csv       # Processed training data
├── ✅ test_processed.csv        # Processed test data
└── 📋 model_metrics.db          # Performance tracking database
```

### **📝 Log Files & Reports**
```
📁 Project Root/
├── 📄 hs_err_pid*.log          # Java/Spark error logs
├── 🔄 replay_pid*.log          # System replay logs
├── 📊 bash.exe.stackdump       # Debug stack dumps
└── 📋 PROJECT_STATUS.md        # Current project status
```

### **🐳 Docker Volumes (When Running)**
```
📁 Docker Volumes/
├── 📊 prometheus-data/          # Prometheus metrics storage
├── 📈 grafana-data/             # Grafana dashboards and config
├── 🗄️ kafka-data/              # Kafka message storage
├── 💾 redis-data/               # Feature store cache
└── 🤖 model-store/              # Model registry storage
```

---

## 🌐 **MONITORING & VISUALIZATION ACCESS**

### **🟢 CURRENTLY AVAILABLE (Local API)**
Since Docker isn't running, here's what you can access now:

#### **🔍 API Endpoints**
```
🌐 http://localhost:5000/health     # API health status
📊 http://localhost:5000/metrics    # Prometheus metrics
📈 http://localhost:5000/stats      # API statistics
🎯 http://localhost:5000/predict    # Fraud prediction (POST)
```

#### **📋 Local Files You Can View**
```bash
# View model metrics database
sqlite3 "what i have/model_metrics.db"
SELECT * FROM model_metrics;

# View training results
cat "what i have/json.json"

# View processed data
head "train_processed.csv"
head "test_processed.csv"
```

### **🔴 REQUIRES DOCKER (Full Monitoring Stack)**
To access Grafana and Prometheus, you need to start Docker services:

#### **🐳 Start Docker Services**
```powershell
# 1. Start Docker Desktop manually (from Start menu)
# 2. Then run:
docker-compose up -d

# 3. Wait 2-3 minutes for services to initialize
```

#### **📊 Once Docker is Running - Access Points:**

##### **🎨 GRAFANA DASHBOARDS**
```
🌐 URL: http://localhost:3000
👤 Username: admin
🔑 Password: admin

📊 Available Dashboards:
├── 🛡️ Fraud Detection Overview
├── 🖥️ System Performance Monitor  
├── 📈 ML Model Performance
└── 🔄 Kafka Streaming Metrics
```

##### **📈 PROMETHEUS METRICS**
```
🌐 URL: http://localhost:9090

🎯 Key Metrics to Explore:
├── 📊 fraud_detection_requests_total
├── ⚡ api_response_time_seconds
├── 🚨 fraud_alerts_total
├── 🔄 kafka_messages_processed
└── 💾 redis_cache_hits_total
```

##### **📋 OTHER MONITORING SERVICES**
```
🔧 Feature Store API:     http://localhost:5001
🤖 Model Registry:        http://localhost:5002  
📨 Kafka UI:              http://localhost:8080
📊 Prometheus Targets:    http://localhost:9090/targets
🔍 Kafka Metrics:         http://localhost:9308/metrics
💾 Redis Metrics:         http://localhost:9121/metrics
```

---

## 🚀 **HOW TO ACCESS EVERYTHING**

### **Method 1: 🏃‍♂️ Quick Local Access (Available Now)**
```powershell
# 1. Start the API (if not already running)
cd "what i have"
C:/PROJECTS/Credit-Card-Fraud-Detection-BigData/.venv/Scripts/python.exe api.py

# 2. Open in browser:
start http://localhost:5000/health
start http://localhost:5000/metrics

# 3. View local outputs:
notepad "json.json"                    # Training results
sqlite3 "model_metrics.db"             # Performance data
```

### **Method 2: 🐳 Full Enterprise Monitoring (Requires Docker)**
```powershell
# 1. Start Docker Desktop from Windows Start Menu
# 2. Wait for Docker to fully initialize (whale icon turns steady)
# 3. Start all services:
docker-compose up -d

# 4. Wait 2-3 minutes, then access:
start http://localhost:3000            # Grafana (admin/admin)
start http://localhost:9090            # Prometheus
start http://localhost:5000            # Fraud API
```

### **Method 3: 📊 View Stored Results (Immediate)**
```powershell
# View model performance chart
start "what i have/RF_BDT9.png"

# View training metrics
notepad "what i have/json.json"

# View project status
notepad PROJECT_STATUS.md

# View sample data
head creditcard_synthetic.csv
```

---

## 🎯 **GRAFANA DASHBOARD FEATURES**

### **🛡️ Fraud Detection Dashboard**
- 📊 Real-time fraud detection rate
- 🚨 Active fraud alerts count  
- 📈 Transaction volume trends
- 🎯 Model accuracy metrics
- ⚡ API response time graphs

### **🖥️ System Performance Dashboard** 
- 💻 CPU and memory usage
- 🌐 Network throughput
- 🐳 Docker container health
- 📊 Database query performance
- 🔄 Service availability status

### **📈 ML Model Performance Dashboard**
- 🎯 Precision, Recall, F1-Score trends
- 📊 Feature importance rankings
- 🔄 Model prediction distribution
- ⏱️ Inference latency metrics
- 🎛️ Model version comparisons

---

## 📂 **CONFIGURATION FILES LOCATIONS**

### **📊 Grafana Configuration**
```
📁 visualize/grafana/
├── 📋 provisioning/
│   ├── 🗂️ dashboards/dashboard.yml
│   └── 🔌 datasources/datasource.yml
└── 📊 dashboards/
    ├── 🛡️ fraud-detection-overview.json
    └── 🖥️ infrastructure-monitoring.json
```

### **📈 Prometheus Configuration**
```
📁 visualize/prometheus/
├── ⚙️ prometheus.yml           # Main configuration
└── 🚨 alert_rules.yml         # Alert definitions
```

---

## 💡 **QUICK TIPS**

### **🔍 To View Results Immediately:**
1. **Open**: `what i have/RF_BDT9.png` - Model performance chart
2. **Open**: `what i have/json.json` - Training metrics
3. **Open**: `PROJECT_STATUS.md` - System status

### **🐳 To Get Full Monitoring:**
1. **Start Docker Desktop** (from Windows Start menu)
2. **Run**: `docker-compose up -d`
3. **Wait 3 minutes**
4. **Visit**: http://localhost:3000 (Grafana)

### **🚨 If Docker Won't Start:**
- Check Windows Services: Docker Desktop Service
- Restart Windows if needed
- Use local API monitoring instead: http://localhost:5000/metrics

---

## 🎉 **WHAT YOU CAN SEE RIGHT NOW**

Even without Docker, you have access to:
✅ **Model performance charts** (`RF_BDT9.png`)
✅ **Training results** (`json.json`) 
✅ **API metrics** (http://localhost:5000/metrics)
✅ **Health status** (http://localhost:5000/health)
✅ **Prediction testing** (http://localhost:5000/predict)

**Your fraud detection system is working! The monitoring is just the visualization layer on top.**