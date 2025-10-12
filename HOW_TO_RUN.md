# 🚀 **HOW TO RUN THE FRAUD DETECTION SYSTEM**

## 📋 **Prerequisites Checklist**

### **✅ Required Software**
```bash
# 1. Python 3.9+ with pip
python --version  # Should show 3.9.0 or higher
pip --version     # Should be available

# 2. Docker Desktop (for full system)
docker --version          # Should show 20.0+ 
docker-compose --version  # Should show 1.29+

# 3. Git (for cloning)
git --version    # Should be available
```

### **🖥️ System Requirements**
- **RAM**: 8GB (minimum 4GB)
- **CPU**: 4+ cores recommended
- **Storage**: 10GB free space
- **OS**: Windows 10/11, Linux, or macOS

---

## 🎯 **RUNNING OPTIONS**

You have **3 ways** to run this system:

### **Option 1: 🏃‍♂️ Quick Local API (2 minutes)**
*Just the ML API for testing*

### **Option 2: 🐳 Full Docker System (5 minutes)**  
*Complete enterprise system with monitoring*

### **Option 3: 🔧 Development Mode (10 minutes)**
*For customization and development*

---

## 🏃‍♂️ **OPTION 1: QUICK LOCAL SETUP**

### **Step 1: Navigate to Project**
```powershell
cd "C:\PROJECTS\Credit-Card-Fraud-Detection-BigData"
```

### **Step 2: Activate Virtual Environment**
```powershell
# If .venv exists (should be already created)
.\.venv\Scripts\activate

# If not, create it:
python -m venv .venv
.\.venv\Scripts\activate
```

### **Step 3: Install Dependencies**
```powershell
# Install Python packages
pip install -r requirements.txt

# This installs:
# - pandas, numpy (data processing)
# - scikit-learn (ML model)
# - flask (API server)
# - requests (HTTP client)
# - joblib (model loading)
```

### **Step 4: Start the API**
```powershell
cd "what i have"
python api.py
```

**✅ SUCCESS! You should see:**
```
Model loaded successfully from rf_model.joblib
Database initialized
Starting ML API server...
 * Running on http://127.0.0.1:5000
```

### **Step 5: Test the API**
Open new terminal and test:
```powershell
# Health check
curl http://localhost:5000/health

# Fraud prediction test
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "{\"Time\": 100, \"V1\": -1.36, \"V2\": -0.07, \"Amount\": 149.62}"
```

**🎉 Your fraud detection API is working!**

---

## 🐳 **OPTION 2: FULL DOCKER SYSTEM**

### **Step 1: Start Docker Desktop**
- Open Docker Desktop application
- Wait for it to fully start (Docker icon should be green)
- Verify: `docker ps` should work without errors

### **Step 2: Navigate to Project**
```powershell
cd "C:\PROJECTS\Credit-Card-Fraud-Detection-BigData"
```

### **Step 3: Start All Services**
```powershell
# Build and start everything
docker-compose up -d --build

# This starts:
# - Kafka (streaming)
# - Redis (feature store) 
# - Prometheus (metrics)
# - Grafana (dashboards)
# - API (fraud detection)
# - Spark (distributed processing)
```

### **Step 4: Wait for Services**
```powershell
# Check if services are starting
docker-compose ps

# View logs (optional)
docker-compose logs -f
```

**Wait 2-3 minutes** for all services to fully initialize.

### **Step 5: Access Services**

| Service | URL | Login |
|---------|-----|-------|
| **Fraud Detection API** | http://localhost:5000 | - |
| **Grafana Dashboard** | http://localhost:3000 | admin/admin |
| **Prometheus Metrics** | http://localhost:9090 | - |
| **Feature Store** | http://localhost:5001 | - |
| **Model Registry** | http://localhost:5002 | - |

### **Step 6: Test Full System**
```powershell
# Test API
curl http://localhost:5000/health

# View Grafana dashboards
# Go to http://localhost:3000 (admin/admin)

# Check Prometheus metrics  
# Go to http://localhost:9090
```

**🎉 Your enterprise system is running!**

---

## 🔧 **OPTION 3: DEVELOPMENT MODE**

### **Step 1: Setup Environment**
```powershell
cd "C:\PROJECTS\Credit-Card-Fraud-Detection-BigData"

# Create fresh virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install all dependencies
pip install -r requirements.txt
```

### **Step 2: Generate Sample Data (Optional)**
```powershell
# Generate synthetic credit card data
python setup_dataset.py

# This creates: creditcard_synthetic.csv
```

### **Step 3: Train Model (Optional)**
```powershell
cd "what i have"
python 02_baseline.py

# This trains and saves: rf_model.joblib
```

### **Step 4: Start Individual Services**

**Terminal 1 - API Server:**
```powershell
cd "what i have"
python api.py
```

**Terminal 2 - Transaction Generator (Optional):**
```powershell
# Start generating fake transactions
python streaming/kafka_producer.py --tps 10
```

**Terminal 3 - Test API:**
```powershell
python "what i have/test_api.py"
```

---

## 🧪 **TESTING YOUR SYSTEM**

### **1. API Health Check**
```powershell
curl http://localhost:5000/health

# Expected response:
{
  "status": "healthy",
  "model_loaded": true,
  "uptime": "0:05:23"
}
```

### **2. Fraud Prediction Test**
```powershell
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 100,
    "V1": -1.36,
    "V2": -0.07,
    "V3": 2.54,
    "Amount": 149.62
  }'

# Expected response:
{
  "is_fraud": false,
  "fraud_probability": 0.23,
  "risk_score": "LOW",
  "processing_time_ms": 45
}
```

### **3. Performance Test**
```powershell
# Test with multiple requests
for i in {1..10}; do
  curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{"Time": 100, "Amount": 150}'
done
```

### **4. View Metrics**
```powershell
# Prometheus format metrics
curl http://localhost:5000/metrics

# Human readable stats
curl http://localhost:5000/stats
```

---

## 🚨 **TROUBLESHOOTING**

### **Common Issues & Solutions**

#### **❌ "Docker daemon not running"**
```powershell
# Solution: Start Docker Desktop manually
# Check: docker ps
```

#### **❌ "Port 5000 already in use"**
```powershell
# Find what's using port 5000
netstat -ano | findstr :5000

# Kill the process or change port in api.py
```

#### **❌ "Module not found errors"**
```powershell
# Make sure virtual environment is activated
.\.venv\Scripts\activate

# Reinstall dependencies
pip install -r requirements.txt
```

#### **❌ "Model file not found"**
```powershell
# Check if model exists
ls "what i have/rf_model.joblib"

# If missing, train new model:
cd "what i have"
python 02_baseline.py
```

#### **❌ Services not starting in Docker**
```powershell
# Check Docker logs
docker-compose logs

# Restart services
docker-compose down
docker-compose up -d
```

### **Getting Help**
```powershell
# View all Docker services
docker-compose ps

# View specific service logs
docker-compose logs fraud-api

# Restart specific service
docker-compose restart fraud-api

# Stop everything
docker-compose down
```

---

## 📊 **MONITORING & VERIFICATION**

### **Service Health Checks**
```powershell
# API Health
curl http://localhost:5000/health

# Prometheus Health  
curl http://localhost:9090/-/healthy

# Check all Docker services
docker-compose ps
```

### **Performance Monitoring**
- **Grafana**: http://localhost:3000 → Real-time dashboards
- **Prometheus**: http://localhost:9090 → Metrics and queries
- **API Stats**: http://localhost:5000/stats → Prediction statistics

### **Log Monitoring**
```powershell
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f fraud-api

# Last 100 lines
docker-compose logs --tail=100 fraud-api
```

---

## 🎯 **WHAT YOU GET WHEN RUNNING**

### **Local API (Option 1)**
✅ REST API for fraud detection  
✅ Real-time ML predictions  
✅ Health monitoring  
✅ Prediction statistics  

### **Full System (Option 2)**  
✅ Everything from Option 1 PLUS:  
✅ Real-time streaming with Kafka  
✅ Distributed processing with Spark  
✅ Feature store with Redis  
✅ Monitoring dashboards with Grafana  
✅ Metrics collection with Prometheus  
✅ Production-ready architecture  

### **Development Mode (Option 3)**
✅ Full control over each component  
✅ Ability to modify and test changes  
✅ Custom model training  
✅ Debug mode with detailed logs  

---

## 🚀 **NEXT STEPS AFTER RUNNING**

1. **Test the API** with sample transactions
2. **View Grafana dashboards** for real-time monitoring  
3. **Check Prometheus metrics** for system performance
4. **Generate load** using the transaction producer
5. **Customize** the system for your specific needs

**🎉 Your enterprise-grade fraud detection system is now ready to process millions of transactions!**