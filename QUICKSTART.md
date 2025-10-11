# 🚀 QUICK START GUIDE - Credit Card Fraud Detection

## 📥 **STEP 1: GET THE DATASET**

### Option A: Download Kaggle Dataset (Recommended)
1. **Go to**: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. **Download**: `creditcard.csv` (150MB)
3. **Place it in**: `C:\PROJECTS\Credit-Card-Fraud-Detection-BigData\`

### Option B: Use Alternative Sources
- **Synthetic Data**: The project can generate synthetic data for testing
- **Other Sources**: Any CSV with similar structure (Time, V1-V28, Amount, Class)

## 🏃‍♂️ **STEP 2: QUICK RUN (3 Options)**

### Option A: Simple Python Run (Fastest Start)
```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess data (if you have creditcard.csv)
python "what i have\01_preprocess.py"

# 3. Train model
python "what i have\02_baseline.py"

# 4. Start API
python "what i have\api.py"

# 5. Test API (in new terminal)
python "what i have\test_api.py"
```

### Option B: Docker Run (Production-like)
```powershell
# 1. Make sure Docker is installed and running
docker --version

# 2. Build and run everything
docker-compose up -d

# 3. Check services
docker-compose ps

# 4. View logs
docker-compose logs -f fraud-api
```

### Option C: Kafka Streaming (Full Real-time System)
```powershell
# 1. Start infrastructure
docker-compose up -d kafka zookeeper

# 2. Wait 30 seconds, then start streaming
python streaming\kafka_producer.py --tps 5 --fraud-rate 0.03

# 3. Start fraud detection (in new terminal)
python streaming\kafka_consumer.py

# 4. Monitor alerts (in another terminal)
python streaming\kafka_consumer.py --mode monitor
```

## 📊 **STEP 3: ACCESS DASHBOARDS**

Once running, access these URLs:
- **API Health**: http://localhost:5000/health
- **Grafana Dashboard**: http://localhost:3000 (admin/admin123)  
- **Prometheus Metrics**: http://localhost:9090
- **API Documentation**: http://localhost:5000/metrics

## 🛠️ **WHAT STILL NEEDS TO BE DONE**

### ✅ Already Complete
- ✅ Data preprocessing pipeline
- ✅ ML models (RF, LR, XGBoost) 
- ✅ REST API with authentication
- ✅ Kafka streaming system
- ✅ Docker containerization
- ✅ Monitoring & dashboards
- ✅ Testing framework
- ✅ CI/CD pipeline

### 🔧 Minor Improvements Needed
1. **Download Dataset**: Get `creditcard.csv` from Kaggle
2. **Configure Environment**: Set up `.env` file with your settings
3. **Scale Testing**: Test with larger datasets
4. **Custom Tuning**: Adjust hyperparameters for your use case
5. **Production Deployment**: Deploy to cloud (AWS/GCP/Azure)

### 🎯 **Optional Enhancements**
1. **Deep Learning Models**: Add neural networks (TensorFlow/PyTorch)
2. **Real-time Alerts**: Email/SMS notifications for fraud
3. **Advanced Monitoring**: ELK stack integration
4. **Model Drift Detection**: Automated model retraining
5. **Multi-model Ensemble**: Combine multiple models

## 🚨 **TROUBLESHOOTING**

### Common Issues & Solutions

#### Issue 1: "No module named 'kafka'"
```powershell
pip install kafka-python
```

#### Issue 2: "Model file not found"
```powershell
# Train the model first
python "what i have\02_baseline.py"
```

#### Issue 3: Docker not starting
```powershell
# Check Docker is running
docker ps

# If not working, restart Docker Desktop
```

#### Issue 4: Kafka connection refused  
```powershell
# Wait for Kafka to fully start (30-60 seconds)
# Check Kafka is running:
docker-compose logs kafka
```

#### Issue 5: Port already in use
```powershell
# Find and kill process using port 5000
netstat -ano | findstr 5000
taskkill /PID <PID_NUMBER> /F
```

## 🎬 **DEMO SCENARIOS**

### Scenario 1: Basic Model Testing
```powershell
# Generate synthetic data and test
python "what i have\fraud_detection_rf.py"
```

### Scenario 2: Real-time Streaming Demo
```powershell
# Terminal 1: Start producer
python streaming\kafka_producer.py --tps 10 --fraud-rate 0.05

# Terminal 2: Start consumer  
python streaming\kafka_consumer.py

# Terminal 3: Monitor alerts
python streaming\kafka_consumer.py --mode monitor
```

### Scenario 3: API Load Testing
```powershell
# Run multiple test requests
python "what i have\test_api.py"
```

## 📈 **SUCCESS METRICS**

You'll know it's working when you see:
- ✅ API returns predictions: `{"prediction": 0, "fraud_probability": 0.02}`
- ✅ Kafka streams process transactions in real-time
- ✅ Grafana shows live metrics and fraud rate
- ✅ Model achieves >90% accuracy on test data
- ✅ System handles 100+ predictions per second

## 🎓 **LEARNING PATH**

1. **Start Simple**: Run Option A (Python only)
2. **Add Containers**: Try Option B (Docker)
3. **Go Streaming**: Implement Option C (Kafka)
4. **Scale Up**: Add more producers/consumers
5. **Monitor**: Use Grafana dashboards
6. **Optimize**: Tune models and performance

## 📞 **NEED HELP?**

Check these resources:
- **Logs**: `docker-compose logs -f [service-name]`
- **Health Check**: http://localhost:5000/health
- **API Status**: http://localhost:5000/metrics
- **Test Connection**: `curl http://localhost:5000/health`

---

**🎉 Your fraud detection system is ready to catch fraudsters in real-time!**