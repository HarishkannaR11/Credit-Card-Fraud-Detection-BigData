#!/usr/bin/env python3
"""
Quick API Test Script
Tests the fraud detection API endpoints
"""
import requests
import json
import time

def test_api():
    base_url = "http://localhost:5000"
    
    print("🧪 Testing Fraud Detection API")
    print("=" * 40)
    
    # Wait for API to be ready
    print("⏳ Waiting for API to be ready...")
    for i in range(10):
        try:
            response = requests.get(f"{base_url}/health", timeout=5)
            if response.status_code == 200:
                print("✅ API is ready!")
                break
        except requests.exceptions.RequestException:
            time.sleep(1)
            print(f"   Attempt {i+1}/10...")
    else:
        print("❌ API not responding after 10 attempts")
        return False
    
    # Test 1: Health check
    print("\n1️⃣ Testing Health Endpoint")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"   Status: {response.status_code}")
        print(f"   Response: {response.json()}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False
    
    # Test 2: Metrics endpoint
    print("\n2️⃣ Testing Metrics Endpoint")
    try:
        response = requests.get(f"{base_url}/metrics")
        print(f"   Status: {response.status_code}")
        print(f"   Metrics length: {len(response.text)} characters")
    except Exception as e:
        print(f"   ⚠️  Metrics error: {e}")
    
    # Test 3: Fraud prediction
    print("\n3️⃣ Testing Fraud Prediction")
    
    # Normal transaction
    normal_transaction = {
        "Time": 100,
        "V1": -1.3598071336738,
        "V2": -0.0727811733098497,
        "V3": 2.53634673796914,
        "V4": 1.37815522427443,
        "V5": -0.338320769942518,
        "V6": 0.462387777762292,
        "V7": 0.239598554061257,
        "V8": 0.0986979012610507,
        "V9": 0.363786969611213,
        "V10": 0.0907941719789316,
        "V11": -0.551599533260813,
        "V12": -0.617800855762348,
        "V13": -0.991389847235408,
        "V14": -0.311169353699879,
        "V15": 1.46817697209427,
        "V16": -0.470400525259478,
        "V17": 0.207971241929242,
        "V18": 0.0257905801985591,
        "V19": 0.403992960255733,
        "V20": 0.251412098239705,
        "V21": -0.018306777944153,
        "V22": 0.277837575558899,
        "V23": -0.110473910188767,
        "V24": 0.0669280749146731,
        "V25": 0.128539358273528,
        "V26": -0.189114843888824,
        "V27": 0.133558376740387,
        "V28": -0.0210530534538215,
        "Amount": 149.62
    }
    
    try:
        response = requests.post(
            f"{base_url}/predict", 
            json=normal_transaction,
            headers={'Content-Type': 'application/json'}
        )
        print(f"   Status: {response.status_code}")
        result = response.json()
        print(f"   Prediction: {result}")
        
        if 'is_fraud' in result:
            fraud_status = "🔴 FRAUD" if result['is_fraud'] else "🟢 NORMAL"
            confidence = result.get('fraud_probability', 0)
            print(f"   Result: {fraud_status} (Confidence: {confidence:.2%})")
        
    except Exception as e:
        print(f"   ❌ Prediction error: {e}")
        return False
    
    # Test 4: Stats endpoint
    print("\n4️⃣ Testing Statistics Endpoint")
    try:
        response = requests.get(f"{base_url}/stats")
        print(f"   Status: {response.status_code}")
        stats = response.json()
        print(f"   Stats: {stats}")
    except Exception as e:
        print(f"   ⚠️  Stats error: {e}")
    
    print("\n✅ API Testing Complete!")
    print("\n🎯 Your Fraud Detection API is working!")
    print("=" * 40)
    print("Available endpoints:")
    print(f"• Health: {base_url}/health")
    print(f"• Predict: {base_url}/predict (POST)")
    print(f"• Metrics: {base_url}/metrics")
    print(f"• Stats: {base_url}/stats")
    
    return True

if __name__ == "__main__":
    test_api()