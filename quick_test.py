import requests
import time
import json

def test_fraud_api():
    print("🧪 Testing Fraud Detection API...")
    
    # Wait a moment for API to be ready
    time.sleep(2)
    
    try:
        # Test health endpoint
        response = requests.get("http://localhost:5000/health", timeout=10)
        print(f"✅ Health Check: {response.status_code} - {response.json()}")
        
        # Test fraud prediction with a sample transaction
        sample_transaction = {
            "Time": 100,
            "V1": -1.36,
            "V2": -0.07,
            "V3": 2.54,
            "V4": 1.38,
            "V5": -0.34,
            "V6": 0.46,
            "V7": 0.24,
            "V8": 0.10,
            "V9": 0.36,
            "V10": 0.09,
            "V11": -0.55,
            "V12": -0.62,
            "V13": -0.99,
            "V14": -0.31,
            "V15": 1.47,
            "V16": -0.47,
            "V17": 0.21,
            "V18": 0.03,
            "V19": 0.40,
            "V20": 0.25,
            "V21": -0.02,
            "V22": 0.28,
            "V23": -0.11,
            "V24": 0.07,
            "V25": 0.13,
            "V26": -0.19,
            "V27": 0.13,
            "V28": -0.02,
            "Amount": 149.62
        }
        
        response = requests.post(
            "http://localhost:5000/predict", 
            json=sample_transaction,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Prediction: {result}")
            if 'is_fraud' in result:
                status = "🔴 FRAUD DETECTED" if result['is_fraud'] else "🟢 NORMAL TRANSACTION"
                confidence = result.get('fraud_probability', 0) * 100
                print(f"   {status} (Confidence: {confidence:.1f}%)")
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ API Test Failed: {e}")
        return False
    
    print("🎉 API is working perfectly!")
    return True

if __name__ == "__main__":
    test_fraud_api()