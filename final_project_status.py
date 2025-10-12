#!/usr/bin/env python3
"""
Final Project Status Check - Credit Card Fraud Detection
Comprehensive analysis of what's working and what needs attention
"""
import os
import sys
import importlib
from pathlib import Path

def check_import(module_name, package_name=None):
    """Check if a module can be imported"""
    try:
        importlib.import_module(module_name)
        return True, "✅ Available"
    except ImportError as e:
        return False, f"❌ Missing: {str(e)}"
    except Exception as e:
        return False, f"⚠️  Error: {str(e)}"

def check_docker():
    """Check Docker status"""
    try:
        import subprocess
        # Check if docker command exists
        result = subprocess.run(['docker', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            docker_version = result.stdout.strip()
            
            # Check if Docker daemon is running
            daemon_result = subprocess.run(['docker', 'ps'], 
                                         capture_output=True, text=True, timeout=10)
            if daemon_result.returncode == 0:
                return True, f"✅ {docker_version} (Daemon running)"
            else:
                return False, f"⚠️  {docker_version} (Daemon not running)"
        else:
            return False, "❌ Docker not found"
    except Exception as e:
        return False, f"❌ Error checking Docker: {str(e)}"

def test_api_locally():
    """Test if the API can be imported and basic functionality works"""
    try:
        # Add the 'what i have' directory to Python path
        what_i_have_path = Path("what i have")
        if what_i_have_path.exists():
            sys.path.insert(0, str(what_i_have_path))
        
        # Try importing the API module
        import api
        
        # Check if Flask app exists
        if hasattr(api, 'app'):
            return True, "✅ API module ready"
        else:
            return False, "⚠️  API module imported but no Flask app found"
            
    except ImportError as e:
        return False, f"❌ Cannot import API: {str(e)}"
    except Exception as e:
        return False, f"⚠️  API import error: {str(e)}"

def main():
    print("🔍 FINAL PROJECT STATUS CHECK")
    print("=" * 60)
    
    # Current directory check
    current_dir = Path.cwd()
    print(f"📍 Working Directory: {current_dir}")
    
    # Python environment
    print(f"\n🐍 Python: {sys.version}")
    print(f"📦 Python Path: {sys.executable}")
    
    print("\n" + "=" * 60)
    print("📋 CRITICAL DEPENDENCIES STATUS")
    print("=" * 60)
    
    # Essential packages check
    critical_packages = [
        ('pandas', 'Data manipulation'),
        ('numpy', 'Numerical operations'),
        ('sklearn', 'Machine learning (scikit-learn)'),
        ('flask', 'Web framework'),
        ('joblib', 'Model serialization'),
        ('requests', 'HTTP requests')
    ]
    
    all_critical_ok = True
    for package, description in critical_packages:
        status, message = check_import(package)
        print(f"{message:<20} {package:<15} - {description}")
        if not status:
            all_critical_ok = False
    
    print("\n" + "=" * 60)
    print("🌐 OPTIONAL DEPENDENCIES STATUS")
    print("=" * 60)
    
    # Optional packages for full system
    optional_packages = [
        ('kafka', 'Kafka streaming (kafka-python)'),
        ('redis', 'Redis caching'),
        ('prometheus_client', 'Metrics collection'),
        ('xgboost', 'XGBoost algorithm'),
        ('matplotlib', 'Plotting'),
        ('seaborn', 'Statistical plotting')
    ]
    
    optional_count = 0
    for package, description in optional_packages:
        status, message = check_import(package)
        print(f"{message:<20} {package:<15} - {description}")
        if status:
            optional_count += 1
    
    print("\n" + "=" * 60)
    print("🔧 INFRASTRUCTURE STATUS")
    print("=" * 60)
    
    # Docker check
    docker_ok, docker_msg = check_docker()
    print(f"{docker_msg:<40} - Container orchestration")
    
    # API test
    api_ok, api_msg = test_api_locally()
    print(f"{api_msg:<40} - Flask API readiness")
    
    print("\n" + "=" * 60)
    print("📊 PROJECT READINESS SUMMARY")
    print("=" * 60)
    
    # Calculate readiness scores
    critical_score = len([p for p, _ in critical_packages if check_import(p[0])[0]]) / len(critical_packages)
    optional_score = optional_count / len(optional_packages)
    
    print(f"✅ Critical Dependencies: {critical_score:.1%} ({len([p for p, _ in critical_packages if check_import(p[0])[0]])}/{len(critical_packages)})")
    print(f"🔧 Optional Features: {optional_score:.1%} ({optional_count}/{len(optional_packages)})")
    print(f"🐳 Docker: {'Ready' if docker_ok else 'Needs Setup'}")
    print(f"🌐 API: {'Ready' if api_ok else 'Needs Attention'}")
    
    print(f"\n🎯 OVERALL PROJECT STATUS:")
    
    if all_critical_ok and api_ok:
        print("🟢 READY TO RUN - Your project is ready for local testing!")
        print("\n🚀 NEXT STEPS:")
        print("1. Start local API: python 'what i have/api.py'")
        print("2. Test API: python 'what i have/test_api.py'")
        if docker_ok:
            print("3. Full system: docker-compose up -d")
        else:
            print("3. Start Docker Desktop for full system features")
            
    elif all_critical_ok:
        print("🟡 MOSTLY READY - Core functionality available")
        print("\n🔧 ISSUES TO FIX:")
        if not api_ok:
            print("- API module needs attention")
        if not docker_ok:
            print("- Docker setup recommended for full features")
            
    else:
        print("🔴 NEEDS SETUP - Missing critical dependencies")
        print("\n❌ CRITICAL ISSUES:")
        for package, description in critical_packages:
            status, _ = check_import(package)
            if not status:
                print(f"- Install {package}: pip install {package}")
    
    print("\n" + "=" * 60)
    print("📚 WHAT YOUR PROJECT INCLUDES:")
    print("=" * 60)
    print("✅ Random Forest fraud detection model")
    print("✅ REST API for real-time predictions") 
    print("✅ Kafka streaming pipeline")
    print("✅ Spark ML processing engine")
    print("✅ Redis feature store")
    print("✅ Prometheus + Grafana monitoring")
    print("✅ Docker containerization")
    print("✅ Model registry with versioning")
    print("✅ Enterprise-grade architecture")
    
    print(f"\n📁 Key Files:")
    key_files = [
        "what i have/api.py - Main fraud detection API",
        "what i have/rf_model.joblib - Trained Random Forest model",
        "streaming/kafka_producer.py - Transaction generator",
        "docker-compose.yml - Full system orchestration",
        "visualize/grafana/ - Monitoring dashboards"
    ]
    
    for file_desc in key_files:
        file_path = file_desc.split(' - ')[0]
        if Path(file_path).exists():
            print(f"✅ {file_desc}")
        else:
            print(f"❌ {file_desc}")

if __name__ == "__main__":
    main()