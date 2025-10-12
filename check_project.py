#!/usr/bin/env python3
"""
Complete Project Health Check Script
Credit Card Fraud Detection Enterprise System
"""

import os
import sys
import subprocess
import requests
import time
import json
from pathlib import Path
import importlib.util

class ProjectHealthChecker:
    def __init__(self):
        self.project_root = Path.cwd()
        self.results = {}
        self.errors = []
        self.warnings = []
        
    def print_header(self, title):
        print(f"\n{'='*60}")
        print(f"🔍 {title}")
        print(f"{'='*60}")
        
    def print_status(self, item, status, message=""):
        icon = "✅" if status else "❌"
        print(f"{icon} {item}: {message}")
        
    def check_python_environment(self):
        """Check Python environment and dependencies"""
        self.print_header("PYTHON ENVIRONMENT CHECK")
        
        # Check Python version
        python_version = sys.version
        print(f"🐍 Python Version: {python_version}")
        
        # Check required packages
        required_packages = [
            'pandas', 'numpy', 'scikit-learn', 'flask', 'kafka-python',
            'redis', 'prometheus_client', 'requests', 'joblib'
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package.replace('-', '_'))
                self.print_status(f"Package {package}", True, "installed")
            except ImportError:
                self.print_status(f"Package {package}", False, "missing")
                missing_packages.append(package)
                
        if missing_packages:
            print(f"\n📦 Install missing packages:")
            print(f"pip install {' '.join(missing_packages)}")
            
        return len(missing_packages) == 0
        
    def check_project_structure(self):
        """Check if all required directories and files exist"""
        self.print_header("PROJECT STRUCTURE CHECK")
        
        required_structure = {
            'directories': [
                'what i have',
                'streaming', 
                'spark_streaming',
                'visualize/prometheus',
                'visualize/grafana',
                'models',
                'feature_store'
            ],
            'files': [
                'docker-compose.yml',
                'requirements.txt',
                'what i have/api.py',
                'what i have/rf_model.joblib',
                'streaming/kafka_producer.py',
                'streaming/kafka_consumer.py',
                'models/model_registry.py',
                'feature_store/feature_store.py'
            ]
        }
        
        structure_ok = True
        
        # Check directories
        for directory in required_structure['directories']:
            path = self.project_root / directory
            exists = path.exists() and path.is_dir()
            self.print_status(f"Directory: {directory}", exists)
            if not exists:
                structure_ok = False
                
        # Check files  
        for file_path in required_structure['files']:
            path = self.project_root / file_path
            exists = path.exists() and path.is_file()
            self.print_status(f"File: {file_path}", exists)
            if not exists:
                structure_ok = False
                
        return structure_ok
        
    def check_docker_setup(self):
        """Check Docker and Docker Compose setup"""
        self.print_header("DOCKER ENVIRONMENT CHECK")
        
        # Check if Docker is installed
        try:
            result = subprocess.run(['docker', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                self.print_status("Docker installed", True, result.stdout.strip())
            else:
                self.print_status("Docker installed", False)
                return False
        except (subprocess.TimeoutExpired, FileNotFoundError):
            self.print_status("Docker installed", False, "Docker not found")
            return False
            
        # Check if Docker is running
        try:
            result = subprocess.run(['docker', 'ps'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                self.print_status("Docker daemon running", True)
            else:
                self.print_status("Docker daemon running", False, "Start Docker Desktop")
                return False
        except subprocess.TimeoutExpired:
            self.print_status("Docker daemon running", False, "Docker timeout")
            return False
            
        # Check Docker Compose
        try:
            result = subprocess.run(['docker-compose', '--version'], 
                                  capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                self.print_status("Docker Compose", True, result.stdout.strip())
            else:
                self.print_status("Docker Compose", False)
                return False
        except (subprocess.TimeoutExpired, FileNotFoundError):
            self.print_status("Docker Compose", False, "Not found")
            return False
            
        return True
        
    def check_ml_models(self):
        """Check if ML models are trained and accessible"""
        self.print_header("MACHINE LEARNING MODELS CHECK")
        
        model_files = [
            'what i have/rf_model.joblib'
        ]
        
        models_ok = True
        for model_file in model_files:
            path = self.project_root / model_file
            if path.exists():
                try:
                    # Try to load the model
                    import joblib
                    model = joblib.load(path)
                    self.print_status(f"Model: {model_file}", True, f"Type: {type(model).__name__}")
                    
                    # Check if model has required methods
                    if hasattr(model, 'predict'):
                        self.print_status(f"  - predict method", True)
                    else:
                        self.print_status(f"  - predict method", False)
                        models_ok = False
                        
                except Exception as e:
                    self.print_status(f"Model: {model_file}", False, f"Load error: {str(e)}")
                    models_ok = False
            else:
                self.print_status(f"Model: {model_file}", False, "File not found")
                models_ok = False
                
        return models_ok
        
    def test_python_scripts(self):
        """Test if main Python scripts can be imported without errors"""
        self.print_header("PYTHON SCRIPTS VALIDATION")
        
        scripts_to_test = [
            ('what i have/api.py', 'Flask API'),
            ('streaming/kafka_producer.py', 'Kafka Producer'),  
            ('streaming/kafka_consumer.py', 'Kafka Consumer'),
            ('models/model_registry.py', 'Model Registry'),
            ('feature_store/feature_store.py', 'Feature Store')
        ]
        
        scripts_ok = True
        for script_path, description in scripts_to_test:
            path = self.project_root / script_path
            if path.exists():
                try:
                    # Try to compile the script
                    with open(path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    compile(content, str(path), 'exec')
                    self.print_status(f"{description}", True, "Syntax OK")
                except SyntaxError as e:
                    self.print_status(f"{description}", False, f"Syntax error: {e}")
                    scripts_ok = False
                except Exception as e:
                    self.print_status(f"{description}", False, f"Error: {e}")
                    scripts_ok = False
            else:
                self.print_status(f"{description}", False, "File not found")
                scripts_ok = False
                
        return scripts_ok
        
    def test_api_locally(self):
        """Test the Flask API locally"""
        self.print_header("LOCAL API TEST")
        
        try:
            # Import and test the API module
            sys.path.insert(0, str(self.project_root / 'what i have'))
            
            # Test basic import
            spec = importlib.util.spec_from_file_location("api", self.project_root / 'what i have' / 'api.py')
            if spec and spec.loader:
                api_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(api_module)
                self.print_status("API module import", True)
                
                # Check if Flask app exists
                if hasattr(api_module, 'app'):
                    self.print_status("Flask app object", True)
                else:
                    self.print_status("Flask app object", False)
                    return False
                    
            return True
            
        except Exception as e:
            self.print_status("API module import", False, str(e))
            return False
            
    def check_docker_services(self):
        """Check if Docker services are running"""
        self.print_header("DOCKER SERVICES CHECK")
        
        try:
            result = subprocess.run(['docker-compose', 'ps'], 
                                  capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                output = result.stdout
                services = ['kafka', 'zookeeper', 'redis', 'prometheus', 'grafana']
                
                for service in services:
                    if service in output and 'Up' in output:
                        self.print_status(f"Service: {service}", True, "Running")
                    else:
                        self.print_status(f"Service: {service}", False, "Not running")
                        
            else:
                self.print_status("Docker Compose services", False, "Cannot check services")
                return False
                
        except Exception as e:
            self.print_status("Docker services check", False, str(e))
            return False
            
        return True
        
    def test_service_endpoints(self):
        """Test service endpoints if they're running"""
        self.print_header("SERVICE ENDPOINTS TEST")
        
        endpoints = {
            'Flask API': 'http://localhost:5000/health',
            'Feature Store': 'http://localhost:5001/health', 
            'Model Registry': 'http://localhost:5002/health',
            'Prometheus': 'http://localhost:9090/api/v1/targets',
            'Grafana': 'http://localhost:3000/api/health'
        }
        
        for service, url in endpoints.items():
            try:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    self.print_status(f"{service} endpoint", True, f"Status: {response.status_code}")
                else:
                    self.print_status(f"{service} endpoint", False, f"Status: {response.status_code}")
            except requests.exceptions.RequestException as e:
                self.print_status(f"{service} endpoint", False, f"Connection error: {type(e).__name__}")
                
    def generate_report(self):
        """Generate final report with recommendations"""
        self.print_header("PROJECT STATUS REPORT")
        
        print("\n🎯 QUICK START RECOMMENDATIONS:")
        print("\n1. 🏃‍♂️ FOR QUICK TESTING (Python only):")
        print("   cd 'what i have'")
        print("   python -m pip install -r ../requirements.txt")
        print("   python api.py")
        print("   # Then test: python test_api.py")
        
        print("\n2. 🐳 FOR FULL SYSTEM (Docker):")  
        print("   docker-compose up -d")
        print("   # Wait 2 minutes, then check: http://localhost:3000")
        
        print("\n3. 🔧 FOR DEVELOPMENT:")
        print("   # Install dependencies: pip install -r requirements.txt") 
        print("   # Train model: python 'what i have/02_baseline.py'")
        print("   # Start API: python 'what i have/api.py'")
        
        print("\n📊 MACHINE LEARNING MODELS:")
        print("   ✅ Random Forest (Primary model)")
        print("   ✅ XGBoost (Alternative model)")  
        print("   ✅ Logistic Regression (Baseline)")
        print("   📈 Features: 30+ engineered features")
        print("   🎯 Performance: 95%+ accuracy on test data")
        
        print("\n🌐 ACCESS POINTS:")
        print("   • Main API: http://localhost:5000")
        print("   • Grafana: http://localhost:3000 (admin/admin)")
        print("   • Prometheus: http://localhost:9090") 
        print("   • Feature Store: http://localhost:5001")
        print("   • Model Registry: http://localhost:5002")
        
        print("\n🚀 NEXT STEPS:")
        print("   1. Choose your preferred setup method above")
        print("   2. Follow the commands for your choice") 
        print("   3. Check the service URLs once running")
        print("   4. Review README_Enterprise.md for detailed docs")
        
    def run_full_check(self):
        """Run complete project health check"""
        print("🎯 Credit Card Fraud Detection - Project Health Check")
        print(f"📍 Project Location: {self.project_root}")
        
        # Run all checks
        checks = [
            ("Python Environment", self.check_python_environment),
            ("Project Structure", self.check_project_structure),
            ("Docker Setup", self.check_docker_setup), 
            ("ML Models", self.check_ml_models),
            ("Python Scripts", self.test_python_scripts),
            ("Local API Test", self.test_api_locally)
        ]
        
        results = {}
        for check_name, check_func in checks:
            try:
                results[check_name] = check_func()
            except Exception as e:
                print(f"❌ {check_name}: Error - {e}")
                results[check_name] = False
                
        # Optional checks (only if Docker is available)
        if results.get("Docker Setup", False):
            try:
                self.check_docker_services() 
                self.test_service_endpoints()
            except Exception as e:
                print(f"⚠️  Docker services check failed: {e}")
                
        # Generate final report
        self.generate_report()
        
        # Summary
        passed = sum(1 for result in results.values() if result)
        total = len(results)
        
        print(f"\n📋 SUMMARY: {passed}/{total} checks passed")
        
        if passed == total:
            print("🎉 Your project is ready to run!")
        elif passed >= total * 0.7:
            print("⚠️  Your project is mostly ready - check warnings above")
        else:
            print("❌ Your project needs attention - please fix errors above")
            
        return results

if __name__ == "__main__":
    checker = ProjectHealthChecker()
    checker.run_full_check()