#!/usr/bin/env python3
"""
System Health Check and Error Verification Script
Verifies all components and dependencies are properly installed
"""

import sys
import os
import importlib
import subprocess
from pathlib import Path

def check_python_version():
    """Check Python version compatibility"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - Compatible")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - Requires Python 3.8+")
        return False

def check_required_packages():
    """Check if required packages can be imported"""
    print("\n📦 Checking required packages...")
    
    # Core packages (must have)
    core_packages = {
        'numpy': 'numpy',
        'pandas': 'pandas', 
        'sklearn': 'scikit-learn',
        'flask': 'Flask',
        'requests': 'requests',
        'joblib': 'joblib'
    }
    
    # Optional packages (nice to have)
    optional_packages = {
        'kafka': 'kafka-python',
        'pyspark': 'pyspark',
        'xgboost': 'xgboost', 
        'prometheus_client': 'prometheus-client',
        'redis': 'redis',
        'jwt': 'PyJWT'
    }
    
    results = {'core': {}, 'optional': {}}
    
    # Check core packages
    for package, pip_name in core_packages.items():
        try:
            importlib.import_module(package)
            print(f"✅ {pip_name}")
            results['core'][package] = True
        except ImportError:
            print(f"❌ {pip_name} - Install with: pip install {pip_name}")
            results['core'][package] = False
    
    # Check optional packages  
    for package, pip_name in optional_packages.items():
        try:
            importlib.import_module(package)
            print(f"✅ {pip_name} (optional)")
            results['optional'][package] = True
        except ImportError:
            print(f"⚠️  {pip_name} (optional) - Install with: pip install {pip_name}")
            results['optional'][package] = False
    
    return results

def check_docker_availability():
    """Check if Docker is available and running"""
    print("\n🐳 Checking Docker...")
    
    try:
        # Check if docker command exists
        result = subprocess.run(['docker', '--version'], 
                              capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print(f"✅ Docker installed: {result.stdout.strip()}")
            
            # Check if Docker daemon is running
            try:
                result = subprocess.run(['docker', 'ps'], 
                                      capture_output=True, text=True, timeout=10)
                if result.returncode == 0:
                    print("✅ Docker daemon is running")
                    return True
                else:
                    print("⚠️  Docker installed but daemon not running")
                    return False
            except:
                print("⚠️  Cannot check Docker daemon status")
                return False
        else:
            print("❌ Docker not installed or not in PATH")
            return False
            
    except FileNotFoundError:
        print("❌ Docker not found")
        return False
    except subprocess.TimeoutExpired:
        print("⚠️  Docker command timed out")
        return False

def check_project_structure():
    """Verify project directory structure"""
    print("\n📁 Checking project structure...")
    
    required_dirs = [
        'what i have',
        'streaming', 
        'spark_streaming',
        'models',
        'feature_store',
        'visualize',
        'tests'
    ]
    
    required_files = [
        'docker-compose.yml',
        'requirements.txt',
        'setup_dataset.py'
    ]
    
    project_root = Path('.')
    all_good = True
    
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"✅ Directory: {dir_name}/")
        else:
            print(f"⚠️  Missing directory: {dir_name}/")
            all_good = False
    
    for file_name in required_files:
        file_path = project_root / file_name
        if file_path.exists():
            print(f"✅ File: {file_name}")
        else:
            print(f"❌ Missing file: {file_name}")
            all_good = False
    
    return all_good

def check_model_files():
    """Check if model files exist"""
    print("\n🤖 Checking model files...")
    
    model_files = [
        'what i have/rf_model.joblib'
    ]
    
    found_models = []
    for model_file in model_files:
        if Path(model_file).exists():
            print(f"✅ Model found: {model_file}")
            found_models.append(model_file)
        else:
            print(f"⚠️  Model not found: {model_file}")
    
    return found_models

def generate_quick_fix_script():
    """Generate a script to fix common issues"""
    print("\n🔧 Generating quick fix commands...")
    
    fix_commands = [
        "# Quick fix commands for common issues",
        "",
        "# Install missing Python packages:",
        "pip install pandas numpy scikit-learn flask requests joblib",
        "pip install kafka-python pyspark xgboost prometheus-client redis PyJWT",
        "",
        "# Generate sample dataset if missing:",
        "python setup_dataset.py",
        "", 
        "# Train model if missing:",
        "python \"what i have/02_baseline.py\"",
        "",
        "# Start basic API (without Docker):",
        "python \"what i have/api.py\"",
        "",
        "# Start full Docker stack:",
        "docker-compose up -d",
    ]
    
    with open('quick_fix.txt', 'w') as f:
        f.write('\n'.join(fix_commands))
    
    print("💾 Created quick_fix.txt with fix commands")

def main():
    """Main health check routine"""
    print("🏥 FRAUD DETECTION SYSTEM - HEALTH CHECK")
    print("=" * 50)
    
    checks_passed = 0
    total_checks = 5
    
    # Run all checks
    if check_python_version():
        checks_passed += 1
    
    package_results = check_required_packages()
    core_ok = all(package_results['core'].values())
    if core_ok:
        checks_passed += 1
    
    if check_docker_availability():
        checks_passed += 1
    
    if check_project_structure():
        checks_passed += 1
    
    model_files = check_model_files()
    if model_files:
        checks_passed += 1
    
    # Summary
    print("\n" + "=" * 50)
    print("📋 HEALTH CHECK SUMMARY")
    print("=" * 50)
    
    print(f"✅ Checks passed: {checks_passed}/{total_checks}")
    
    if checks_passed == total_checks:
        print("🎉 All systems ready!")
        print("🚀 You can start with: docker-compose up -d")
    elif checks_passed >= 3:
        print("⚠️  Most systems ready - minor issues detected")
        print("🏃‍♂️ You can try: python 'what i have/api.py'")
    else:
        print("❌ Multiple issues detected")
        print("🔧 Run the commands in quick_fix.txt to resolve")
    
    # Generate fix script
    generate_quick_fix_script()
    
    # Next steps
    print("\n🎯 NEXT STEPS:")
    if not core_ok:
        print("1. Install missing Python packages: pip install -r requirements.txt")
    if not model_files:
        print("2. Generate dataset and train model: python setup_dataset.py")
    print("3. Choose your deployment option:")
    print("   • Quick start: python 'what i have/api.py'") 
    print("   • Full system: docker-compose up -d")
    print("   • Enterprise setup: ./setup_enterprise.ps1")

if __name__ == "__main__":
    main()