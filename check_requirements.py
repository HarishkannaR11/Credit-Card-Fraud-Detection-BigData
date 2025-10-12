#!/usr/bin/env python3
"""
System Requirements Checker for Fraud Detection System
"""
import subprocess
import sys
import os
from pathlib import Path

def check_command(command, description):
    """Check if a command exists and is executable"""
    try:
        result = subprocess.run(
            command, 
            capture_output=True, 
            text=True, 
            timeout=10
        )
        return result.returncode == 0, result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False, ""

def check_requirements():
    """Check all system requirements"""
    print("=" * 50)
    print("   FRAUD DETECTION SYSTEM - REQUIREMENTS CHECK")
    print("=" * 50)
    print()
    
    requirements = []
    
    # Check Python
    python_ok, python_version = check_command([sys.executable, "--version"], "Python")
    if python_ok:
        version_parts = python_version.split()[1].split('.')
        major, minor = int(version_parts[0]), int(version_parts[1])
        if major >= 3 and minor >= 9:
            print(f"✅ Python {python_version.split()[1]} - OK")
            requirements.append(True)
        else:
            print(f"❌ Python {python_version.split()[1]} - Need 3.9+")
            requirements.append(False)
    else:
        print("❌ Python - Not found")
        requirements.append(False)
    
    # Check pip
    pip_ok, pip_version = check_command([sys.executable, "-m", "pip", "--version"], "pip")
    if pip_ok:
        print(f"✅ pip - OK")
        requirements.append(True)
    else:
        print("❌ pip - Not found")
        requirements.append(False)
    
    # Check Docker
    docker_ok, docker_version = check_command(["docker", "--version"], "Docker")
    if docker_ok:
        print(f"✅ Docker - OK ({docker_version})")
        requirements.append(True)
    else:
        print("❌ Docker - Not found (optional for local API)")
        requirements.append(False)
    
    # Check Docker Compose
    compose_ok, compose_version = check_command(["docker-compose", "--version"], "Docker Compose")
    if compose_ok:
        print(f"✅ Docker Compose - OK")
        requirements.append(True)
    else:
        print("❌ Docker Compose - Not found (optional for local API)")
        requirements.append(False)
    
    print()
    print("=" * 50)
    print("   PROJECT FILES CHECK")
    print("=" * 50)
    
    # Check important files
    important_files = [
        "requirements.txt",
        "what i have/api.py", 
        "what i have/rf_model.joblib",
        "docker-compose.yml",
        "README.md"
    ]
    
    file_checks = []
    for file_path in important_files:
        if os.path.exists(file_path):
            print(f"✅ {file_path}")
            file_checks.append(True)
        else:
            print(f"❌ {file_path} - Missing")
            file_checks.append(False)
    
    print()
    print("=" * 50)
    print("   SYSTEM RECOMMENDATIONS")
    print("=" * 50)
    
    # Basic requirements for API
    basic_ok = requirements[0] and requirements[1] and file_checks[0] and file_checks[1]
    
    # Full system requirements  
    full_ok = all(requirements) and all(file_checks)
    
    print()
    if basic_ok:
        print("🟢 BASIC SETUP: You can run the local API!")
        print("   Command: python \"what i have/api.py\"")
    else:
        print("🔴 BASIC SETUP: Missing requirements for local API")
    
    print()
    if full_ok:
        print("🟢 FULL SYSTEM: You can run the complete Docker system!")  
        print("   Command: docker-compose up -d")
    else:
        print("🟡 FULL SYSTEM: Missing Docker components (optional)")
    
    print()
    print("=" * 50)
    print("   QUICK START OPTIONS")
    print("=" * 50)
    
    if basic_ok:
        print("🚀 Option 1 - Local API (Recommended):")
        print("   1. Run: setup.bat (Windows) or python check_requirements.py")
        print("   2. Choose option 1")
        print()
    
    if docker_ok:
        print("🐳 Option 2 - Full Docker System:")
        print("   1. Run: docker-compose up -d")
        print("   2. Wait 2-3 minutes") 
        print("   3. Access: http://localhost:5000")
        print()
    
    print("📖 For detailed instructions, see: HOW_TO_RUN.md")
    
    return basic_ok, full_ok

if __name__ == "__main__":
    try:
        basic, full = check_requirements()
        
        print()
        print("=" * 50)
        print("   SUMMARY")
        print("=" * 50)
        
        if basic:
            print("✅ Ready to run fraud detection API!")
        elif full:
            print("✅ Ready to run full system!")
        else:
            print("❌ Please install missing requirements")
            
        print()
        input("Press Enter to continue...")
        
    except KeyboardInterrupt:
        print("\n\nSetup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error checking requirements: {e}")
        sys.exit(1)