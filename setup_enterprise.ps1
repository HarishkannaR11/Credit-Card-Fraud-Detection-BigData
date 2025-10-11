# Enhanced Credit Card Fraud Detection - Complete Setup Script
# Run this script in PowerShell as Administrator

Write-Host "========================================" -ForegroundColor Green
Write-Host "🚀 Credit Card Fraud Detection" -ForegroundColor Green  
Write-Host "Enterprise Big Data Pipeline Setup" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

# Check if running as Administrator
$currentPrincipal = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
if (-not $currentPrincipal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "⚠️  For best results, run this script as Administrator" -ForegroundColor Yellow
    Write-Host "Some features may not work without admin privileges" -ForegroundColor Yellow
    $continue = Read-Host "Continue anyway? (y/N)"
    if ($continue -ne "y" -and $continue -ne "Y") {
        exit 1
    }
}

# Function to check if command exists
function Test-CommandExists {
    param($command)
    try {
        Get-Command $command -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

# Function to install Python package if missing
function Install-PythonPackage {
    param($package)
    try {
        python -c "import $package" 2>$null
        Write-Host "✅ $package already installed" -ForegroundColor Green
    } catch {
        Write-Host "📦 Installing $package..." -ForegroundColor Yellow
        pip install $package
    }
}

Write-Host "`n🔍 Checking system requirements..." -ForegroundColor Yellow

# Check Docker
if (Test-CommandExists "docker") {
    $dockerVersion = docker --version
    Write-Host "✅ Docker found: $dockerVersion" -ForegroundColor Green
    
    # Check if Docker is running
    try {
        docker ps | Out-Null
        Write-Host "✅ Docker daemon is running" -ForegroundColor Green
        $dockerRunning = $true
    } catch {
        Write-Host "⚠️  Docker found but not running" -ForegroundColor Yellow
        Write-Host "Please start Docker Desktop and run this script again" -ForegroundColor Cyan
        $dockerRunning = $false
    }
} else {
    Write-Host "❌ Docker not found" -ForegroundColor Red
    Write-Host "Download Docker Desktop from: https://www.docker.com/products/docker-desktop" -ForegroundColor Cyan
    $dockerRunning = $false
}

# Check Docker Compose
if (Test-CommandExists "docker-compose") {
    $dockerComposeVersion = docker-compose --version
    Write-Host "✅ Docker Compose found: $dockerComposeVersion" -ForegroundColor Green
} elseif ($dockerRunning) {
    Write-Host "⚠️  Docker Compose not found, but Docker includes compose" -ForegroundColor Yellow
}

# Check Python
if (Test-CommandExists "python") {
    $pythonVersion = python --version
    Write-Host "✅ Python found: $pythonVersion" -ForegroundColor Green
} else {
    Write-Host "❌ Python not found. Please install Python 3.9+" -ForegroundColor Red
    Write-Host "Download from: https://www.python.org/downloads/" -ForegroundColor Cyan
    exit 1
}

# Check pip
if (Test-CommandExists "pip") {
    Write-Host "✅ pip is available" -ForegroundColor Green
} else {
    Write-Host "❌ pip not found" -ForegroundColor Red
    exit 1
}

Write-Host "`n📂 Setting up project structure..." -ForegroundColor Yellow

# Create necessary directories
$directories = @(
    "data",
    "logs", 
    "model_store",
    "temp"
)

foreach ($dir in $directories) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "📁 Created directory: $dir" -ForegroundColor Blue
    } else {
        Write-Host "📁 Directory exists: $dir" -ForegroundColor Gray
    }
}

Write-Host "`n📋 Installation Options:" -ForegroundColor Cyan
Write-Host "1. 🚀 Complete Enterprise Setup (Docker + All Services)" -ForegroundColor White
Write-Host "2. 🏃‍♂️ Quick Python Setup (Local development)" -ForegroundColor White  
Write-Host "3. 🐳 Docker Only (No local Python setup)" -ForegroundColor White
Write-Host "4. 📦 Dependencies Only (Install packages)" -ForegroundColor White
Write-Host "5. 🧹 Clean & Reset (Remove all containers/data)" -ForegroundColor White

$choice = Read-Host "`nSelect option (1-5)"

switch ($choice) {
    "1" {
        Write-Host "`n🚀 COMPLETE ENTERPRISE SETUP" -ForegroundColor Green
        Write-Host "This will set up the full big data pipeline with:" -ForegroundColor Yellow
        Write-Host "• Kafka streaming" -ForegroundColor Cyan  
        Write-Host "• Spark processing" -ForegroundColor Cyan
        Write-Host "• Redis feature store" -ForegroundColor Cyan
        Write-Host "• Prometheus monitoring" -ForegroundColor Cyan
        Write-Host "• Grafana dashboards" -ForegroundColor Cyan
        Write-Host "• Model registry" -ForegroundColor Cyan
        
        if (-not $dockerRunning) {
            Write-Host "❌ Docker is required but not running" -ForegroundColor Red
            exit 1
        }
        
        # Install Python dependencies
        Write-Host "`n📦 Installing Python dependencies..." -ForegroundColor Yellow
        try {
            python -m pip install --upgrade pip
            pip install -r requirements.txt
            Write-Host "✅ Python dependencies installed" -ForegroundColor Green
        } catch {
            Write-Host "⚠️  Some dependencies might have failed. Continuing..." -ForegroundColor Yellow
        }
        
        # Generate dataset if needed
        Write-Host "`n📊 Setting up dataset..." -ForegroundColor Yellow
        if (-not (Test-Path "data\creditcard_sample.csv")) {
            python setup_dataset.py
        }
        Write-Host "✅ Dataset ready" -ForegroundColor Green
        
        # Pull Docker images first
        Write-Host "`n🐳 Pulling Docker images..." -ForegroundColor Yellow
        $images = @(
            "confluentinc/cp-zookeeper:7.4.0",
            "confluentinc/cp-kafka:7.4.0", 
            "confluentinc/cp-schema-registry:7.4.0",
            "redis:7-alpine",
            "prom/prometheus:v2.47.0",
            "grafana/grafana:10.1.0",
            "bitnami/spark:3.5.0"
        )
        
        foreach ($image in $images) {
            Write-Host "Pulling $image..." -ForegroundColor Cyan
            docker pull $image 2>$null
        }
        
        # Build application images
        Write-Host "`n🔨 Building application images..." -ForegroundColor Yellow
        docker-compose build
        
        # Start infrastructure first
        Write-Host "`n🚀 Starting infrastructure services..." -ForegroundColor Yellow
        docker-compose up -d zookeeper kafka redis prometheus grafana schema-registry
        
        # Wait for Kafka
        Write-Host "⏳ Waiting for Kafka to initialize..." -ForegroundColor Cyan
        Start-Sleep 45
        
        # Create Kafka topics
        Write-Host "📝 Creating Kafka topics..." -ForegroundColor Yellow
        $topics = @("credit-card-transactions", "fraud-alerts", "model-predictions")
        foreach ($topic in $topics) {
            docker exec kafka kafka-topics --create --topic $topic --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1 --if-not-exists 2>$null
        }
        
        # Start all services
        Write-Host "`n🌟 Starting all services..." -ForegroundColor Yellow
        docker-compose up -d
        
        Write-Host "`n✅ ENTERPRISE SETUP COMPLETE!" -ForegroundColor Green
        Write-Host "🎉 All services are starting up..." -ForegroundColor Yellow
        
        # Service URLs
        Write-Host "`n🌐 SERVICE URLS:" -ForegroundColor Cyan
        Write-Host "• Grafana Dashboards: http://localhost:3000 (admin/admin)" -ForegroundColor White
        Write-Host "• Prometheus Metrics: http://localhost:9090" -ForegroundColor White  
        Write-Host "• Fraud Detection API: http://localhost:5000" -ForegroundColor White
        Write-Host "• Feature Store API: http://localhost:5001" -ForegroundColor White
        Write-Host "• Model Registry API: http://localhost:5002" -ForegroundColor White
        
        Write-Host "`n📊 MONITORING:" -ForegroundColor Cyan
        Write-Host "• Kafka metrics: http://localhost:9308/metrics" -ForegroundColor White
        Write-Host "• Redis metrics: http://localhost:9121/metrics" -ForegroundColor White
        
        Write-Host "`n🔧 MANAGEMENT:" -ForegroundColor Cyan
        Write-Host "• View logs: docker-compose logs -f [service]" -ForegroundColor White
        Write-Host "• Stop all: docker-compose down" -ForegroundColor White
        Write-Host "• Restart: docker-compose restart [service]" -ForegroundColor White
        
        # Wait for services and test
        Write-Host "`n⏳ Waiting for services to fully start..." -ForegroundColor Yellow
        Start-Sleep 30
        
        Write-Host "🧪 Testing API endpoint..." -ForegroundColor Yellow
        try {
            $response = Invoke-RestMethod -Uri "http://localhost:5000/health" -Method GET -TimeoutSec 10
            Write-Host "✅ API is responding! Status: $($response.status)" -ForegroundColor Green
        } catch {
            Write-Host "⚠️  API not ready yet - may need a few more minutes" -ForegroundColor Yellow
        }
    }
    
    "2" {
        Write-Host "`n🏃‍♂️ QUICK PYTHON SETUP" -ForegroundColor Green
        
        # Install dependencies
        Write-Host "📦 Installing Python dependencies..." -ForegroundColor Yellow
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        
        # Setup dataset
        Write-Host "📊 Setting up dataset..." -ForegroundColor Yellow
        python setup_dataset.py
        
        # Train model if needed
        if (-not (Test-Path "what i have\rf_model.joblib")) {
            Write-Host "🤖 Training model..." -ForegroundColor Yellow
            python "what i have\02_baseline.py"
        }
        
        Write-Host "`n✅ QUICK SETUP COMPLETE!" -ForegroundColor Green
        Write-Host "🚀 Start the API with: python 'what i have\api.py'" -ForegroundColor Cyan
        Write-Host "🧪 Test with: python 'what i have\test_api.py'" -ForegroundColor Cyan
    }
    
    "3" {
        Write-Host "`n🐳 DOCKER-ONLY SETUP" -ForegroundColor Green
        
        if (-not $dockerRunning) {
            Write-Host "❌ Docker is required but not running" -ForegroundColor Red
            exit 1
        }
        
        Write-Host "🔨 Building and starting Docker services..." -ForegroundColor Yellow
        docker-compose up -d --build
        
        Write-Host "✅ Docker services started!" -ForegroundColor Green
        Write-Host "🌐 Services available at localhost ports" -ForegroundColor Cyan
    }
    
    "4" {
        Write-Host "`n📦 INSTALLING DEPENDENCIES ONLY" -ForegroundColor Green
        
        python -m pip install --upgrade pip
        pip install -r requirements.txt
        
        Write-Host "✅ Dependencies installed!" -ForegroundColor Green
    }
    
    "5" {
        Write-Host "`n🧹 CLEANING UP" -ForegroundColor Yellow
        
        Write-Host "Stopping all containers..." -ForegroundColor Cyan
        docker-compose down -v --remove-orphans 2>$null
        
        Write-Host "Removing Docker images..." -ForegroundColor Cyan
        docker system prune -f 2>$null
        
        Write-Host "Clearing data directories..." -ForegroundColor Cyan
        if (Test-Path "data") { Remove-Item -Recurse -Force "data\*" -ErrorAction SilentlyContinue }
        if (Test-Path "logs") { Remove-Item -Recurse -Force "logs\*" -ErrorAction SilentlyContinue }
        
        Write-Host "✅ Cleanup complete!" -ForegroundColor Green
    }
    
    default {
        Write-Host "❌ Invalid choice" -ForegroundColor Red
        exit 1
    }
}

Write-Host "`n" + "="*50 -ForegroundColor Green
Write-Host "🎉 Setup completed successfully!" -ForegroundColor Green  
Write-Host "📚 Check README.md for detailed usage instructions" -ForegroundColor Yellow
Write-Host "🐛 Report issues at: https://github.com/your-repo/issues" -ForegroundColor Yellow
Write-Host "="*50 -ForegroundColor Green