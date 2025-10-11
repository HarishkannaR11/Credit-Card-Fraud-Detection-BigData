# Credit Card Fraud Detection - Windows Setup and Run Script
# Run this script in PowerShell to set up and run the project

Write-Host "🎯 Credit Card Fraud Detection - Windows Setup" -ForegroundColor Cyan
Write-Host "=" * 50 -ForegroundColor Cyan

# Function to check if a command exists
function Test-Command($cmdname) {
    return [bool](Get-Command -Name $cmdname -ErrorAction SilentlyContinue)
}

# Function to wait for user input
function Wait-ForUser($message) {
    Write-Host $message -ForegroundColor Yellow
    Read-Host "Press Enter to continue"
}

# Check prerequisites
Write-Host "🔍 Checking prerequisites..." -ForegroundColor Green

$pythonOk = Test-Command python
$pipOk = Test-Command pip
$dockerOk = Test-Command docker

Write-Host "Python: $(if($pythonOk) {'✅'} else {'❌'})" -ForegroundColor $(if($pythonOk) {'Green'} else {'Red'})
Write-Host "Pip: $(if($pipOk) {'✅'} else {'❌'})" -ForegroundColor $(if($pipOk) {'Green'} else {'Red'})
Write-Host "Docker: $(if($dockerOk) {'✅'} else {'❌'})" -ForegroundColor $(if($dockerOk) {'Green'} else {'Red'})

if (-not $pythonOk) {
    Write-Host "❌ Python not found. Please install Python 3.8+ from https://python.org" -ForegroundColor Red
    exit 1
}

# Show available options
Write-Host "`n🚀 Choose how to run the project:" -ForegroundColor Cyan
Write-Host "1. Quick Start (Python only) - Fastest" -ForegroundColor White
Write-Host "2. Docker Setup (Full system) - Production-like" -ForegroundColor White  
Write-Host "3. Kafka Streaming (Real-time) - Most advanced" -ForegroundColor White
Write-Host "4. Setup Dataset Only" -ForegroundColor White
Write-Host "5. Just install dependencies" -ForegroundColor White

$choice = Read-Host "`nEnter your choice (1-5)"

switch ($choice) {
    "1" {
        Write-Host "`n🏃‍♂️ OPTION 1: Quick Start Setup" -ForegroundColor Green
        
        # Install dependencies
        Write-Host "📦 Installing Python dependencies..." -ForegroundColor Yellow
        pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) {
            Write-Host "❌ Failed to install dependencies" -ForegroundColor Red
            exit 1
        }
        
        # Setup dataset
        Write-Host "`n📊 Setting up dataset..." -ForegroundColor Yellow
        if (Test-Path "creditcard.csv") {
            Write-Host "✅ Found creditcard.csv - using real data" -ForegroundColor Green
            python setup_dataset.py
        } else {
            Write-Host "⚠️ No creditcard.csv found - generating synthetic data" -ForegroundColor Yellow
            python setup_dataset.py --synthetic
        }
        
        # Train model
        Write-Host "`n🤖 Training machine learning model..." -ForegroundColor Yellow
        python "what i have\02_baseline.py"
        
        # Start API in background
        Write-Host "`n🚀 Starting API server..." -ForegroundColor Yellow
        Write-Host "API will start at http://localhost:5000" -ForegroundColor Cyan
        
        # Create batch file to start API
        @"
@echo off
echo Starting Fraud Detection API...
python "what i have\api.py"
pause
"@ | Out-File -FilePath "start_api.bat" -Encoding ASCII
        
        Start-Process -FilePath "start_api.bat"
        
        # Wait a bit then test
        Start-Sleep -Seconds 5
        Write-Host "`n🧪 Testing the API..." -ForegroundColor Yellow
        python "what i have\test_api.py"
        
        Write-Host "`n✅ Quick start complete!" -ForegroundColor Green
        Write-Host "🌐 API running at: http://localhost:5000" -ForegroundColor Cyan
        Write-Host "📊 Check health: http://localhost:5000/health" -ForegroundColor Cyan
    }
    
    "2" {
        Write-Host "`n🐳 OPTION 2: Docker Setup" -ForegroundColor Green
        
        if (-not $dockerOk) {
            Write-Host "❌ Docker not found. Please install Docker Desktop first." -ForegroundColor Red
            Write-Host "Download from: https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe" -ForegroundColor Yellow
            exit 1
        }
        
        # Check if Docker is running
        try {
            docker ps | Out-Null
            Write-Host "✅ Docker is running" -ForegroundColor Green
        }
        catch {
            Write-Host "❌ Docker is not running. Please start Docker Desktop." -ForegroundColor Red
            exit 1
        }
        
        Write-Host "📦 Building and starting Docker containers..." -ForegroundColor Yellow
        docker-compose up -d
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "`n✅ Docker setup complete!" -ForegroundColor Green
            Write-Host "🌐 Services available at:" -ForegroundColor Cyan
            Write-Host "  • API: http://localhost:5000" -ForegroundColor White
            Write-Host "  • Grafana: http://localhost:3000" -ForegroundColor White
            Write-Host "  • Prometheus: http://localhost:9090" -ForegroundColor White
            
            Write-Host "`n📊 Check status:" -ForegroundColor Yellow
            docker-compose ps
        } else {
            Write-Host "❌ Docker setup failed" -ForegroundColor Red
        }
    }
    
    "3" {
        Write-Host "`n🌊 OPTION 3: Kafka Streaming Setup" -ForegroundColor Green
        
        # Install dependencies first
        Write-Host "📦 Installing dependencies..." -ForegroundColor Yellow
        pip install -r requirements.txt
        
        # Setup dataset
        if (-not (Test-Path "train_processed.csv")) {
            Write-Host "📊 Setting up dataset..." -ForegroundColor Yellow
            python setup_dataset.py --synthetic
        }
        
        # Train model if needed
        if (-not (Test-Path "what i have\rf_model.joblib")) {
            Write-Host "🤖 Training model..." -ForegroundColor Yellow
            python "what i have\02_baseline.py"
        }
        
        # Start Kafka infrastructure with Docker
        if ($dockerOk) {
            Write-Host "🚀 Starting Kafka infrastructure..." -ForegroundColor Yellow
            docker-compose up -d zookeeper kafka
            
            Write-Host "⏳ Waiting for Kafka to initialize (30 seconds)..." -ForegroundColor Yellow
            Start-Sleep -Seconds 30
            
            # Create Kafka topics
            Write-Host "📝 Creating Kafka topics..." -ForegroundColor Yellow
            docker-compose exec kafka kafka-topics.sh --create --topic transactions --bootstrap-server localhost:9092 --partitions 3 --replication-factor 1 --if-not-exists
            docker-compose exec kafka kafka-topics.sh --create --topic fraud-alerts --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1 --if-not-exists
        }
        
        # Start API
        Write-Host "🚀 Starting API server..." -ForegroundColor Yellow
        Start-Process powershell -ArgumentList "-Command", "python 'what i have\api.py'"
        
        # Wait a bit for API to start
        Start-Sleep -Seconds 5
        
        # Start producer and consumer
        Write-Host "🌊 Starting Kafka producer..." -ForegroundColor Yellow
        Start-Process powershell -ArgumentList "-Command", "python streaming\kafka_producer.py --tps 5 --fraud-rate 0.03"
        
        Write-Host "🔍 Starting fraud detection consumer..." -ForegroundColor Yellow
        Start-Process powershell -ArgumentList "-Command", "python streaming\kafka_consumer.py --api-endpoint http://localhost:5000"
        
        Write-Host "`n✅ Kafka streaming setup complete!" -ForegroundColor Green
        Write-Host "📊 Multiple PowerShell windows opened for:" -ForegroundColor Cyan
        Write-Host "  • API Server" -ForegroundColor White
        Write-Host "  • Transaction Producer" -ForegroundColor White
        Write-Host "  • Fraud Consumer" -ForegroundColor White
        
        Wait-ForUser "Press Enter to start alert monitor..."
        python streaming\kafka_consumer.py --mode monitor
    }
    
    "4" {
        Write-Host "`n📊 OPTION 4: Dataset Setup Only" -ForegroundColor Green
        
        # Install basic dependencies for dataset setup
        pip install pandas numpy scikit-learn
        
        if (Test-Path "creditcard.csv") {
            Write-Host "✅ Found creditcard.csv - processing real data" -ForegroundColor Green
            python setup_dataset.py
        } else {
            Write-Host "📥 Download creditcard.csv from:" -ForegroundColor Yellow
            Write-Host "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud" -ForegroundColor Cyan
            
            $usesynthetic = Read-Host "Generate synthetic data instead? (y/n)"
            if ($usesynthetic -eq "y" -or $usesynthetic -eq "Y") {
                python setup_dataset.py --synthetic
            }
        }
        
        Write-Host "`n✅ Dataset setup complete!" -ForegroundColor Green
    }
    
    "5" {
        Write-Host "`n📦 OPTION 5: Install Dependencies Only" -ForegroundColor Green
        
        Write-Host "Installing Python packages..." -ForegroundColor Yellow
        pip install -r requirements.txt
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✅ Dependencies installed successfully!" -ForegroundColor Green
        } else {
            Write-Host "❌ Failed to install some dependencies" -ForegroundColor Red
        }
    }
    
    default {
        Write-Host "❌ Invalid choice. Please run the script again." -ForegroundColor Red
        exit 1
    }
}

Write-Host "`n🎉 Setup completed!" -ForegroundColor Green
Write-Host "`n📋 What you can do next:" -ForegroundColor Cyan
Write-Host "• Check API health: Invoke-RestMethod http://localhost:5000/health" -ForegroundColor White
Write-Host "• View logs: docker-compose logs -f" -ForegroundColor White
Write-Host "• Stop services: docker-compose down" -ForegroundColor White
Write-Host "• Run tests: python 'what i have\test_api.py'" -ForegroundColor White

Write-Host "`n📚 Documentation:" -ForegroundColor Cyan  
Write-Host "• README.md - Full documentation" -ForegroundColor White
Write-Host "• QUICKSTART.md - Quick reference guide" -ForegroundColor White

Wait-ForUser "Press Enter to exit..."