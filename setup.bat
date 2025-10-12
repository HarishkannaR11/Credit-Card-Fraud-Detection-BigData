@echo off
REM Quick Setup Script for Fraud Detection System
echo ========================================
echo   FRAUD DETECTION SYSTEM SETUP
echo ========================================

echo.
echo [1] Checking Prerequisites...

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python not found! Please install Python 3.9+
    echo    Download: https://python.org/downloads/
    pause
    exit /b 1
) else (
    echo ✅ Python found
)

REM Check Docker
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Docker not found! Please install Docker Desktop
    echo    Download: https://docker.com/products/docker-desktop/
    pause
    exit /b 1
) else (
    echo ✅ Docker found
)

echo.
echo [2] Choose your running option:
echo.
echo [1] 🏃‍♂️ Quick Local API (2 min)
echo [2] 🐳 Full Docker System (5 min) 
echo [3] 🔧 Development Mode (10 min)
echo.
set /p choice="Enter your choice (1-3): "

if "%choice%"=="1" goto local_setup
if "%choice%"=="2" goto docker_setup  
if "%choice%"=="3" goto dev_setup
echo Invalid choice! Please run again.
pause
exit /b 1

:local_setup
echo.
echo ========================================
echo    STARTING LOCAL API SETUP
echo ========================================

echo [3] Setting up virtual environment...
if not exist .venv (
    python -m venv .venv
)
call .venv\Scripts\activate

echo [4] Installing dependencies...
pip install -r requirements.txt --quiet

echo [5] Starting API server...
cd "what i have"
echo.
echo ✅ API will start at http://localhost:5000
echo    Press Ctrl+C to stop
echo.
python api.py
goto end

:docker_setup
echo.
echo ========================================
echo   STARTING FULL DOCKER SYSTEM
echo ========================================

echo [3] Starting Docker services...
docker-compose up -d --build

echo.
echo [4] Waiting for services to start (30 seconds)...
timeout /t 30 /nobreak >nul

echo [5] Checking service status...
docker-compose ps

echo.
echo ✅ SYSTEM READY! Access your services:
echo.
echo   🔗 Fraud Detection API: http://localhost:5000
echo   📊 Grafana Dashboard:   http://localhost:3000 (admin/admin)
echo   📈 Prometheus Metrics:  http://localhost:9090
echo   🏪 Feature Store:       http://localhost:5001
echo   📦 Model Registry:      http://localhost:5002
echo.
echo Press any key to test the API...
pause >nul

echo Testing API...
curl http://localhost:5000/health
echo.
echo ✅ Setup complete! Check HOW_TO_RUN.md for more details.
goto end

:dev_setup
echo.
echo ========================================
echo   STARTING DEVELOPMENT MODE
echo ========================================

echo [3] Setting up development environment...
if exist .venv rmdir /s /q .venv
python -m venv .venv
call .venv\Scripts\activate

echo [4] Installing all dependencies...
pip install -r requirements.txt

echo [5] Development environment ready!
echo.
echo ✅ Virtual environment activated
echo    Run individual components as needed:
echo.
echo    API Server:     cd "what i have" ^& python api.py
echo    Train Model:    cd "what i have" ^& python 02_baseline.py
echo    Test API:       python "what i have\test_api.py"
echo.
echo Press any key to continue...
pause >nul
goto end

:end
echo.
echo ========================================
echo      SETUP COMPLETE! 🎉
echo ========================================
echo.
echo For detailed instructions, check:
echo   📖 HOW_TO_RUN.md
echo   📋 README.md
echo.
pause