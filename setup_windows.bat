@echo off
echo ============================================================
echo  DRL-GA Cloud Framework - Windows Setup
echo ============================================================

REM Step 1: Check Python version
python --version 2>NUL
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.10+ from python.org
    pause
    exit /b 1
)

REM Step 2: Create virtual environment
echo.
echo [1/4] Creating virtual environment ...
python -m venv venv
call venv\Scripts\activate.bat

REM Step 3: Upgrade pip and install dependencies
echo.
echo [2/4] Installing dependencies (this may take 2-3 minutes) ...
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Step 4: Verify key imports
echo.
echo [3/4] Verifying installation ...
python -c "import gymnasium; import stable_baselines3; import torch; import deap; print('All packages OK')"

echo.
echo [4/4] Setup complete!
echo.
echo ============================================================
echo  HOW TO RUN
echo ============================================================
echo.
echo  Quick smoke-test (2-3 min):
echo    python main.py --quick
echo.
echo  Full research run (30-60 min):
echo    python main.py
echo.
echo  Skip GA pretraining (faster):
echo    python main.py --skip-pretrain
echo.
echo  Monitor training live:
echo    tensorboard --logdir logs
echo    (then open http://localhost:6006 in browser)
echo.
echo ============================================================
pause
