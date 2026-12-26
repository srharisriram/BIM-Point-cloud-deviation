@echo off
REM Helper script for Windows to run project stages cleanly.
REM Usage: run.bat [setup | process | train | app | test | lint]

if "%1"=="" goto help
if "%1"=="setup" goto setup
if "%1"=="process" goto process
if "%1"=="train" goto train
if "%1"=="app" goto app
if "%1"=="test" goto test
if "%1"=="lint" goto lint
goto help

:setup
echo [SETUP] Creating virtual environment and installing dependencies...
python -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
goto end

:process
echo [PROCESS] Running preprocessing, registration, deviation, and feature pipelines...
call venv\Scripts\activate
python -m src.preprocessing
python -m src.registration
python -m src.deviation
python -m src.features
goto end

:train
echo [TRAIN] Training and evaluating ML models...
call venv\Scripts\activate
python -m src.train
python -m src.evaluate
goto end

:app
echo [APP] Launching Streamlit web application...
call venv\Scripts\activate
streamlit run app/app.py
goto end

:test
echo [TEST] Running pytest test suite...
call venv\Scripts\activate
pytest -v tests/
goto end

:lint
echo [LINT] Running ruff code quality checks...
call venv\Scripts\activate
ruff check src/ app/ tests/
goto end

:help
echo Usage: run.bat [setup ^| process ^| train ^| app ^| test ^| lint]

:end
