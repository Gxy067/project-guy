@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ===============================================================================
echo          ANIMAL DATASET COMPUTER VISION DATA PIPELINE (END-TO-END)
echo ===============================================================================
echo.

:: 1. Check Python
echo [1/5] Checking Python environment...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found in PATH! Please install Python 3.10+ and try again.
    pause
    exit /b 1
)
python --version
echo [SUCCESS] Python is ready.
echo.

:: 2. Check .env configuration
echo [2/5] Checking environment configuration (.env)...
if not exist .env (
    if exist .env.example (
        echo [INFO] .env file not found. Creating .env from .env.example...
        copy .env.example .env >nul
        echo [WARNING] Please make sure your Kaggle API key is configured in .env
    ) else (
        echo [WARNING] Neither .env nor .env.example found.
    )
) else (
    echo [SUCCESS] .env file found.
)
echo.

:: 3. Install Requirements
echo [3/5] Verifying and installing dependencies from requirements.txt...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install required packages!
    pause
    exit /b %errorlevel%
)
echo [SUCCESS] Dependencies are up to date.
echo.

:: 4. Run Pipeline Stages
echo ===============================================================================
echo                           EXECUTING DATA PIPELINE
echo ===============================================================================
echo.

:: Step 4.1: Data Collection
echo >>> [STEP 1/4] Running Data Collection (src/download_data.py)...
python src/download_data.py
if %errorlevel% neq 0 (
    echo [ERROR] Data Collection step failed!
    pause
    exit /b %errorlevel%
)
echo [SUCCESS] Data Collection completed.
echo.

:: Step 4.2: Exploratory Data Analysis
echo >>> [STEP 2/4] Running Exploratory Data Analysis (src/eda.py)...
python src/eda.py
if %errorlevel% neq 0 (
    echo [ERROR] Exploratory Data Analysis step failed!
    pause
    exit /b %errorlevel%
)
echo [SUCCESS] EDA completed and reports generated.
echo.

:: Step 4.3: Image Preprocessing
echo >>> [STEP 3/4] Running Image Preprocessing (src/preprocess.py)...
python src/preprocess.py
if %errorlevel% neq 0 (
    echo [ERROR] Image Preprocessing step failed!
    pause
    exit /b %errorlevel%
)
echo [SUCCESS] Preprocessing completed.
echo.

:: Step 4.4: Stratified Data Splitting
echo >>> [STEP 4/4] Running Stratified Data Splitting (src/split_data.py)...
python src/split_data.py
if %errorlevel% neq 0 (
    echo [ERROR] Data Splitting step failed!
    pause
    exit /b %errorlevel%
)
echo [SUCCESS] Data Splitting completed.
echo.

:: 5. Summary
echo ===============================================================================
echo                         PIPELINE EXECUTION SUMMARY
echo ===============================================================================
echo.
echo [+] All Pipeline Stages Completed Successfully!
echo.
echo Outputs and Reports Generated:
echo  - Raw Data:              data/raw/
echo  - Preprocessed Data:     data/processed/
echo  - Partitioned Splits:    data/splits/ (train, val, test)
echo  - Master Report:         reports/PROJECT_SUMMARY_REPORT.md
echo  - EDA Report:            reports/eda/eda_report.md
echo  - Preprocessing Report:  reports/preprocessing/preprocessing_report.md
echo  - Data Splitting Report: reports/data_splitting/data_splitting_report.md
echo.
echo ===============================================================================
echo.
pause
