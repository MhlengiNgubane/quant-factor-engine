@echo off
:MENU
cls
echo.
echo  ============================================================
echo    Quant Factor Investing and Portfolio Optimization Engine
echo  ============================================================
echo.
echo   [1]  Install dependencies
echo   [2]  Run full pipeline (all 4 strategies)
echo   [3]  Run - Max Sharpe
echo   [4]  Run - Risk Parity
echo   [5]  Run - Black-Litterman (with factor views)
echo   [6]  Run - Min Volatility
echo   [7]  Launch Streamlit Dashboard
echo   [8]  Run tests
echo   [0]  Exit
echo.
set /p CHOICE="  Enter option: "
if "%CHOICE%"=="1" pip install -r requirements.txt & pause & goto MENU
if "%CHOICE%"=="2" python pipeline.py & pause & goto MENU
if "%CHOICE%"=="3" python pipeline.py --method max_sharpe & pause & goto MENU
if "%CHOICE%"=="4" python pipeline.py --method risk_parity & pause & goto MENU
if "%CHOICE%"=="5" python pipeline.py --method black_litterman & pause & goto MENU
if "%CHOICE%"=="6" python pipeline.py --method min_vol & pause & goto MENU
if "%CHOICE%"=="7" streamlit run dashboard/app.py & goto MENU
if "%CHOICE%"=="8" pytest tests/ -v --tb=short & pause & goto MENU
if "%CHOICE%"=="0" exit
goto MENU
