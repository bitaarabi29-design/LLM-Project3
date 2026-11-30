@echo off
rem Starts the dashboard and the live assistant with the Python of the app's virtual environment (.venv).
rem Double-click this file, or run it from a terminal. Close the window (or press Ctrl+C) to stop it.
rem The API key is read from the QBC13_API_KEY environment variable; without it, only answers kept in cache\llm.sqlite are given.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment .venv ...
    py -3.13 -m venv .venv 2>nul || py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo Python 3.11 or newer is needed: https://www.python.org/downloads/
        pause
        exit /b 1
    )
)
set "PY=.venv\Scripts\python.exe"

"%PY%" -c "import streamlit, plotly, pandas, pyarrow, sklearn, scipy, openai, langgraph, langgraph.checkpoint.sqlite" >nul 2>&1
if errorlevel 1 (
    echo Installing requirements.txt ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo pip failed. Check the internet connection and try again.
        pause
        exit /b 1
    )
)

echo Starting the dashboard with %PY%
echo The browser opens by itself; if not, go to http://localhost:8501
echo For tracing, start Phoenix first in another window:  phoenix-env\Scripts\python -m phoenix.server.main serve
echo.
"%PY%" -m streamlit run app.py
pause
