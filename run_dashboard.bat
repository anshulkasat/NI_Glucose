@echo off
REM Navigate to the repo root (relative to this script's location)
cd /d "%~dp0"
REM Upload firmware\serial_monitor.ino to the ESP32 first, then run the dashboard.
REM Make sure Python and Streamlit are installed: pip install -r requirements.txt
python -m streamlit run frontend\realtime_dashboard.py
pause

