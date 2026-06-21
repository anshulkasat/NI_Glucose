@echo off
cd /d "C:\Users\anshu\Downloads\EL_new\GlucoSense"
REM Upload serial_monitor\serial_monitor.ino to the ESP32 first, then run the dashboard.
C:\Users\anshu\AppData\Local\Programs\Python\Python313\python.exe -m streamlit run P3Sem2\Final\realtime_dashboard.py
pause
