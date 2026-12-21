@echo off
cd /d "%~dp0"
py -3.9 drifttag.py
if errorlevel 1 pause
