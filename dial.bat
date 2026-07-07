@echo off
rem Reasoning-effort dial (a few $). Safe to rerun anytime: RESUMES.
rem First time: run "dial.bat --validate" to check the effort levels work.
rem Live view in another terminal: dashboard.bat --status runs\dial_status.json
cd /d "%~dp0"
python run_dial.py %*
pause
