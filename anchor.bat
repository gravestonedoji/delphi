@echo off
rem Synthetic prediction-market anchoring test (~$1.50). Safe to rerun: RESUMES.
rem Live view in another terminal: dashboard.bat --status runs\anchor_status.json
cd /d "%~dp0"
python run_anchor.py %*
pause
