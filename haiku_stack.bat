@echo off
rem Haiku 4.5 correction-stack paired test (~$10). Safe to rerun anytime: RESUMES.
rem Live view in another terminal: dashboard.bat --status runs\haiku_stack_status.json
cd /d "%~dp0"
python run_haiku_stack.py %*
pause
