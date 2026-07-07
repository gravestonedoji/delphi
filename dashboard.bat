@echo off
rem Live progress dashboard. Read-only; close anytime.
rem Default watches the showdown; pass --status runs\<tag>_status.json for others,
rem e.g.:  dashboard.bat --status runs\haiku_stack_status.json
cd /d "%~dp0"
python dashboard.py %*
pause
