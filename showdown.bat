@echo off
rem Multi-model showdown. Safe to rerun anytime: it RESUMES from checkpoints.
rem Edit showdown_models.txt to change the contenders.
cd /d "%~dp0"
python run_showdown.py --models showdown_models.txt %*
pause
