@echo off
REM 强制使用 CPU 推理（适用于 Win 上没有 NVIDIA GPU 的场景，推理较慢约 20 秒/段）
call "%~dp0run.bat" --gpu ""
