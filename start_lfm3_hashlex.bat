@echo off
title LFM3-1.7B-HashLex Chat Server
echo Starting LFM3-1.7B-HashLex browser chat at http://127.0.0.1:8787 ...
echo Press Ctrl+C in this window to stop the server.
echo.
"G:\ai-gpu-lab\venv-rocm\Scripts\python.exe" "G:\ai-model-test\lfm3_chat_server.py" --host 127.0.0.1 --port 8787 %*
if errorlevel 1 (
    echo.
    echo Server exited with an error.
    pause
)
