@echo off
title LFM3-1.7B-GraphicAI (ASCII ^<^-^> vec3)
cd /d G:\ai-model-test
echo Starting LFM3-1.7B-GraphicAI ASCII chat server on http://127.0.0.1:8789 ...
"G:\ai-gpu-lab\venv-rocm\Scripts\python.exe" "G:\ai-model-test\graphic_ai_server.py" --port 8789
pause
