@echo off
title AI-Gaussian (3DGS + SDF)
cd /d G:\ai-gaussian
echo Starting AI-Gaussian on http://127.0.0.1:8790 ...
start "" "http://127.0.0.1:8790"
node server.mjs
pause
