@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=py -3.13"
if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set PYTHON="%LocalAppData%\Programs\Python\Python313\python.exe"
if exist ".venv\Scripts\python.exe" set PYTHON=".venv\Scripts\python.exe"
if defined VIRTUAL_ENV set PYTHON="%VIRTUAL_ENV%\Scripts\python.exe"
set "OMP_NUM_THREADS=2"
set "OPENBLAS_NUM_THREADS=1"
set "LOKY_MAX_CPU_COUNT=2"
set "PYTHONHASHSEED=42"
if exist "%USERPROFILE%\.cache\huggingface\hub\models--openai--whisper-tiny\refs\main" set "HF_HUB_OFFLINE=1"
echo TurnSense is starting. Open http://127.0.0.1:8095 when startup completes.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 90; $i++) { try { $r=Invoke-RestMethod -Uri http://127.0.0.1:8095/api/health -TimeoutSec 1; if ($r) { Start-Process 'http://127.0.0.1:8095'; break } } catch { }; Start-Sleep -Seconds 1 }"
%PYTHON% -m uvicorn turnsense.server.app:app --host 127.0.0.1 --port 8095
if errorlevel 1 pause
