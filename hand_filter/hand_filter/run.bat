@echo off
cd /d "%~dp0"
if not exist .venv (
    echo Membuat virtual environment...
    python -m venv .venv || (echo Python belum terpasang / tidak ada di PATH & pause & exit /b 1)
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt || (echo Gagal install paket & pause & exit /b 1)
) else (
    call .venv\Scripts\activate.bat
)
python main.py %*
pause
