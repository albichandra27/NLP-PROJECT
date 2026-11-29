@echo off
setlocal
if "%NUMBA_CACHE_DIR%"=="" set "NUMBA_CACHE_DIR=%TEMP%\numba_cache"
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo Virtual environment belum tersedia. Jalankan run_windows.bat terlebih dahulu.
  pause
  goto end
)
call .venv\Scripts\activate.bat
for /f "delims=" %%V in ('python --version 2^>^&1') do echo Menjalankan dashboard dengan %%V...
python -m streamlit run app.py
if errorlevel 1 (
  echo Dashboard gagal dijalankan. Periksa pesan error di atas.
  pause
)
:end
endlocal
