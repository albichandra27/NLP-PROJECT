@echo off
setlocal
if "%NUMBA_CACHE_DIR%"=="" set "NUMBA_CACHE_DIR=%TEMP%\numba_cache"
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" (
  "%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
  if errorlevel 1 (
    echo Virtual environment lama tidak valid atau memakai Python ^< 3.10. Membuat ulang .venv...
    rmdir /s /q .venv
  )
)

if not exist "%VENV_PY%" (
  call :find_python
  if not defined PYTHON_CMD goto python_error
  for /f "delims=" %%V in ('%PYTHON_CMD% --version 2^>^&1') do echo Membuat .venv menggunakan %%V...
  %PYTHON_CMD% -m venv .venv
  if errorlevel 1 goto python_error
)

if not exist .venv\Scripts\activate.bat goto python_error
call .venv\Scripts\activate.bat
for /f "delims=" %%V in ('python --version 2^>^&1') do echo Environment aktif: %%V
python -m pip install --upgrade pip
if errorlevel 1 goto install_error
python -m pip install -r requirements.txt
if errorlevel 1 goto install_error
python scripts\run_pipeline.py
if errorlevel 1 goto pipeline_error
python -m streamlit run app.py
if errorlevel 1 goto dashboard_error
goto end

:find_python
set "PYTHON_CMD="
if defined PYTHON_BIN (
  call :try_python %PYTHON_BIN%
  if defined PYTHON_CMD exit /b 0
)
for %%V in (3.15 3.14 3.13 3.12 3.11 3.10) do (
  call :try_python py -%%V
  if defined PYTHON_CMD exit /b 0
)
call :try_python py -3
if defined PYTHON_CMD exit /b 0
call :try_python python
if defined PYTHON_CMD exit /b 0
call :try_python python3
exit /b 0

:try_python
%* -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "PYTHON_CMD=%*"
exit /b 0

:python_error
echo Python ^>= 3.10 tidak ditemukan ^(disarankan Python 3.11 - 3.14^).
echo Instal Python dari python.org atau aktifkan Python Launcher ^(py^) / PATH, atau set PYTHON_BIN.
pause
goto end
:install_error
echo Instalasi dependensi gagal. Periksa koneksi internet dan pesan error di atas.
pause
goto end
:pipeline_error
echo Pipeline gagal. Baca pesan error di atas dan bagian Troubleshooting pada README.md.
pause
goto end
:dashboard_error
echo Dashboard gagal dijalankan. Coba python -m streamlit run app.py dari virtual environment.
pause
:end
endlocal
