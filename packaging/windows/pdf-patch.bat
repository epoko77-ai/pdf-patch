@echo off
setlocal EnableExtensions
chcp 65001 >nul

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..\..") do set "REPO_ROOT=%%~fI"

REM 1. Bundled standalone executable next to this launcher
if exist "%SCRIPT_DIR%pdf-patch.exe" (
    set "RUN_MODE=exe"
    set "RUN_CMD=%SCRIPT_DIR%pdf-patch.exe"
    goto :run
)

REM 2. Source checkout virtual environment (.venv)
if exist "%REPO_ROOT%\.venv\Scripts\pdf-patch.exe" (
    set "RUN_MODE=exe"
    set "RUN_CMD=%REPO_ROOT%\.venv\Scripts\pdf-patch.exe"
    goto :run
)

if exist "%REPO_ROOT%\.venv\Scripts\python.exe" (
    "%REPO_ROOT%\.venv\Scripts\python.exe" -c "import pdf_patch" >nul 2>&1
    if not errorlevel 1 (
        set "RUN_MODE=py"
        set "RUN_CMD=%REPO_ROOT%\.venv\Scripts\python.exe"
        goto :run
    )
)

REM 3. Installed command on PATH or user .local\bin (pipx / uv tool)
where pdf-patch >nul 2>&1
if not errorlevel 1 (
    set "RUN_MODE=exe"
    set "RUN_CMD=pdf-patch"
    goto :run
)

if exist "%USERPROFILE%\.local\bin\pdf-patch.exe" (
    set "RUN_MODE=exe"
    set "RUN_CMD=%USERPROFILE%\.local\bin\pdf-patch.exe"
    goto :run
)

REM 4. Installed in py launcher or python on PATH
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -c "import pdf_patch" >nul 2>&1
    if not errorlevel 1 (
        set "RUN_MODE=py3"
        goto :run
    )
)

where python >nul 2>&1
if not errorlevel 1 (
    python -c "import pdf_patch" >nul 2>&1
    if not errorlevel 1 (
        set "RUN_MODE=py"
        set "RUN_CMD=python"
        goto :run
    )
)

echo [오류] pdf-patch를 찾을 수 없습니다.
echo.
echo 확인한 위치:
echo   - 이 폴더의 standalone 실행 파일 (pdf-patch.exe)
echo   - 저장소 가상환경 (.venv\Scripts\pdf-patch.exe, .venv\Scripts\python.exe)
echo   - PATH 및 %%USERPROFILE%%\.local\bin\pdf-patch.exe
echo.
echo 해결 방법:
echo   1) 설치 없이 쓰려면 GitHub Releases에서 Windows 실행 파일(.zip)을 내려받으세요.
echo   2) 소스에서 직접 설치하려면 저장소 폴더에서 아래 명령을 실행하세요:
echo        py -3.11 -m venv .venv
echo        .venv\Scripts\pip install .
echo.
pause
exit /b 1

:run
echo pdf-patch 로컬 UI를 시작합니다... (브라우저가 자동으로 열립니다)
echo 종료하려면 이 창을 닫거나 Ctrl+C를 누르세요.
echo.
if "%RUN_MODE%"=="exe" goto :run_exe
if "%RUN_MODE%"=="py3" goto :run_py3
goto :run_py

:run_exe
"%RUN_CMD%" ui %*
goto :after_run

:run_py3
py -3 -m pdf_patch.cli ui %*
goto :after_run

:run_py
"%RUN_CMD%" -m pdf_patch.cli ui %*

:after_run
set "EXIT_CODE=%ERRORLEVEL%"
if "%EXIT_CODE%"=="0" exit /b 0
echo.
echo [오류] pdf-patch가 비정상 종료되었습니다 (종료 코드: %EXIT_CODE%).
pause
exit /b %EXIT_CODE%
