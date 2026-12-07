@echo off
setlocal
title MiniGPT - trenink jazykoveho modelu
cd /d "%~dp0"
rem Python prostredi zije mimo tuhle slozku, jednou na pocitac a uzivatele
set "VENV=%LOCALAPPDATA%\MiniGPT-trenink\venv"
set "PYTHONDONTWRITEBYTECODE=1"

if not exist "%VENV%\hotovo.txt" (
    call :priprava
    if errorlevel 1 goto :konec
)

"%VENV%\Scripts\python.exe" src\trenuj.py
if errorlevel 1 goto :konec

echo.
choice /c AN /m "Chces s modelem zkusit psat vlastni zacatek textu"
if errorlevel 2 goto :konec
"%VENV%\Scripts\python.exe" src\generuj.py --posledni

:konec
echo.
pause
exit /b


:priprava
echo Prvni spusteni na tomhle pocitaci: instaluji Python knihovny (PyTorch).
echo Stahuje se asi 200 MB, trva to par minut. Priste se to preskoci.
echo.
call :najdi_python
if not defined PY (
    echo CHYBA: Nenasel jsem Python 3.11 az 3.14.
    echo Nainstaluj ho z https://www.python.org/downloads/ nebo prikazem
    echo     winget install Python.Python.3.13
    echo a spust START.bat znovu.
    exit /b 1
)
echo Pouzivam Python: %PY%
if exist "%VENV%" rmdir /s /q "%VENV%"
%PY% -m venv "%VENV%"
if errorlevel 1 (
    echo CHYBA: Nepodarilo se vytvorit prostredi v %VENV%
    exit /b 1
)
"%VENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r src\pozadavky.txt
if errorlevel 1 (
    echo.
    echo CHYBA: Instalace knihoven selhala. Je pocitac pripojeny k internetu?
    exit /b 1
)
echo ok> "%VENV%\hotovo.txt"
echo.
echo Instalace hotova.
echo.
exit /b 0


:najdi_python
set "PY="
python -c "import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)" >nul 2>nul
if not errorlevel 1 (
    set "PY=python"
    exit /b 0
)
for %%V in (3.13 3.14 3.12 3.11) do (
    if not defined PY (
        py -%%V -c "pass" >nul 2>nul && set "PY=py -%%V"
    )
)
exit /b 0
