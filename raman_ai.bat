@echo off
title RamanAI v1.2
setlocal

echo.
echo  RamanAI v1.2
echo  ============
echo.

cd /d "%~dp0"
set "VENV_PY=.venv\Scripts\python.exe"
set "PYTHON_CMD="

REM Verifier que Python est installe
python --version >nul 2>&1
if errorlevel 1 (
    py --version >nul 2>&1
    if errorlevel 1 (
        echo [ERREUR] Python n est pas installe ou pas dans le PATH
        echo [INFO] RamanAI requiert Python 3.10 ou plus recent
        echo [INFO] Telecharge Python sur https://www.python.org/downloads/
        echo [INFO] Lors de l installation, coche bien "Add Python to PATH"
        echo.
        pause
        exit /b 1
    )
)

py -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_CMD=py"
) else (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [ERREUR] La commande Python disponible est en version incompatible.
        echo [INFO] RamanAI requiert Python 3.10 ou plus recent.
        echo [INFO] Installe Python 3.10+ puis relance raman_ai.bat.
        echo.
        pause
        exit /b 1
    )
    set "PYTHON_CMD=python"
)

set "NEED_SETUP=0"

if not exist "%VENV_PY%" (
    set "NEED_SETUP=1"
)

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [INFO] L environnement Python existant utilise une version incompatible.
        echo [INFO] RamanAI requiert Python 3.10 ou plus recent.
        set "NEED_SETUP=1"
    )
)

if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import importlib.util; modules=('dash','dash_bootstrap_components','plotly','numpy','pandas','scipy','sklearn','torch'); raise SystemExit(0 if all(importlib.util.find_spec(m) for m in modules) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [INFO] L environnement Python existant est incomplet.
        set "NEED_SETUP=1"
    )
)

if "%NEED_SETUP%"=="1" (
    echo [INFO] Premiere utilisation detectee
    echo [INFO] Creation ou reinitialisation de l environnement Python...
    if exist ".venv" rmdir /s /q ".venv"
    %PYTHON_CMD% -m venv .venv
    call .venv\Scripts\activate.bat
    echo [INFO] Telechargement et installation des dependances ^(10-15 min^)...
    python -m pip install --upgrade pip setuptools wheel
    if errorlevel 1 goto install_error
    python -m pip install -e . --quiet --no-warn-script-location
    if errorlevel 1 goto install_error
    echo.
    echo [OK] Installation terminee, lancement de l application...
    echo.
) else (
    call .venv\Scripts\activate.bat
    echo [INFO] Environnement Python charge
    echo.
)

echo [INFO] Demarrage du serveur RamanAI...
echo [INFO] Dash va afficher un lien ci-dessous - clique dessus pour ouvrir l application
echo [INFO] Pour quitter, ferme cette fenetre
echo.
python src\ui\server.py

echo.
echo [ERREUR] L application s est arretee de facon inattendue. Lis les messages ci-dessus.
pause
exit /b 1

:install_error
echo.
echo [ERREUR] L installation des dependances a echoue.
echo [INFO] Verifie la connexion internet et relance raman_ai.bat.
pause
exit /b 1
