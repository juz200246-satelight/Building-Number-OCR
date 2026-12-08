@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto failed_no_directory

echo ECE 253 combined pipeline - Stage 1: Zero-DCE low-light enhancement
echo.
if not exist "combined_stage1_lowlight.py" goto missing_files
rem ---- Zero-DCE: authors' code + checkpoint (git clone https://github.com/Li-Chongyi/Zero-DCE.git next to this file)
set "ZDCE=%~dp0Zero-DCE\Zero-DCE_code"
if not exist "%ZDCE%\model.py" goto missing_zdce
if not exist "%ZDCE%\snapshots\Epoch99.pth" goto missing_zdce

rem ---- locate the shared 253 folder (Google Drive for desktop)
set "ROOT=G:\My Drive\253"
if exist "%ROOT%\SVHN_all_artifacts\." goto root_ready
set "ROOT=%USERPROFILE%\UCSD\ECE253\253"
if exist "%ROOT%\SVHN_all_artifacts\." goto root_ready
echo The 253 folder was not found at "G:\My Drive\253" or "%ROOT%".
set "ROOT="
set /p "ROOT=Paste the full path of the 253 folder (the one containing SVHN_all_artifacts): "
if not defined ROOT goto failed
set "ROOT=%ROOT:"=%"
:root_ready
set "SVHN_IN=%ROOT%\SVHN_all_artifacts"
set "CAMPUS_IN=%ROOT%\iphone_picture\All_3_Artifacts"
if not exist "%CAMPUS_IN%\." if exist "%ROOT%\iphone_picture\All 3 Artifacts\." set "CAMPUS_IN=%ROOT%\iphone_picture\All 3 Artifacts"
set "SVHN_OUT=%ROOT%\combined\svhn\1_lowlight"
set "CAMPUS_OUT=%ROOT%\combined\campus\1_lowlight"
echo 253 folder : "%ROOT%"
echo.
rem ---- decide which sets to run: inputs present and outputs not yet written
set "ARGS="
if not exist "%SVHN_IN%\*_all_three.png" (
    echo SVHN  : SKIPPED - no *_all_three.png files directly in "%SVHN_IN%"
) else (
    echo SVHN  : will process or resume "%SVHN_IN%"
    set "ARGS=--svhn-in "%SVHN_IN%""
)
if not exist "%CAMPUS_IN%\*a.heic" (
    echo Campus: SKIPPED - no {number}a.HEIC files directly in "%CAMPUS_IN%"
) else (
    echo Campus: will process or resume "%CAMPUS_IN%"
    call set "ARGS=%%ARGS%% --campus-in "%CAMPUS_IN%""
)
echo.
if not defined ARGS ( echo Nothing to process. & goto failed )

rem ---- Python environment
if exist ".venv\Scripts\python.exe" goto check_packages
echo Creating a Python environment in this folder...
python -m venv ".venv"
if errorlevel 1 ( echo Python 3.10+ must be installed and on PATH. & goto failed )
:check_packages
set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" -c "import numpy, PIL, pillow_heif" >nul 2>nul
if not errorlevel 1 goto check_torch
echo Installing numpy, pillow, pillow-heif...
"%PYTHON%" -m pip install numpy pillow pillow-heif
if errorlevel 1 goto failed
:check_torch
"%PYTHON%" -c "import torch" >nul 2>nul
if not errorlevel 1 goto run
where.exe nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo Installing CPU PyTorch. This may take a few minutes...
    "%PYTHON%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
) else (
    echo NVIDIA GPU found. Installing CUDA PyTorch. This may take several minutes...
    "%PYTHON%" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
)
if errorlevel 1 goto failed

:run
"%PYTHON%" combined_stage1_lowlight.py %ARGS% --resume --out-root "%ROOT%\combined" --zerodce-code "%ZDCE%"
if errorlevel 1 goto failed
echo.
echo Done. Check the COUNT MATCH lines above (campus 61, SVHN 499) before telling Gaileng.
explorer.exe "%ROOT%\combined"
popd
pause
exit /b 0

:missing_zdce
echo Zero-DCE not found at "%ZDCE%". Run: git clone https://github.com/Li-Chongyi/Zero-DCE.git  (next to this file)
goto failed
:missing_files
echo combined_stage1_lowlight.py must sit next to this file.
:failed
echo.
echo Stage 1 stopped. Copy the error printed above if you need help.
popd
:failed_no_directory
pause
exit /b 1
