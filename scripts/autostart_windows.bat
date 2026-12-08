@echo off
setlocal

for %%I in ("%~dp0..") do set "PROJECT_DIR=%%~fI"
set "PYTHON=%PROJECT_DIR%\.venv311\Scripts\python.exe"
set "PYTHONW=%PROJECT_DIR%\.venv311\Scripts\pythonw.exe"

if /i "%~1"=="install" goto :run
if /i "%~1"=="uninstall" goto :run
echo Usage: %~nx0 install^|uninstall
exit /b 2

:run
if not exist "%PROJECT_DIR%\main.py" (
    echo INNOVA main.py was not found at "%PROJECT_DIR%\main.py".
    exit /b 1
)
if not exist "%PYTHON%" (
    echo The project virtual environment is missing "%PYTHON%".
    echo Create it with: py -3.11 -m venv "%PROJECT_DIR%\.venv311"
    echo Then install dependencies with: "%PYTHON%" -m pip install -r "%PROJECT_DIR%\requirements.txt"
    exit /b 1
)
if not exist "%PYTHONW%" (
    echo The project virtual environment is missing "%PYTHONW%".
    echo Repair the environment or install Python 3.11 and recreate .venv311.
    exit /b 1
)
"%PYTHON%" -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>nul
if errorlevel 1 (
    echo The desktop startup shortcut requires Python 3.11 through 3.14.
    echo Recreate the environment with: py -3.11 -m venv "%PROJECT_DIR%\.venv311"
    exit /b 1
)
if not defined APPDATA (
    echo The Windows roaming AppData folder could not be located.
    exit /b 1
)

set "INNOVA_ACTION=%~1"
set "INNOVA_PROJECT_DIR=%PROJECT_DIR%"
set "INNOVA_TARGET=%PYTHONW%"
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $project=[IO.Path]::GetFullPath($env:INNOVA_PROJECT_DIR); $target=[IO.Path]::GetFullPath($env:INNOVA_TARGET); $legacy=[IO.Path]::GetFullPath((Join-Path $project '.venv\Scripts\pythonw.exe')); $entry=Join-Path $project 'main.py'; $arguments=[char]34 + $entry + [char]34 + ' --gui'; $startup=Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Startup'; $path=Join-Path $startup 'INNOVA.lnk'; $shell=New-Object -ComObject WScript.Shell; if (Test-Path -LiteralPath $path) { $existing=$shell.CreateShortcut($path); $existingTarget=[IO.Path]::GetFullPath($existing.TargetPath); if (($existingTarget -ine $target -and $existingTarget -ine $legacy) -or $existing.Arguments -cne $arguments -or [IO.Path]::GetFullPath($existing.WorkingDirectory) -ine $project) { [Console]::Error.WriteLine('An unrelated or modified INNOVA.lnk exists; it was not changed.'); exit 1 }; if ($env:INNOVA_ACTION -eq 'uninstall') { Remove-Item -LiteralPath $path; Write-Output 'INNOVA autostart removed.'; exit 0 }; if ($existingTarget -ieq $target) { Write-Output 'INNOVA autostart is already installed.'; exit 0 }; $existing.TargetPath=$target; $existing.Save(); Write-Output 'INNOVA autostart updated to the supported Python environment.'; exit 0 }; if ($env:INNOVA_ACTION -eq 'uninstall') { Write-Output 'INNOVA autostart is not installed.'; exit 0 }; New-Item -ItemType Directory -Force -Path $startup | Out-Null; $shortcut=$shell.CreateShortcut($path); $shortcut.TargetPath=$target; $shortcut.Arguments=$arguments; $shortcut.WorkingDirectory=$project; $shortcut.Description='Start INNOVA using this project virtual environment.'; $shortcut.Save(); Write-Output 'INNOVA autostart installed.'"
if errorlevel 1 (
    echo Autostart operation failed. Existing unrelated shortcuts are left unchanged.
    exit /b 1
)
exit /b 0
