@echo off
setlocal

set "PROJECT_DIR=%~dp0"
set "PYTHON=%PROJECT_DIR%.venv311\Scripts\python.exe"
set "INNOVA_URL=http://127.0.0.1:8765/"
set "BROWSER=%~1"
if not defined BROWSER set "BROWSER=default"

pushd "%PROJECT_DIR%" >nul
if errorlevel 1 (
    echo Could not access the INNOVA project folder.
    exit /b 1
)
call :run
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%

:run
if /i "%BROWSER%"=="default" goto :check_environment
if /i "%BROWSER%"=="chrome" goto :resolve_chrome
if /i "%BROWSER%"=="edge" goto :resolve_edge
if /i "%BROWSER%"=="brave" goto :resolve_brave
echo Unknown browser "%BROWSER%". Use default, chrome, edge, or brave.
exit /b 2

:resolve_chrome
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "BROWSER_EXE=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if defined BROWSER_EXE goto :check_environment
if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "BROWSER_EXE=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if defined BROWSER_EXE goto :check_environment
if exist "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe" set "BROWSER_EXE=%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
if defined BROWSER_EXE goto :check_environment
goto :browser_missing

:resolve_edge
if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" set "BROWSER_EXE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
if defined BROWSER_EXE goto :check_environment
if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" set "BROWSER_EXE=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
if defined BROWSER_EXE goto :check_environment
if exist "%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe" set "BROWSER_EXE=%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"
if defined BROWSER_EXE goto :check_environment
goto :browser_missing

:resolve_brave
if exist "%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe" set "BROWSER_EXE=%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe"
if defined BROWSER_EXE goto :check_environment
if exist "%ProgramFiles(x86)%\BraveSoftware\Brave-Browser\Application\brave.exe" set "BROWSER_EXE=%ProgramFiles(x86)%\BraveSoftware\Brave-Browser\Application\brave.exe"
if defined BROWSER_EXE goto :check_environment
if exist "%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe" set "BROWSER_EXE=%LOCALAPPDATA%\BraveSoftware\Brave-Browser\Application\brave.exe"
if defined BROWSER_EXE goto :check_environment
goto :browser_missing

:browser_missing
echo The requested browser "%BROWSER%" was not found in the standard install locations.
exit /b 3

:check_environment
if not exist "%PYTHON%" (
    echo INNOVA's Python 3.11 environment was not found.
    echo Create it with: py -3.11 -m venv "%PROJECT_DIR%.venv311"
    echo Install dependencies with: "%PYTHON%" -m pip install -r "%PROJECT_DIR%requirements.txt"
    exit /b 1
)

"%PYTHON%" -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)" >nul 2>nul
if errorlevel 1 (
    echo INNOVA's browser launcher requires Python 3.11 through 3.14.
    echo Recreate the environment with: py -3.11 -m venv "%PROJECT_DIR%.venv311"
    exit /b 1
)

"%PYTHON%" -c "import ui.web_server; from core.agent import Agent" >nul 2>nul
if errorlevel 1 (
    echo INNOVA's browser dependencies are missing or could not be imported.
    echo Install them with: "%PYTHON%" -m pip install -r "%PROJECT_DIR%requirements.txt"
    exit /b 1
)

call :probe_innova
if not errorlevel 1 goto :open_browser

echo Starting INNOVA's local browser server...
start "INNOVA browser server" /min "%PYTHON%" "%PROJECT_DIR%main.py" --web

powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $url='http://127.0.0.1:8765/api/health'; for ($i=0; $i -lt 60; $i++) { try { $health=Invoke-RestMethod -Uri $url -TimeoutSec 1; if ($health.service -eq 'INNOVA' -and $health.status -eq 'ok') { exit 0 } } catch {}; Start-Sleep -Milliseconds 500 }; exit 1"
if errorlevel 1 (
    echo INNOVA did not become healthy at http://127.0.0.1:8765/ within 30 seconds.
    echo Check the INNOVA server window. Port 8765 may already be in use.
    exit /b 1
)

:open_browser
echo INNOVA is ready at %INNOVA_URL%
if /i "%BROWSER%"=="default" (
    start "" "%INNOVA_URL%"
) else (
    start "" "%BROWSER_EXE%" "%INNOVA_URL%"
)
if errorlevel 1 (
    echo The server is running, but Windows could not open the requested browser.
    echo Open %INNOVA_URL% manually.
    exit /b 1
)
exit /b 0

:probe_innova
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $base='http://127.0.0.1:8765'; try { $health=Invoke-RestMethod -Uri ($base+'/api/health') -TimeoutSec 2; if ($health.service -eq 'INNOVA' -and $health.status -eq 'ok') { exit 0 } } catch {}; try { $status=Invoke-RestMethod -Uri ($base+'/api/status') -TimeoutSec 2; if ($status.PSObject.Properties.Name -contains 'configured' -and $status.PSObject.Properties.Name -contains 'voice_available') { exit 0 } } catch {}; exit 1" >nul 2>nul
exit /b %errorlevel%
