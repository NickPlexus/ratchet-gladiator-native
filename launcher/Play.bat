@echo off
setlocal
rem Ratchet: Gladiator PC: starts the game with the disc image chosen by Setup.bat (gladiator.cfg).
rem 60 Hz, MSAA x4, anisotropic x4, borderless window. Saves: %APPDATA%\Gladiator\saves. Log: dl-play.log, errors: dl-play.err.
cd /d "%~dp0" || exit /b 1
if not exist "gladiator.cfg" (
    echo First run Setup.bat to choose your Ratchet: Gladiator disc image.
    pause
    exit /b 2
)
for /f "usebackq tokens=1,* delims==" %%A in ("gladiator.cfg") do if /i "%%A"=="ISO" set "DL_GAME_ISO=%%B"
if not exist "%DL_GAME_ISO%" (
    echo The disc image "%DL_GAME_ISO%" is gone. Run Setup.bat again.
    pause
    exit /b 2
)
set "COLD_HOOKS=%CD%\gladiator_60hz_hooks.txt"
set "DL_HZ="
if not defined DL_MSAA set "DL_MSAA=4"
if not defined DL_ANISO set "DL_ANISO=4"
if not defined DL_HW_UNDER_ORDER set "DL_HW_UNDER_ORDER=1"
if not defined DL_GPU_PREPARE set "DL_GPU_PREPARE=1"
if not defined DL_HW_RESOLVE_SNAPSHOT set "DL_HW_RESOLVE_SNAPSHOT=1"
if not defined DL_PRESENT_LATENCY set "DL_PRESENT_LATENCY=3"
if not defined DL_GS_PACKED_READBACK set "DL_GS_PACKED_READBACK=1"
if not defined DL_PCSX2_HD_DIR if exist "%~dp0replacements\." set "DL_PCSX2_HD_DIR=%~dp0replacements"
if not defined DL_BORDERLESS set "DL_BORDERLESS=1"
if not defined DL_DISPLAY_GAIN set "DL_DISPLAY_GAIN=1.20"
"%~dp0dl-play.exe" "%DL_GAME_ISO%" 2> dl-play.err
set "DL_EXIT=%errorlevel%"
if not "%DL_EXIT%"=="0" pause
exit /b %DL_EXIT%
