@echo off
setlocal DisableDelayedExpansion
rem Ratchet: Gladiator PC: starts the game with the disc image chosen by Setup.bat (gladiator.cfg).
rem 60 Hz, quality picked by the GPU (MSAA, anisotropy, scale; set DL_MSAA / DL_ANISO / DL_RENDER_SCALE to force), borderless window. Saves: %APPDATA%\Gladiator\saves. Log: dl-play.log, errors: dl-play.err.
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
if not defined DL_HW_UNDER_ORDER set "DL_HW_UNDER_ORDER=1"
if not defined DL_GPU_PREPARE set "DL_GPU_PREPARE=1"
if not defined DL_HW_RESOLVE_SNAPSHOT set "DL_HW_RESOLVE_SNAPSHOT=1"
if not defined DL_PRESENT_LATENCY set "DL_PRESENT_LATENCY=3"
if not defined DL_GS_PACKED_READBACK set "DL_GS_PACKED_READBACK=1"
if not defined DL_NATIVE_TIES set "DL_NATIVE_TIES=1"
if not defined DL_DRAW_MERGE set "DL_DRAW_MERGE=1"
if not defined DL_PASS_MERGE set "DL_PASS_MERGE=1"
if not defined DL_SHADOW_ROV_SCALE set "DL_SHADOW_ROV_SCALE=any"
if not defined DL_DRAW_EARLYZ set "DL_DRAW_EARLYZ=1"
if not defined DL_DRAW_DATE_MASK set "DL_DRAW_DATE_MASK=1"
if not defined DL_DRAW_FSCLASS set "DL_DRAW_FSCLASS=1"
if not defined DL_SHADOW_ROV_LITE set "DL_SHADOW_ROV_LITE=1"
if not defined DL_SHADER_CACHE set "DL_SHADER_CACHE=1"
if not defined DL_PCSX2_HD_DIR if exist "%~dp0replacements\." set "DL_PCSX2_HD_DIR=%~dp0replacements"
if not defined DL_DBG_MENU set "DL_DBG_MENU=1"
if not defined DL_BORDERLESS set "DL_BORDERLESS=1"
if not defined DL_DISPLAY_GAIN set "DL_DISPLAY_GAIN=1.20"
"%~dp0dl-play.exe" "%DL_GAME_ISO%" %* 2> dl-play.err
set "DL_EXIT=%errorlevel%"
if not "%DL_EXIT%"=="76" goto finished
if "%DL_GPU%"=="0" goto finished
rem Exit 76 is reserved for a signalled fatal GPU renderer failure, never normal Quit.
echo GPU rendering failed. Restarting once with software graphics.
echo The game will reopen at its menu. Resume from your usual save.
rem Archive only the failed attempt. Separate retry names preserve it even if copying fails.
set "DL_GPU_ARCHIVE=gpu-failures\%RANDOM%-%RANDOM%"
if exist "%DL_GPU_ARCHIVE%" goto archive_failed
mkdir "%DL_GPU_ARCHIVE%" 2>nul
if errorlevel 1 goto archive_failed
if exist "dl-play.err" copy /y "dl-play.err" "%DL_GPU_ARCHIVE%\dl-play.err" >nul
if errorlevel 1 goto archive_failed
if exist "dl-play.log" copy /y "dl-play.log" "%DL_GPU_ARCHIVE%\dl-play.log" >nul
if errorlevel 1 goto archive_failed
echo GPU failure logs saved in "%DL_GPU_ARCHIVE%".
goto software_retry
:archive_failed
echo Could not archive GPU logs. First attempt remains in dl-play.err and dl-play.log.
:software_retry
set "DL_GPU=0"
set "DL_PLAY_LOG=dl-play-software.log"
"%~dp0dl-play.exe" "%DL_GAME_ISO%" %* 2> dl-play-software.err
set "DL_EXIT=%errorlevel%"
:finished
if not "%DL_EXIT%"=="0" pause
exit /b %DL_EXIT%
