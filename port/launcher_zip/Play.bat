@echo off
setlocal DisableDelayedExpansion
rem Ratchet: Gladiator PC: starts the game with the disc image chosen by Setup.bat (gladiator.cfg).
rem 60 Hz, quality picked by the GPU (MSAA, anisotropy, scale; set DL_MSAA / DL_ANISO / DL_RENDER_SCALE to force), borderless window. Saves: %APPDATA%\Gladiator\saves. Log: dl-play.log, errors: dl-play.err.
cd /d "%~dp0" || exit /b 1
rem The disc path in gladiator.cfg is UTF-8.
chcp 65001 >nul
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
rem First start of this version: the list of shaders to prepare in the background, so entering a planet does not freeze.
if not exist "%APPDATA%\Gladiator\pipelines\list-20261229" (
    if not exist "%APPDATA%\Gladiator\pipelines" mkdir "%APPDATA%\Gladiator\pipelines"
    copy /y "%~dp0pipelines.txt" "%APPDATA%\Gladiator\pipelines\keys.txt" >nul && type nul > "%APPDATA%\Gladiator\pipelines\list-20261229"
)
set "COLD_HOOKS=%CD%\gladiator_60hz_hooks.txt"
set "DL_HZ="
if not defined DL_USER_SETTINGS set "DL_USER_SETTINGS=1"
set "DL_HD_ASYNC=0"
set "DL_AUDIO_ADAPT=0"
set "DL_REPROJECT=0"
set "DL_FPS="
if not defined DL_DBG_MENU set "DL_DBG_MENU=1"
set "DL_POKE_LEVEL=21"
set "DL_POKE=1f02cc=01,3b6784=00,3b6785=00,3b6786=80,3b6787=3f,3b6790=00,3b6791=00,3b6792=80,3b6793=3f,3b6798=00,3b6799=00,3b679a=00,3b679b=00,3b67a4=00,3b67a5=00,3b67a6=00,3b67a7=40,3b67a8=00,3b67a9=00,3b67aa=00,3b67ab=00,3b67b8=00,3b67b9=00,3b67ba=80,3b67bb=3f,3b67c0=00,3b67c1=00,3b67c2=00,3b67c3=00,3b67cc=00,3b67cd=00,3b67ce=00,3b67cf=40"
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
