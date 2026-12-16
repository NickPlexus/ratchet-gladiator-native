@echo off
setlocal DisableDelayedExpansion
set "GAME=%~dp0"
set "STATE=%APPDATA%\Gladiator"
if not exist "%GAME%install-verification.txt" (echo Installation is incomplete. & pause & exit /b 3)
if not exist "%STATE%" mkdir "%STATE%"
cd /d "%STATE%" || exit /b 1
copy /y "%GAME%stubs.txt" "%STATE%\stubs.txt" >nul || exit /b 1
set "DL_GAME_ISO=%GAME%Gladiator.iso"
if exist "%GAME%Gladiator_RU.iso" set "DL_GAME_ISO=%GAME%Gladiator_RU.iso"
if not exist "%DL_GAME_ISO%" (echo Disc image not found. & pause & exit /b 2)
set "COLD_HOOKS=%GAME%gladiator_60hz_hooks.txt"
set "DL_HZ="
set "DL_POKE_LEVEL=21"
set "DL_POKE=1f02cc=01,3b6784=00,3b6785=00,3b6786=80,3b6787=3f,3b6790=00,3b6791=00,3b6792=80,3b6793=3f,3b6798=00,3b6799=00,3b679a=00,3b679b=00,3b67a4=00,3b67a5=00,3b67a6=00,3b67a7=40,3b67a8=00,3b67a9=00,3b67aa=00,3b67ab=00,3b67b8=00,3b67b9=00,3b67ba=80,3b67bb=3f,3b67c0=00,3b67c1=00,3b67c2=00,3b67c3=00,3b67cc=00,3b67cd=00,3b67ce=00,3b67cf=40"
if not defined DL_HW_UNDER_ORDER set "DL_HW_UNDER_ORDER=1"
if not defined DL_GPU_PREPARE set "DL_GPU_PREPARE=1"
if not defined DL_HW_RESOLVE_SNAPSHOT set "DL_HW_RESOLVE_SNAPSHOT=1"
if not defined DL_PRESENT_LATENCY set "DL_PRESENT_LATENCY=3"
if not defined DL_GS_PACKED_READBACK set "DL_GS_PACKED_READBACK=1"
if not defined DL_PCSX2_HD_DIR if exist "%GAME%replacements\." set "DL_PCSX2_HD_DIR=%GAME%replacements"
if not defined DL_BORDERLESS set "DL_BORDERLESS=1"
if not defined DL_DISPLAY_GAIN set "DL_DISPLAY_GAIN=1.20"
"%GAME%dl-play.exe" "%DL_GAME_ISO%" %* 2> dl-play.err
set "DL_EXIT=%errorlevel%"
if not "%DL_EXIT%"=="76" goto finished
if "%DL_GPU%"=="0" goto finished
set "DL_GPU_ARCHIVE=gpu-failures\%RANDOM%-%RANDOM%"
mkdir "%DL_GPU_ARCHIVE%" 2>nul
if exist "dl-play.err" copy /y "dl-play.err" "%DL_GPU_ARCHIVE%\dl-play.err" >nul
if exist "dl-play.log" copy /y "dl-play.log" "%DL_GPU_ARCHIVE%\dl-play.log" >nul
set "DL_GPU=0"
set "DL_PLAY_LOG=dl-play-software.log"
"%GAME%dl-play.exe" "%DL_GAME_ISO%" %* 2> dl-play-software.err
set "DL_EXIT=%errorlevel%"
:finished
if not "%DL_EXIT%"=="0" pause
exit /b %DL_EXIT%
