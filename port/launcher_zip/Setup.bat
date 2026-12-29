@echo off
setlocal DisableDelayedExpansion
rem Ratchet: Gladiator PC: one-time setup. Runs setup.ps1 from this folder in this window; open it in Notepad to read it.
rem "-ExecutionPolicy Bypass" only lets this one script run, it changes no Windows setting.
chcp 65001 >nul
if not exist "%~dp0setup.ps1" goto unpack
if not exist "%~dp0dl-play.exe" goto unpack
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set "RESULT=%errorlevel%"
pause
exit /b %RESULT%
:unpack
echo Unpack the whole ZIP to a folder first, then run Setup.bat from that folder.
echo Сначала распакуй весь архив в папку, потом запусти Setup.bat из этой папки.
pause
exit /b 1
