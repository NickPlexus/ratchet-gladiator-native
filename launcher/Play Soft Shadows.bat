@echo off
rem Same as Play.bat, with soft shadow edges (blurred shadow attenuation, Direct3D 12 path).
set "DL_SOFT_SHADOWS=1"
call "%~dp0Play.bat"
