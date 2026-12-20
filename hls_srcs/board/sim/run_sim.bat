@echo off
rem  Board logic simulation (bridge + RAMs + handshake) with the behavioural dpd_top stub.
rem  Run from anywhere; work files go to hls_srcs\build\board_sim.  Takes ~1 minute.
setlocal
set NoDefaultCurrentDirectoryInExePath=
set HERE=%~dp0
set WORK=%HERE%..\..\build\board_sim
if not exist "%WORK%" mkdir "%WORK%"
cd /d "%WORK%"
set XB=C:\Xilinx\Vivado\2017.4\bin
call %XB%\xvlog "%HERE%..\rtl\uart.v" "%HERE%..\rtl\dpram.v" "%HERE%..\rtl\hil_bridge.v" ^
     "%HERE%..\rtl\board_top.v" "%HERE%dpd_top_stub.v" "%HERE%tb_board.v" || exit /b 1
call %XB%\xelab -debug off tb_board -s tb_board_sim || exit /b 1
call %XB%\xsim tb_board_sim -R
