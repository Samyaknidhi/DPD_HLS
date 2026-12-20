@echo off
rem ===========================================================================
rem  Builds dpd_hil.exe: the C test bench (tb_dpd.cpp) with every dpd_top call
rem  sent to the FPGA (board/host/hil_link.cpp), C model alongside as reference.
rem  Needs MinGW g++ and the Vivado HLS headers (ap_fixed.h).
rem  -msse2 -mfpmath=sse: true IEEE single precision, like the FPGA float cores
rem  (x87 would keep extra precision and make the C reference differ).
rem ===========================================================================
setlocal
set SRC=%~dp0..\..
set HLSINC=C:\Xilinx\Vivado\2017.4\include
set OUT=%~dp0dpd_hil.exe

g++ -O2 -msse2 -mfpmath=sse -static -I"%SRC%" -I"%HLSINC%" ^
    -DDPD_HIL -DDPD_ORTHO=1 -DEST_DOUBLE=0 ^
    "%SRC%\tb_dpd.cpp" "%SRC%\rf_models.cpp" "%~dp0hil_link.cpp" ^
    "%SRC%\dpd_top.cpp" "%SRC%\qam_mapper.cpp" "%SRC%\pulse_shape.cpp" ^
    "%SRC%\dpd_forward.cpp" "%SRC%\duc.cpp" "%SRC%\ddc.cpp" ^
    "%SRC%\dpd_estimate.cpp" "%SRC%\solver_ls.cpp" ^
    -o "%OUT%"
if errorlevel 1 (echo BUILD FAILED & exit /b 1)
echo built %OUT%
