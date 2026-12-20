# =============================================================================
#  Vivado HLS 2017.4 script for the DPD system.
#  Run from any folder (paths are taken from this script's location):
#
#     vivado_hls -f hls_srcs/run_hls.tcl
#
#  Options (environment variables, all optional):
#     DPD_SOLVER   ls (default) | mde           coefficient solver
#     DPD_ORTHO    1  (default) | 0             orthogonal / power-series basis
#     EST_DOUBLE   0  (default) | 1             float / double estimator
#     DPD_PART     default xc7a100tcsg324-1     (Arty A7-100T)
#                  xc7a35ticsg324-1L            (Arty A7-35T)
#                  xc7z010clg225-1              (Zynq-7010)
#     DPD_COSIM_ITER 1 (default)  adaptation iterations simulated in cosim
#     DPD_BOARD    0 (default) | 1             board build for board/ (csynth only)
#     DPD_HLS_MODE all (default)  csynth + csim
#                  csim | csynth  only that step
#                  cosim          csynth + C/RTL co-simulation (xsim, Verilog)
#                  impl           csynth + Vivado synthesis/place/route (export_design)
#                  full           csynth + csim + cosim + impl
#
#  Example (Windows cmd):
#     set DPD_SOLVER=mde
#     vivado_hls -f hls_srcs/run_hls.tcl
#
#  Each configuration gets its own project, e.g. hls_srcs/build/ls_ortho_float_xc7a100t
#  (C simulation outputs: <project>/solution1/csim/build,
#   co-simulation report:  <project>/solution1/sim/report/dpd_top_cosim.rpt,
#   post-route reports:    <project>/solution1/impl/report/verilog/,
#   Vivado project:        <project>/solution1/impl/verilog/)
# =============================================================================
proc env_or {name default} {
    if { [info exists ::env($name)] && $::env($name) ne "" } { return $::env($name) }
    return $default
}
set mode   [env_or DPD_HLS_MODE all]
set solver [env_or DPD_SOLVER   ls]
set ortho  [env_or DPD_ORTHO    1]
set dbl    [env_or EST_DOUBLE   0]
set part   [env_or DPD_PART     xc7a100tcsg324-1]

# absolute path of the source folder (this script's folder)
set src [file dirname [file normalize [info script]]]
set cflags "-I$src -DDPD_ORTHO=$ortho -DEST_DOUBLE=$dbl"
if { $solver eq "mde" } { append cflags " -DSOLVER_MDE" }
# DPD_BOARD=1: board build for hardware-in-the-loop (board/), synthesis only
set board  [env_or DPD_BOARD 0]
if { $board } { append cflags " -DDPD_BOARD"; set mode csynth }

set basis  [expr {$ortho ? "ortho" : "power"}]
set prec   [expr {$dbl ? "double" : "float"}]
regexp {^(xc7[az][0-9]+t?)} $part -> devshort
set cfg "${solver}_${basis}_${prec}_${devshort}"
# cosim / impl get their own project folders so they can run next to each other
if { $mode in {cosim impl} } { append cfg "_$mode" }
if { $board } { append cfg "_board" }
# co-simulation is slow (~1k cycles/s, the estimator takes ~7M cycles per update):
# by default the RTL testbench runs frame 0 + 1 adaptation iteration
set cosim_iter [env_or DPD_COSIM_ITER 1]
puts "=== configuration: $cfg (part $part, cflags $cflags)"

file mkdir $src/build
cd $src/build
open_project -reset $cfg
set_top dpd_top

add_files $src/dpd_top.cpp        -cflags $cflags
add_files $src/qam_mapper.cpp     -cflags $cflags
add_files $src/pulse_shape.cpp    -cflags $cflags
add_files $src/dpd_forward.cpp    -cflags $cflags
add_files $src/duc.cpp            -cflags $cflags
add_files $src/ddc.cpp            -cflags $cflags
add_files $src/dpd_estimate.cpp   -cflags $cflags
add_files $src/solver_${solver}.cpp -cflags $cflags
add_files $src/dpd_params.h
add_files $src/dpd_estimate.h
add_files $src/dpd_tables.h
add_files -tb $src/tb_dpd.cpp     -cflags $cflags
add_files -tb $src/rf_models.cpp  -cflags $cflags
add_files -tb $src/rf_models.h

open_solution -reset solution1
set_part $part -tool vivado
create_clock -period 10 -name default

# synthesis first: in 2017.4, running csim_design before csynth_design in the
# same session can break the synthesis front end ("line marker directive" errors)
if { $mode ne "csim" } {
    csynth_design
}
if { $mode in {all csim full} } {
    csim_design -clean
}
if { $mode in {cosim full} } {
    # runs the generated RTL in xsim against the same C testbench (PASS/FAIL from tb)
    cosim_design -tool xsim -rtl verilog -argv "$cosim_iter"
}
if { $mode in {impl full} } {
    # Vivado synthesis + place & route on the target part: real timing / utilisation
    export_design -flow impl -rtl verilog -format ip_catalog
}
exit
