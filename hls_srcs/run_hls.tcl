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
#     DPD_HLS_MODE all (default) | csim | csynth
#
#  Example (Windows cmd):
#     set DPD_SOLVER=mde
#     vivado_hls -f hls_srcs/run_hls.tcl
#
#  Each configuration gets its own project, e.g. hls_srcs/build/ls_ortho_float_xc7a100t
#  (C simulation outputs: <project>/solution1/csim/build)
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

set basis  [expr {$ortho ? "ortho" : "power"}]
set prec   [expr {$dbl ? "double" : "float"}]
regexp {^(xc7[az][0-9]+t?)} $part -> devshort
set cfg "${solver}_${basis}_${prec}_${devshort}"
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
if { $mode ne "csynth" } {
    csim_design -clean
}
exit
