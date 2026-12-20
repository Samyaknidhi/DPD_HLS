# =============================================================================
#  Vivado 2017.4: hardware-in-the-loop bitstream for Basys3 or Arty A7
#
#  1) HLS board build of the DPD core (once per board family):
#       set DPD_BOARD=1
#       set DPD_PART=xc7a35tcpg236-1        (Basys3)   | xc7a100tcsg324-1 (Arty A7-100T)
#       vivado_hls -f hls_srcs/run_hls.tcl
#  2) this script:
#       vivado -mode batch -source hls_srcs/board/build_board.tcl -tclargs basys3
#       vivado -mode batch -source hls_srcs/board/build_board.tcl -tclargs arty100
#  (board logic simulation: board/sim/run_sim.bat)
#
#  Output: hls_srcs/build/board_<board>/  (Vivado project, open the .xpr in the GUI)
#          hls_srcs/build/board_<board>/dpd_hil_<board>.bit
#          hls_srcs/build/board_<board>/reports/
# =============================================================================
set board [lindex $argv 0]

set here [file dirname [file normalize [info script]]]
set top  [file dirname $here]
switch -- $board {
    basys3  { set part xc7a35tcpg236-1;  set hls ls_ortho_float_xc7a35t_board;  set xdc $here/basys3.xdc }
    arty100 { set part xc7a100tcsg324-1; set hls ls_ortho_float_xc7a100t_board; set xdc $here/arty_a7.xdc }
    arty35  { set part xc7a35ticsg324-1L; set hls ls_ortho_float_xc7a35t_board; set xdc $here/arty_a7.xdc }
    default { error "board must be basys3, arty100 or arty35" }
}
set rtl $top/build/$hls/solution1/syn/verilog
if { ![file exists $rtl/dpd_top.v] } { error "no HLS board build in $rtl (see step 1 above)" }

set out $top/build/board_$board
file delete -force $out
create_project dpd_hil_$board $out -part $part

import_files -norecurse [glob $rtl/*.v]
set dats [glob -nocomplain $rtl/*.dat]
if { [llength $dats] } { import_files -norecurse $dats }
foreach ipt [glob -nocomplain $rtl/*_ip.tcl] { source $ipt }
add_files -norecurse [glob $here/rtl/*.v]
add_files -fileset constrs_1 $xdc
set_property top board_top [current_fileset]

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if { [get_property PROGRESS [get_runs synth_1]] ne "100%" } { error "synthesis failed" }
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
if { [get_property PROGRESS [get_runs impl_1]] ne "100%" } { error "implementation failed" }

open_run impl_1
file mkdir $out/reports
report_utilization        -file $out/reports/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 2 -file $out/reports/utilization_hier.rpt
report_timing_summary     -file $out/reports/timing.rpt
report_power              -file $out/reports/power.rpt
file copy -force [glob $out/dpd_hil_$board.runs/impl_1/*.bit] $out/dpd_hil_$board.bit
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "=== bitstream: $out/dpd_hil_$board.bit   (WNS $wns ns)"
