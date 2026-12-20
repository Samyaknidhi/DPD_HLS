# =============================================================================
#  Vivado 2017.4 project for the HLS-generated DPD RTL (synthesis + place & route)
#
#  Needed because export_design in HLS 2017.4 fails after 2021 ("bad lexical
#  cast" in IP packaging, Xilinx Y2K22 bug, AR 76960). This script takes the
#  Verilog that csynth_design produced and builds a normal Vivado project.
#
#  Usage (after csynth of a configuration, e.g. build/ls_ortho_float_xc7a100t):
#     vivado -mode batch -source hls_srcs/vivado_impl.tcl -tclargs ls_ortho_float_xc7a100t
#  optional 2nd argument: part (default xc7a100tcsg324-1), 3rd: clock period ns (10)
#
#  Result: build/vivado_<cfg>/dpd_<cfg>.xpr  (open it in the Vivado GUI)
#          build/vivado_<cfg>/reports/{utilization,timing,power}.rpt
#
#  The core is implemented out of context (no I/O pins: its BRAM/AXI-lite ports
#  are meant to be connected inside a larger design), which is the standard way
#  to report the resources and Fmax of an IP block.
# =============================================================================
set cfg    [lindex $argv 0]
set part   [expr {[llength $argv] > 1 ? [lindex $argv 1] : "xc7a100tcsg324-1"}]
set period [expr {[llength $argv] > 2 ? [lindex $argv 2] : 10.0}]

set src   [file dirname [file normalize [info script]]]
set rtl   $src/build/$cfg/solution1/syn/verilog
set out   $src/build/vivado_$cfg
regexp {^(xc7[az][0-9]+t)} $part -> dev
if { $part ne "xc7a100tcsg324-1" } { append out "_$dev" }
if { ![file exists $rtl/dpd_top.v] } { error "no RTL in $rtl: run csynth for $cfg first" }

file delete -force $out
create_project dpd_$cfg $out -part $part

# RTL (+ ROM init files), copied into the project so it is self-contained
import_files -norecurse [glob $rtl/*.v]
set dats [glob -nocomplain $rtl/*.dat]
if { [llength $dats] } { import_files -norecurse $dats }
set_property top dpd_top [current_fileset]

# floating-point cores used by the estimator (scripts written by HLS)
foreach ipt [glob $rtl/*_ip.tcl] { source $ipt }

# clock constraint
set xdc $out/dpd_clock.xdc
set f [open $xdc w]
puts $f "create_clock -name ap_clk -period $period \[get_ports ap_clk\]"
close $f
add_files -fileset constrs_1 $xdc

set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects [get_runs synth_1]

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if { [get_property PROGRESS [get_runs synth_1]] ne "100%" } { error "synthesis failed" }
launch_runs impl_1 -jobs 4
wait_on_run impl_1
if { [get_property PROGRESS [get_runs impl_1]] ne "100%" } { error "implementation failed" }

open_run impl_1
file mkdir $out/reports
report_utilization -hierarchical -hierarchical_depth 2 -file $out/reports/utilization_hier.rpt
report_utilization                          -file $out/reports/utilization.rpt
report_timing_summary -max_paths 10         -file $out/reports/timing.rpt
report_power                                -file $out/reports/power.rpt

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "=== $cfg on $part: post-route WNS = $wns ns at $period ns clock -> Fmax ~ [format %.1f [expr {1000.0 / ($period - $wns)}]] MHz"
