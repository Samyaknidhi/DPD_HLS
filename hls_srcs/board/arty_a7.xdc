## Arty A7-100T / A7-35T (xc7a100tcsg324-1 / xc7a35ticsg324-1L) -- DPD hardware-in-the-loop
set_property -dict { PACKAGE_PIN E3   IOSTANDARD LVCMOS33 } [get_ports clk]
create_clock -name sys_clk -period 10.000 [get_ports clk]

set_property -dict { PACKAGE_PIN D9   IOSTANDARD LVCMOS33 } [get_ports btn_rst]   ;# BTN0

## USB-UART (FTDI): uart_txd_in = PC -> FPGA, uart_rxd_out = FPGA -> PC
set_property -dict { PACKAGE_PIN A9   IOSTANDARD LVCMOS33 } [get_ports uart_rx]
set_property -dict { PACKAGE_PIN D10  IOSTANDARD LVCMOS33 } [get_ports uart_tx]

set_property -dict { PACKAGE_PIN H5   IOSTANDARD LVCMOS33 } [get_ports {led[0]}]   ;# LD4
set_property -dict { PACKAGE_PIN J5   IOSTANDARD LVCMOS33 } [get_ports {led[1]}]   ;# LD5
set_property -dict { PACKAGE_PIN T9   IOSTANDARD LVCMOS33 } [get_ports {led[2]}]   ;# LD6
set_property -dict { PACKAGE_PIN T10  IOSTANDARD LVCMOS33 } [get_ports {led[3]}]   ;# LD7

set_false_path -from [get_ports {btn_rst uart_rx}]
set_false_path -to   [get_ports {uart_tx led[*]}]

set_property CFGBVS VCCO        [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
