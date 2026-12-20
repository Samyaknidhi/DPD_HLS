# Hardware-in-the-loop test (Basys3 / Arty A7)

The FPGA runs the complete digital DPD system (`dpd_top`): QAM mapper, RRC pulse shaping, the predistorter, the DUC/DDC and the ILA estimator with the LS solver. The PC runs the parts the board does not have: the DAC, PA, coupler and ADC models (the same `rf_models.cpp` used in C simulation) and the ACPR / NMSE / EVM measurement. The two exchange data over the board's USB-UART.

```
 PC: dpd_hil.exe (= tb_dpd.cpp built with -DDPD_HIL)          FPGA: board_top
   random 16-QAM bytes ─────────────── 'W' sel 0 ──────────►  tx_bytes RAM ┐
   'S' mode=TX_DPD ─────────────────────────────────────────►  dpd_top ◄────┘
   DAC/PA/ADC models ◄──────────────── 'R' sel 1 (32 KB) ───  dac_out RAM
   adc words ──────────────────────── 'W' sel 2 (32 KB) ───►  adc_in RAM
   'S' mode=ADAPT ──────────────────────────────────────────►  dpd_top (DDC + ILA + solver)
   metrics, comparison with C model ◄── 'R' sel 3/4 ────────  coefficients, status
```

For every call, `dpd_hil.exe` also runs the C model of `dpd_top` on the same inputs and reports how far the FPGA results are from it:
- the DAC frames should be bit-exact;
- the float estimator may differ only in the last bits.

The board also reports how many clock cycles each call took, measured in hardware.

## Files

| File | Purpose |
|---|---|
| `rtl/board_top.v` | `dpd_top` (HLS board build), 5 dual-port RAMs, reset and LEDs |
| `rtl/hil_bridge.v` | UART command interpreter (protocol below) |
| `rtl/uart.v` | 8N1 UART, 1 Mbaud at 100 MHz |
| `rtl/dpram.v` | true dual-port block RAM |
| `sim/tb_board.v`, `sim/dpd_top_stub.v`, `sim/run_sim.bat` | board logic simulation through the UART: ping, RAM read-back, RESET / TX / ADAPT runs |
| `basys3.xdc`, `arty_a7.xdc` | pins (clock, reset button, USB-UART, 4 LEDs) |
| `build_board.tcl` | Vivado project and bitstream |
| `host/hil_link.cpp` | PC side: Win32 serial port, C model alongside, comparison |
| `host/build_host.bat` | builds `host/dpd_hil.exe` with MinGW g++ |
| `paper_figures.py` | paper-sized figures from a run folder |
| `results/` | results of the Basys3 run: log, figures, LaTeX table, Vivado and co-simulation reports, bitstream |

## Steps (Basys3)

All commands are run from the folder that contains `hls_srcs`, in a Windows `cmd`.

1. **HLS board build of the core.** This is `dpd_top` with plain start/done and memory ports and no waveform monitors. It takes about 7 minutes.
   ```
   set DPD_BOARD=1
   set DPD_PART=xc7a35tcpg236-1
   C:\Xilinx\Vivado\2017.4\bin\vivado_hls -f hls_srcs\run_hls.tcl
   ```
2. **Optional: simulation of the board logic** (UART bridge, RAMs, start/done handshake). It uses a behavioural stand-in for `dpd_top`, `sim/dpd_top_stub.v`. The real `dpd_top` RTL is checked by the HLS C/RTL co-simulation. The full core cannot be simulated at board level in any useful time, because the floating-point models run at only a few cycles per second. This step takes about 1 minute and should print `*** BOARD SIMULATION PASSED ***`.
   ```
   hls_srcs\board\sim\run_sim.bat
   ```
   The simulator's compile step needs the environment variable `NoDefaultCurrentDirectoryInExePath` to be unset. `run_sim.bat` clears it itself.
3. **Bitstream.** This takes about 20–30 minutes. The result is `hls_srcs\build\board_basys3\dpd_hil_basys3.bit`. You can open the `.xpr` in the same folder in the Vivado GUI.
   ```
   cd hls_srcs\build
   C:\Xilinx\Vivado\2017.4\bin\vivado -mode batch -source ..\board\build_board.tcl -tclargs basys3
   ```
4. **Program the board.** Use Vivado Hardware Manager: Open Target → Auto Connect → Program Device, and select the `.bit` file. Then check the LEDs:
   - LD0 blinks (heartbeat);
   - LD3 is on (core idle).

   Pressing the centre button (btnC) resets the design.
5. **Find the COM port.** In Device Manager → Ports, the Basys3 appears as "USB Serial Port (COMx)". If there are two, use the higher-numbered one.
6. **Build and run the host program.**
   ```
   hls_srcs\board\host\build_host.bat
   mkdir hil_run & cd hil_run
   set DPD_COM=COM4
   ..\hls_srcs\board\host\dpd_hil.exe 6
   ```
   In Git Bash instead of `cmd`:
   ```
   mkdir -p hil_run && cd hil_run
   DPD_COM=COM4 ../hls_srcs/board/host/dpd_hil.exe 6
   ```
   For the paper figures, run `python ../hls_srcs/board/paper_figures.py .`. The figures go to `paper/`.
   The argument is the number of adaptation iterations (default 6). The whole run takes about 5–10 seconds. It writes the same files as C simulation (`convergence.txt`, `frame_*.txt`, `pa_if_*.txt`, `syms_*.txt`, `dpd_coeffs.txt`, `config.txt`). Running `python ..\hls_srcs\plot_results.py` in that folder makes the same 6-panel figure, now measured with the FPGA in the loop.

Expected output (one line per `dpd_top` call, then the usual table):
```
[HIL] board found on COM4 (1 Mbaud)
[HIL] call  1 RESET          ... cycles
[HIL] call  2 TX_BYPASS   ~530000 cycles =    5.30 ms @100 MHz | DAC vs C model: bit-exact | coef diff 0.0e+00
[HIL] call  3 ADAPT      ~6900000 cycles =   69.00 ms @100 MHz | coef diff ...
...
[HIL] 15 dpd_top calls on the FPGA. DAC frames bit-exact vs C model: 7/7; ...
*** TEST PASSED ***
```
**PASS** requires both of these:
- the usual DPD criteria (ACPR at least 10 dB better, NMSE below −35 dB, EVM better);
- the FPGA agrees with the C model.

## Arty A7-100T

Repeat the same steps with these changes:

| Step | Change |
|---|---|
| 1 | `set DPD_PART=xc7a100tcsg324-1` |
| 3 | `-tclargs arty100` |
| Reset | BTN0 |
| LEDs | LD4–LD7 |

The Arty A7-100T has room for the waveform monitors too (about 60 of 135 BRAM36 with them), if they are wanted on the board later.

## UART protocol (1 Mbaud, 8N1, little endian)

| PC → board | Board → PC |
|---|---|
| `P` | `DPD1` |
| `W` sel addr[2] cnt[2] + cnt words | `K` |
| `R` sel addr[2] cnt[2] | cnt words |
| `S` mode gain[2] (starts `dpd_top`) | `D` cycles[4] when done |

The memories (`sel`) are:

| sel | Memory | Size | Bytes per word |
|---|---|---|---|
| 0 | `tx_bytes` | 256 | 1 |
| 1 | `dac_out` | 16384 | 2 |
| 2 | `adc_in` | 16384 | 2 |
| 3 | `mon_coef` | 30 floats | 4 |
| 4 | `mon_stat` | 4 floats | 4 |

## Next stage (real analog loop)

The next stage replaces the PC models with real hardware:
- a Pmod DAC (for example PmodDA2) drives a small transistor or op-amp stage into compression;
- the XADC (JXADC header on Basys3) samples the result.

Both run at about 1 MSPS: IF 250 kHz, about 31 kBd, about 40 kHz bandwidth. This needs a DAC streamer and an XADC capture block in place of the UART transfers of `dac_out` / `adc_in`. The DPD core does not change.
