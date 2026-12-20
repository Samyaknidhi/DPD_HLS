# Basys3 hardware-in-the-loop results

These results come from the run on 20 Dec 2026. The DPD (`dpd_top`) ran on a Digilent Basys3 (Artix-7 xc7a35tcpg236-1) at 100 MHz. The FPGA did everything except the PA, DAC and ADC: QAM mapping, pulse shaping, the predistorter, DUC, DDC, and the least-squares estimation. The PA, DAC and ADC are the behavioural models from `rf_models.cpp`, running on the PC and linked to the board over USB-UART.

**Result:** all 15 `dpd_top` calls ran on the FPGA. All 7 DAC frames are bit-exact with the C model, and the coefficients are identical. ACPR improves from −32.6 to −52.5 dB. TEST PASSED.

## Files

| File | Contents |
|---|---|
| `hil_run_log.txt` | Console output of the run: cycles per call, agreement with the C model, the metrics per iteration |
| `convergence.txt`, `dpd_coeffs.txt`, `config.txt` | Metrics per iteration, final coefficients, configuration (as written by `dpd_hil.exe`) |
| `figures/fig_*.pdf / .png` | Paper figures, one IEEE column wide (made by `../paper_figures.py`) |
| `figures/dpd_results_6panel.png` | Overview figure (made by `../../plot_results.py`) |
| `table_hardware.tex` | LaTeX table with resources, timing, latency, agreement with the C model and performance (needs booktabs) |
| `reports/utilization*.rpt, timing.rpt, power.rpt` | Vivado post-route reports for the Basys3 bitstream |
| `reports/cosim_ls_ortho_float.rpt` | C/RTL co-simulation latency report (xsim, Verilog: PASS) |
| `dpd_hil_basys3.bit` | The bitstream used, so the board can be programmed without rebuilding |

The PC program `dpd_hil.exe` is not in the repo. Build it with `../host/build_host.bat`.

The raw waveform files (`frame_*.txt`, `pa_if_*.txt`, `syms_*.txt`) are about 1 MB and are not kept either. Rerun `dpd_hil.exe` to regenerate them, then regenerate the figures with:

```
python hls_srcs/board/paper_figures.py <run folder> hls_srcs/board/results/figures
```

## Figures and suggested captions

**fig_spectrum** shows the power spectral density of the PA output, normalised by the loop gain, for 16-QAM (RRC, β = 0.25). It compares the output without DPD, with the memory-polynomial DPD running on the FPGA (Basys3, 6 ILA iterations), and the ideal input. The shaded bands are the main and adjacent channels used for the ACPR.

**fig_amam_ampm** shows (a) AM/AM and (b) AM/PM of the PA alone and of the FPGA DPD followed by the PA. The DPD removes the gain compression and the phase rotation of about −13° to +6°.

**fig_convergence** shows the convergence of the indirect-learning adaptation computed on the FPGA. ACPR reaches the floor set by the ideal signal (−52.3 dB) after 2–3 iterations.

**fig_constellation** shows the received 16-QAM after the RRC matched filter: (a) without DPD, EVM 4.35 %; (b) with the FPGA DPD, EVM 1.22 %.

## Numbers

| | DPD core | Full HIL design | Basys3 total |
|---|---|---|---|
| LUT | 14,793 | 15,214 (73 %) | 20,800 |
| FF | 15,663 | 16,104 (39 %) | 41,600 |
| DSP48E1 | 68 | 68 (76 %) | 90 |
| BRAM36 | 24.5 | 44 (88 %) | 50 |

| Item | Value |
|---|---|
| Clock / worst slack | 100 MHz / +0.154 ns (timing met) |
| On-chip power (Vivado estimate) | 0.272 W |
| TX frame with DPD bypassed | 520,910 cycles = 5.21 ms |
| TX frame with DPD on | 758,484 cycles = 7.58 ms |
| Coefficient update (ADAPT) | 6,896,677 cycles = 68.97 ms |
| One ILA iteration | 76.6 ms (about 13 updates/s) |
| Agreement with the C model | 7/7 DAC frames bit-exact; coefficients identical |
| ACPR | −32.6 → −52.5 dB (floor −52.3 dB) |
| NMSE | −24.2 → −62.8 dB |
| EVM | 4.35 → 1.22 % (floor 1.25 %) |

### Notes

- **Full HIL design:** the DPD core plus the UART bridge (365 LUT) and the test buffers, which take 19.5 BRAM36 and exist only for this test. The DPD core on its own uses 24.5 BRAM36.
- **Cycle counts** were measured on the FPGA's 100 MHz clock. They agree with the C/RTL co-simulation, which gave 228 to 6.92 M cycles.
- **Power** is Vivado's estimate, not a measurement.
