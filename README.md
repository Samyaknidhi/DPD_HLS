# DPD_HLS
Digital Predistortion implemented with high-level synthesis (Vivado HLS 2017.4),
targeting the Digilent **Arty A7-100T** (xc7a100tcsg324-1).

## Overview

This project implements a Digital Pre-Distortion (DPD) system that linearizes the
non-linear behavior of RF Power Amplifiers (PAs). It simulates the complete transmit
and feedback chain: constellation mapping, pulse shaping, predistortion, digital
up-conversion, a PA model, digital down-conversion and coefficient adaptation with
the Indirect Learning Architecture (ILA).

All sources are in [`hls_srcs/`](hls_srcs). Compile-time options select between two
coefficient solvers and two estimation bases, so all of them can be compared on the
same DPD model and the same signal chain:

| option | values |
|---|---|
| solver | **least squares** (normal equations + Cholesky, `solver_ls.cpp`) or **Modified Differential Evolution** (`solver_mde.cpp`) |
| estimation basis | **orthogonal polynomials** with difference-form memory taps, or the plain power series x\|x\|^k |
| estimator precision | single or double precision floating point |

## Motivation

PAs are most efficient near saturation, where they are strongly non-linear. The
non-linearity causes in-band distortion (EVM) and spectral regrowth into adjacent
channels (ACPR). DPD applies an approximate inverse of the PA characteristic to the
baseband signal before amplification.

## System architecture

![block diagram](block_diagram.png)

```
 bytes -> 16-QAM mapper -> RRC pulse shaping (x8) -> predistorter f(.) -> DUC (x4, IF = fs/4) -> DAC
                                                                                                  |
                                                                       PA: h(.) -> a(.)  <--------+
                                                                          |
 ILA estimator (LS or MDE) <- delay alignment <- DDC (/4) <- ADC <- coupler
```

The FPGA part is the synthesis top `dpd_top` (`dpd_top.cpp`), which has these modes:

* **`MODE_TX_BYPASS`**: transmit one frame with the DPD bypassed (baseline)
* **`MODE_TX_DPD`**: transmit one frame through the predistorter
* **`MODE_ADAPT`**: receive the feedback frame and update the DPD coefficients
* **`MODE_RESET`**: reset the coefficients to identity

The analog parts (DAC, PA, coupler, ADC) are behavioral models in the test bench
(`rf_models.cpp`). The whole loop, including the estimator, is in the FPGA fabric;
no processor is needed.

| block | implementation |
|---|---|
| Constellation mapper | Gray-coded 16-QAM, unit average power (`qam_mapper.cpp`) |
| Pulse shaping | root-raised cosine, beta = 0.25, 8 samples/symbol, 97 taps, polyphase (`pulse_shape.cpp`) |
| Predistorter f(.) | memory polynomial, K = 5, M = 3 (15 complex coefficients), fixed point with 25 x 18-bit multiplies, integer sqrt for abs(x) (`dpd_forward.cpp`) |
| DUC / quadrature modulator | x4 polyphase interpolation, NCO at fs/4, real IF output (`duc.cpp`) |
| DAC / ADC | 14-bit, full scale +-1, receiver noise (`rf_models.cpp`) |
| PA | band-pass Wiener model: memory filter h = [1, 0.12, -0.04] followed by the Saleh AM/AM + AM/PM nonlinearity, applied to the envelope (`rf_models.cpp`) |
| DDC | NCO demodulation, 65-tap low-pass, /4 decimation (`ddc.cpp`) |
| Delay / gain | cross-correlation delay search; loop gain G measured once with the DPD off (`dpd_estimate.cpp`) |
| Estimator | ILA: fits the post-distorter u = y/G -> z, then copies it into the predistorter (damped update 0.75) |

DPD model, as implemented in the predistorter:

```
z(n) = sum_{m=0}^{2} sum_{k=0}^{4} w[m][k] * x(n-m) * |x(n-m)|^k
```

### Orthogonal-polynomial estimation
The estimator does not fit `w` directly. It fits coefficients `c` of an equivalent,
well-conditioned basis:

* Raich, Qian & Zhou orthogonal polynomials `psi_k(u) = sum_{l<=k} U[l][k] v|v|^(l-1)`
  with `v = u / A` and `A = 0.35` (about 0.9 x the peak amplitude)
* memory taps in difference form: `psi(u(n))`, `psi(u(n-1)) - psi(u(n))`, ...

Both are invertible linear transformations of the power-series basis. The model and
the predistorter hardware are therefore unchanged, and `c` is mapped back to `w`
with a constant matrix. What changes is the conditioning of the normal equations:

| basis | condition number of the (column-normalized) normal equations |
|---|---|
| power series | 3.0e7 |
| orthogonal polynomials only | 1.1e4 |
| orthogonal polynomials + difference memory taps | **1.4e2** |

With the power series, a single-precision Cholesky solve breaks down: a pivot goes
negative and every coefficient becomes NaN. With the orthogonal basis,
single precision works and is as accurate as double.

### Least-squares solver (`solver_ls.cpp`)
It accumulates `R = Psi^H Psi` and `p = Psi^H z` over the frame, normalizes the
columns and solves `R c = p` with a complex Cholesky factorization.

### MDE solver (`solver_mde.cpp`)
It uses the same R and p, so the fitness is the **exact** frame MSE at a cost of
P^2 MACs per evaluation. It searches the correction `e = c - c0` around the current
solution, using `cost = e^H R e + 2 Re(e^H g)` with `g = R c0 - p`. This form avoids
the catastrophic cancellation of evaluating `c^H R c - 2 Re(c^H p)` directly, which
made single-precision MDE diverge. The search works as follows:

* the population (NP = 30) is warm-started at the current solution (elitist)
* mutation is DE/current-to-best/1, followed by binomial crossover and greedy selection
* F and CR are self-adaptive per individual (jDE rule)
* each ILA iteration runs 2000 generations

## Results (Vivado HLS 2017.4 C simulation)

Test signal: 16-QAM, 512 symbols per frame, new PRBS data every frame, PA input
RMS 0.2. Each run uses 6 ILA iterations.

| estimator | ACPR | NMSE | EVM |
|---|---|---|---|
| no DPD | -32.6 dB | -24.2 dB | 4.35 % |
| LS, power series, single \* | diverges (NaN) | - | - |
| LS, power series, double \* | -52.5 dB | -61.8 dB | 1.22 % |
| **LS, orthogonal, single** | **-52.5 dB** | **-63.1 dB** | **1.22 %** |
| MDE, power series, single \* | -51.9 dB | -55.5 dB | 1.22 % |
| **MDE, orthogonal, single** | **-52.5 dB** | **-64.3 dB** | **1.22 %** |
| ideal-signal floor | -52.3 dB | | 1.25 % |

\* same code built with a native g++ instead of the Vivado HLS C simulation (the
power-series configurations were only synthesized in Vivado HLS)

* Every converging configuration brings the ACPR down to the floor of the ideal
  signal (about 20 dB of improvement) and removes the AM/AM and AM/PM distortion.
* The orthogonal basis is what makes a single-precision estimator possible, and it
  also improves accuracy. MDE gains the most: its NMSE improves by about 9 dB,
  because it searches a well-conditioned space.
* With the orthogonal basis, MDE matches LS in final accuracy. Its first iteration
  overshoots (NMSE -18.6 dB) before it converges, and it needs about 60,000 fitness
  evaluations per iteration, whereas LS needs a single 15 x 15 solve.

![least squares](outputs/dpd_results_ls.png)
![MDE](outputs/dpd_results_mde.png)

### Synthesis (Arty A7-100T, xc7a100tcsg324-1, 100 MHz target)

| configuration | LUT | FF | DSP | BRAM18 | estimator LUT / DSP |
|---|---|---|---|---|---|
| LS, power series, double | 46.2k (72 %) | 39.0k (30 %) | 118 (49 %) | 63 (23 %) | 30.5k / 91 |
| **LS, orthogonal, single** | **31.2k (49 %)** | **21.7k (17 %)** | **66 (27 %)** | **53 (19 %)** | **15.5k / 39** |
| MDE, power series, double | 46.5k (73 %) | 36.2k (28 %) | 118 (49 %) | 71 (26 %) | 30.8k / 91 |
| **MDE, orthogonal, single** | **36.6k (57 %)** | **24.2k (19 %)** | **66 (27 %)** | **53 (19 %)** | **20.9k / 39** |

The transmit/receive datapath (mapper, pulse shaping, predistorter, DUC, DDC) uses
about 21 DSP and 15k LUT in every configuration. The orthogonal basis halves the
estimator: LUTs drop by about 50 % and DSPs by 57 %. For reference, the LS
orthogonal-single design needs 36.3k LUT on a Zynq-7010 (206 %) and does not fit.

These are HLS estimates. Post-route results are in the next section.

### Verification on hardware (LS, orthogonal, single)

| Step | Result |
|---|---|
| C simulation | ACPR −32.6 → −52.5 dB after 6 iterations, PASS |
| C/RTL co-simulation (xsim, Verilog, 1 iteration) | PASS; latency 228 cycles (reset) to 6.92 M cycles (adaptation) |
| Vivado place and route, Arty A7-100T | 100 MHz met (WNS +0.163 ns); 15.2k LUT (24 %), 71 DSP, 25.5 BRAM36 |
| Vivado place and route, Basys3 (xc7a35t) | 100 MHz met; 15.2k LUT (73 %), 68 DSP (76 %), 44 BRAM36 (88 %) incl. test buffers |
| Hardware-in-the-loop on the Basys3 | DAC frames bit-exact with the C model, coefficients identical, ACPR −32.6 → −52.5 dB, PASS |

Post-route LUT use is about half the HLS estimate. One adaptation step takes
69 ms on the FPGA, and one transmit frame with DPD takes 7.6 ms.

The board design, the PC program, the run log, paper figures and table are in
[`hls_srcs/board/`](hls_srcs/board) ([results](hls_srcs/board/results)). In the
hardware-in-the-loop test the PA, DAC and ADC are models running on the PC.

## How to run

```
vivado_hls -f hls_srcs/run_hls.tcl                  # LS, orthogonal, single precision, Arty A7-100T
```

Options are set with environment variables before the call (Windows `set`):

```
set DPD_SOLVER=mde          # ls (default) | mde
set DPD_ORTHO=0             # 1 (default) orthogonal basis | 0 power series
set EST_DOUBLE=1            # 0 (default) single | 1 double precision estimator
set DPD_PART=xc7a35ticsg324-1L    # default xc7a100tcsg324-1 (Arty A7-100T)
set DPD_HLS_MODE=csim       # all (default) | csim | csynth | cosim | impl | full
set DPD_COSIM_ITER=1        # adaptation iterations in co-simulation (about 6 h for 1)
set DPD_BOARD=1             # board build for hls_srcs/board (synthesis only)
```

Each configuration gets its own project in `hls_srcs/build/<configuration>/`. The
test bench is self-checking. It prints the ACPR, NMSE and EVM for each iteration and
ends with `*** TEST PASSED ***` when the ACPR improves by at least 10 dB. To plot
the results:

```
python hls_srcs/plot_results.py hls_srcs/build/ls_ortho_float_xc7a100t/solution1/csim/build
```

HLS `export_design` fails in 2017.4 because of the year-2022 IP version bug
(Xilinx AR 76960). Instead, `vivado_impl.tcl` builds a Vivado project from the
synthesised RTL and runs place and route:

```
vivado -mode batch -source hls_srcs/vivado_impl.tcl -tclargs ls_ortho_float_xc7a100t
```

`tools/gen_tables.py` regenerates `dpd_tables.h` (RRC, low-pass and NCO tables).

## Changes from the previous version

The previous implementation (commit `8ca1e5b`) produced incorrect results for these reasons:

* the input was a constant-envelope single tone, so the PA could not cause spectral regrowth
* the pulse-shaping filter was not upsampled
* the signal was modulated twice, and the feedback was never demodulated from the first carrier
* the ADC overflowed its fixed-point type, so its output was stuck at about -1
* the DDC "low-pass" coefficients were not a low-pass filter
* the feedback was pulse-shaped a second time, and the loop delay was hard-coded
* the LMS estimator (mu = 3.5e-5, 156 coefficients) could not converge
* in the previous MDE version, the fitness was evaluated on a single sample with 126 parameters and a population of 10
* the synthesis top in the scripts did not exist

## Acknowledgements

* Digital Pre-Distortion based on established memory-polynomial / ILA principles
* Orthogonal polynomials: R. Raich, H. Qian and G. T. Zhou, "Orthogonal polynomials for power amplifier modeling and predistorter design," IEEE Trans. Vehicular Technology, 2004
* Saleh power amplifier model
* Differential Evolution (Storn & Price) and the self-adaptive jDE variant (Brest et al.)
