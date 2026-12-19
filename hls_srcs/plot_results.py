"""
plot_results.py -- plots the output of the DPD C-simulation (tb_dpd.cpp).

Run it in the folder that contains the simulation outputs, normally
    hls_srcs/build/<configuration>/solution1/csim/build
or pass that folder as an argument:
    python plot_results.py  path/to/csim/build

Panels
  1. Baseband spectrum of the PA output (seen through the feedback receiver):
     ideal signal vs. PA without DPD vs. PA with DPD, with the ACPR channels
  2. RF / IF spectrum of the real PA output signal
  3. AM/AM   4. AM/PM   5. Constellations   6. Convergence of ACPR / NMSE / EVM
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

SPS = 8                  # must match dpd_params.h
BETA = 0.25
IBW = 1.0 / SPS          # ACPR integration bandwidth (normalised to fs)
SPACING = (1 + BETA) / SPS

folder = sys.argv[1] if len(sys.argv) > 1 else "."


def load(name):
    return np.loadtxt(os.path.join(folder, name))


def frame(name):
    d = load(name)
    x = d[:, 0] + 1j * d[:, 1]   # ideal pulse-shaped signal
    u = d[:, 2] + 1j * d[:, 3]   # PA output / G, aligned to x
    z = d[:, 4] + 1j * d[:, 5]   # predistorter output (PA input)
    return x, u, z


def psd(v, nfft=512):
    f, p = signal.welch(v, fs=1.0, window="hann", nperseg=nfft, return_onesided=False)
    return np.fft.fftshift(f), np.fft.fftshift(p)


x0, u0, z0 = frame("frame_nodpd.txt")
x1, u1, z1 = frame("frame_dpd.txt")
conv = load("convergence.txt")
pa0 = load("pa_if_nodpd.txt")
pa1 = load("pa_if_dpd.txt")
s0 = load("syms_nodpd.txt")
s1 = load("syms_dpd.txt")

try:
    with open(os.path.join(folder, "config.txt")) as f:
        config = f.read().strip()
except OSError:
    config = "ILA"
fig = plt.figure(figsize=(17, 11))
fig.suptitle("Digital predistortion -- 16-QAM, RRC beta=0.25, Saleh PA with memory, memory-polynomial DPD\n"
             + config, fontsize=14)
gs = fig.add_gridspec(3, 3)

# ---------------------------------------------------------------- 1. baseband spectrum
ax = fig.add_subplot(gs[0:2, 0:2])
f, px = psd(x1)
ref = px.max()
for v, lab, col in [(x1, "Ideal input x(n)", "tab:blue"),
                    (u0, "PA output without DPD", "tab:red"),
                    (u1, "PA output with DPD", "tab:green")]:
    f, p = psd(v)
    ax.plot(f, 10 * np.log10(p / ref + 1e-30), label=lab, color=col, lw=1.4)
for c, lab in [(0, "main"), (-SPACING, "adj. L"), (SPACING, "adj. U")]:
    ax.axvspan(c - IBW / 2, c + IBW / 2, color="grey", alpha=0.10)
    ax.text(c, 3, lab, ha="center", fontsize=9, color="dimgrey")
a0, a1 = conv[0, 1], conv[-1, 1]
ax.set_title("Spectral regrowth at the PA output (baseband equivalent)\n"
             "ACPR: %.1f dB without DPD  ->  %.1f dB with DPD  (%.1f dB improvement)"
             % (a0, a1, a0 - a1))
ax.set_xlabel("Normalised frequency (f / fs, baseband rate)")
ax.set_ylabel("PSD [dB, relative to in-band peak]")
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-90, 8)
ax.grid(True, alpha=0.4)
ax.legend(loc="upper right")

# ---------------------------------------------------------------- 2. IF spectrum
ax = fig.add_subplot(gs[0, 2])
for v, lab, col in [(pa0, "without DPD", "tab:red"), (pa1, "with DPD", "tab:green")]:
    f, p = signal.welch(v, fs=1.0, window="hann", nperseg=2048)
    ax.plot(f, 10 * np.log10(p / p.max() + 1e-30), label=lab, color=col, lw=1)
ax.set_title("Real PA output at IF (fc = fs_IF / 4)")
ax.set_xlabel("f / fs_IF")
ax.set_ylabel("PSD [dB]")
ax.set_ylim(-100, 5)
ax.grid(True, alpha=0.4)
ax.legend(fontsize=8)

# ---------------------------------------------------------------- 3. AM/AM
ax = fig.add_subplot(gs[1, 2])
step = 3
ax.plot(abs(x0[::step]), abs(u0[::step]), ".", ms=1.5, color="tab:red", label="PA only")
ax.plot(abs(x1[::step]), abs(z1[::step]), ".", ms=1.5, color="tab:orange", label="DPD output z")
ax.plot(abs(x1[::step]), abs(u1[::step]), ".", ms=1.5, color="tab:green", label="DPD + PA")
m = max(abs(x0).max(), abs(x1).max())
ax.plot([0, m], [0, m], "k--", lw=0.8)
ax.set_title("AM/AM (output normalised by the loop gain G)")
ax.set_xlabel("|x| (input)")
ax.set_ylabel("|output|")
ax.grid(True, alpha=0.4)
ax.legend(fontsize=8, markerscale=6)

# ---------------------------------------------------------------- 4. AM/PM
ax = fig.add_subplot(gs[2, 0])
sel0 = abs(x0) > 0.02
sel1 = abs(x1) > 0.02
ax.plot(abs(x0[sel0][::step]), np.degrees(np.angle(u0[sel0] / x0[sel0]))[::step], ".", ms=1.5,
        color="tab:red", label="PA only")
ax.plot(abs(x1[sel1][::step]), np.degrees(np.angle(u1[sel1] / x1[sel1]))[::step], ".", ms=1.5,
        color="tab:green", label="DPD + PA")
ax.set_title("AM/PM")
ax.set_xlabel("|x| (input)")
ax.set_ylabel("phase(out) - phase(in) [deg]")
ax.grid(True, alpha=0.4)
ax.legend(fontsize=8, markerscale=6)

# ---------------------------------------------------------------- 5. constellations
ax = fig.add_subplot(gs[2, 1])
ax.plot(s0[:, 0], s0[:, 1], ".", ms=3, color="tab:red", alpha=0.6,
        label="without DPD (EVM %.2f %%)" % conv[0, 5])
ax.plot(s1[:, 0], s1[:, 1], ".", ms=3, color="tab:green", alpha=0.8,
        label="with DPD (EVM %.2f %%)" % conv[-1, 5])
lv = np.array([-3, -1, 1, 3]) / np.sqrt(10)
for a in lv:
    for b in lv:
        ax.plot(a, b, "k+", ms=8)
ax.set_aspect("equal")
ax.set_title("Received 16-QAM (RRC matched filter)")
ax.grid(True, alpha=0.4)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=1)

# ---------------------------------------------------------------- 6. convergence
ax = fig.add_subplot(gs[2, 2])
it = conv[:, 0]
ax.plot(it, conv[:, 1], "o-", label="ACPR [dB]")
ax.plot(it, conv[:, 4], "s-", label="NMSE [dB]")
ax.set_xlabel("ILA iteration (0 = DPD off)")
ax.set_ylabel("dB")
ax.grid(True, alpha=0.4)
ax2 = ax.twinx()
ax2.plot(it, conv[:, 5], "^-", color="tab:purple", label="EVM [%]")
ax2.set_ylabel("EVM [%]")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
ax.set_title("Convergence")

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(folder, "dpd_results.png")
plt.savefig(out, dpi=130)
print("saved", out)
if os.environ.get("MPLBACKEND", "").lower() != "agg":
    plt.show()
