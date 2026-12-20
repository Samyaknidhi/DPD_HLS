"""
paper_figures.py -- paper-sized figures from a hardware-in-the-loop (HIL) run.

    python paper_figures.py  <hil_run folder>  [output folder]

Reads the files dpd_hil.exe writes (frame_*.txt, convergence.txt, syms_*.txt)
and writes, at single-column IEEE width (3.5 in), as PDF (vector) and PNG (300 dpi):
    fig_spectrum      PA output spectrum: ideal / without DPD / with DPD + ACPR bands
    fig_amam_ampm     AM/AM and AM/PM, PA alone vs. FPGA DPD + PA
    fig_convergence   ACPR, NMSE, EVM over the ILA iterations
    fig_constellation received 16-QAM without / with DPD
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

SPS, BETA = 8, 0.25
IBW = 1.0 / SPS
SPACING = (1 + BETA) / SPS

src = sys.argv[1] if len(sys.argv) > 1 else "."
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(src, "paper")
os.makedirs(out, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.0,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W = 3.5                                   # IEEE single column [in]
C_IDEAL, C_OFF, C_ON = "0.45", "#d62728", "#1f77b4"
LAB_ON = "with DPD (FPGA)"


def load(name):
    return np.loadtxt(os.path.join(src, name))


def frame(name):
    d = load(name)
    return d[:, 0] + 1j * d[:, 1], d[:, 2] + 1j * d[:, 3], d[:, 4] + 1j * d[:, 5]


def psd(v, nfft=512):
    f, p = signal.welch(v, fs=1.0, window="hann", nperseg=nfft, return_onesided=False)
    return np.fft.fftshift(f), np.fft.fftshift(p)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, name + "." + ext), dpi=300)
    plt.close(fig)
    print("saved", os.path.join(out, name + ".{pdf,png}"))


x0, u0, z0 = frame("frame_nodpd.txt")
x1, u1, z1 = frame("frame_dpd.txt")
conv = load("convergence.txt")
s0, s1 = load("syms_nodpd.txt"), load("syms_dpd.txt")
a_off, a_on = conv[0, 1], conv[-1, 1]

# ------------------------------------------------------------------ spectrum
fig, ax = plt.subplots(figsize=(W, 2.6))
f, px = psd(x1)
ref = px.max()
for v, lab, col, lw in [(u0, "without DPD (ACPR %.1f dB)" % a_off, C_OFF, 1.0),
                        (u1, LAB_ON + " (ACPR %.1f dB)" % a_on, C_ON, 1.0),
                        (x1, "ideal input", C_IDEAL, 0.8)]:
    f, p = psd(v)
    ax.plot(f, 10 * np.log10(p / ref + 1e-30), color=col, lw=lw, label=lab,
            ls="--" if col == C_IDEAL else "-")
for c, lab in [(0, "main"), (-SPACING, "adj. L"), (SPACING, "adj. U")]:
    ax.axvspan(c - IBW / 2, c + IBW / 2, color="0.5", alpha=0.10, lw=0)
    ax.text(c, 2, lab, ha="center", va="bottom", fontsize=6.5, color="0.35")
ax.set_xlim(-0.5, 0.5)
ax.set_ylim(-90, 10)
ax.set_xlabel("normalised frequency $f/f_s$")
ax.set_ylabel("PSD (dB, rel. to in-band peak)")
ax.grid(True, alpha=0.35)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False)
save(fig, "fig_spectrum")

# ------------------------------------------------------------------ AM/AM + AM/PM
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 1.75))
st = 2
a1.plot(abs(x0[::st]), abs(u0[::st]), ".", ms=0.8, color=C_OFF, label="PA only", rasterized=True)
a1.plot(abs(x1[::st]), abs(u1[::st]), ".", ms=0.8, color=C_ON, label="DPD + PA", rasterized=True)
m = max(abs(x0).max(), abs(x1).max())
a1.plot([0, m], [0, m], "k--", lw=0.6)
a1.set_xlabel("input $|x|$")
a1.set_ylabel("output $|y|/|G|$")
a1.set_title("(a) AM/AM", fontsize=8)
sel0, sel1 = abs(x0) > 0.03, abs(x1) > 0.03
a2.plot(abs(x0[sel0][::st]), np.degrees(np.angle(u0[sel0] / x0[sel0]))[::st], ".", ms=0.8,
        color=C_OFF, label="PA only", rasterized=True)
a2.plot(abs(x1[sel1][::st]), np.degrees(np.angle(u1[sel1] / x1[sel1]))[::st], ".", ms=0.8,
        color=C_ON, label="DPD (FPGA) + PA", rasterized=True)
a2.set_xlabel("input $|x|$")
a2.set_ylabel("phase shift (deg)")
a2.set_title("(b) AM/PM", fontsize=8)
for a in (a1, a2):
    a.grid(True, alpha=0.35)
fig.tight_layout(w_pad=0.8)
h, l = a2.get_legend_handles_labels()
fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, markerscale=8, frameon=False)
save(fig, "fig_amam_ampm")

# ------------------------------------------------------------------ convergence
fig, ax = plt.subplots(figsize=(W, 2.0))
it = conv[:, 0]
l1 = ax.plot(it, conv[:, 1], "o-", ms=3.5, color=C_ON, label="ACPR (dB)")
l2 = ax.plot(it, conv[:, 4], "s-", ms=3.5, color="#ff7f0e", label="NMSE (dB)")
fl = ax.axhline(-52.3, color="0.4", ls=":", lw=0.8, label="ACPR floor (ideal input)")
ax.set_xlabel("ILA iteration (0 = DPD off)")
ax.set_ylabel("dB")
ax.set_xticks(it)
ax.grid(True, alpha=0.35)
ax2 = ax.twinx()
l3 = ax2.plot(it, conv[:, 5], "^-", ms=3.5, color="#9467bd", label="EVM (%)")
ax2.set_ylabel("EVM (%)")
ax2.set_ylim(0, 5)
hs = l1 + l2 + l3 + [fl]
ax.legend(hs, [h.get_label() for h in hs], loc="upper right", bbox_to_anchor=(1.0, 0.9), ncol=1)
ax.set_ylim(-72, -5)
save(fig, "fig_convergence")

# ------------------------------------------------------------------ constellation
fig, (c1, c2) = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
lv = np.array([-3, -1, 1, 3]) / np.sqrt(10)
for a, s, col, t in [(c1, s0, C_OFF, "(a) without DPD\nEVM %.2f %%" % conv[0, 5]),
                     (c2, s1, C_ON, "(b) with DPD (FPGA)\nEVM %.2f %%" % conv[-1, 5])]:
    a.plot(s[:, 0], s[:, 1], ".", ms=1.5, color=col, alpha=0.7, rasterized=True)
    for p in lv:
        for q in lv:
            a.plot(p, q, "k+", ms=5, mew=0.6)
    a.set_aspect("equal")
    a.set_xlim(-1.3, 1.3)
    a.set_ylim(-1.3, 1.3)
    a.set_title(t, fontsize=7.5)
    a.set_xlabel("I")
    a.grid(True, alpha=0.35)
c1.set_ylabel("Q")
fig.tight_layout(w_pad=0.5)
save(fig, "fig_constellation")
