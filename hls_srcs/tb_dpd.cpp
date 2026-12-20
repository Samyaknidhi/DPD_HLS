// =============================================================================
//  tb_dpd.cpp -- self-checking test bench for dpd_top
//
//   frame 0           : DPD bypassed -> "PA without DPD" measurement, 1st ILA update
//   frames 1..N_ITER  : DPD on, coefficients re-estimated after every frame
//   last frame        : "PA with DPD" measurement
//
//   Every frame carries new pseudo-random 16-QAM data.  Metrics (on the PA
//   output observed through the feedback receiver, normalised by the loop gain):
//     ACPR : adjacent channel power ratio (worst side), Welch PSD
//     NMSE : normalised mean-square error vs. the ideal pulse-shaped signal x
//     EVM  : after an RRC matched filter, at the symbol instants
//
//   Output files (written to the csim/build folder) are read by plot_results.py
// =============================================================================
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <complex>
#include <vector>
#include "dpd_params.h"
#include "dpd_tables.h"
#include "rf_models.h"

// DPD_HIL: hardware-in-the-loop build (board/host): every dpd_top call runs on the
// FPGA over USB-UART, with the C model alongside as reference (board/host/hil_link.cpp)
#ifdef DPD_HIL
#include "board/host/hil_link.h"
#define DPD_TOP_CALL hil_dpd_top
#else
#define DPD_TOP_CALL dpd_top
#endif

typedef std::complex<double> cd;

#define N_ITER     6        // DPD adaptation iterations
#define TX_RMS     0.20     // RMS of x(n) = PA input level without DPD
#define DAC_BITS   14
#define ADC_BITS   14
#define FB_ATTEN   0.5      // feedback coupler attenuation (keeps ADC below full scale)
#define RX_NOISE   2e-5     // receiver noise RMS at the ADC input
#define NFFT       512

// ------------------------------------------------------------------ buffers
static ap_uint<8> bytes[NBYTES];
static dac_t  dac_word[NIF];
static adc_t  adc_word[NIF];
static double dac_analog[NIF], pa_out[NIF];
static bb_t   x_i[NBB], x_q[NBB], z_i[NBB], z_q[NBB], y_i[NBB], y_q[NBB];
static float  coef[2 * DPD_P], stat[4];

// ------------------------------------------------------------------ helpers
static unsigned int prbs_state = 0x1234567u;
static void make_bytes()
{
    for (int b = 0; b < NBYTES; b++) {          // 32-bit Galois LFSR
        unsigned int v = 0;
        for (int i = 0; i < 8; i++) {
            unsigned int lsb = prbs_state & 1u;
            prbs_state >>= 1;
            if (lsb) prbs_state ^= 0x80200003u;
            v = (v << 1) | lsb;
        }
        bytes[b] = v;
    }
}

static double gray(int b) { static const double L[4] = {-3, -1, 3, 1}; return L[b] / std::sqrt(10.0); }
static cd symbol_of(int k)
{
    int v = (int)bytes[k / 2];
    int nib = (k % 2 == 0) ? (v >> 4) : (v & 15);
    // gray(): 00->-3, 01->-1, 10->+3, 11->+1
    return cd(gray((nib >> 2) & 3), gray(nib & 3));
}

static void fft(std::vector<cd> &a)
{
    const int n = (int)a.size();
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = -2 * 3.14159265358979323846 / len;
        cd wl(std::cos(ang), std::sin(ang));
        for (int i = 0; i < n; i += len) {
            cd w(1);
            for (int j = 0; j < len / 2; j++) {
                cd u = a[i + j], v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wl;
            }
        }
    }
}

// Welch PSD (Hann, 50% overlap), bins in FFT order
static std::vector<double> welch(const std::vector<cd> &s)
{
    std::vector<double> p(NFFT, 0.0);
    int segs = 0;
    for (int st = 0; st + NFFT <= (int)s.size(); st += NFFT / 2, segs++) {
        std::vector<cd> a(NFFT);
        for (int i = 0; i < NFFT; i++)
            a[i] = s[st + i] * (0.5 - 0.5 * std::cos(2 * 3.14159265358979323846 * i / NFFT));
        fft(a);
        for (int i = 0; i < NFFT; i++) p[i] += std::norm(a[i]);
    }
    for (int i = 0; i < NFFT; i++) p[i] /= segs;
    return p;
}

// worst-side ACPR [dB].  Integration bandwidth = symbol rate (1/SPS of fs),
// adjacent channels centred at +-(1+beta)/SPS (channel spacing = occupied bandwidth)
static double acpr_db(const std::vector<cd> &s, double *lo, double *hi)
{
    std::vector<double> p = welch(s);
    const double ibw = 1.0 / SPS, spacing = 1.25 / SPS;
    double pm = 0, pl = 0, pu = 0;
    for (int i = 0; i < NFFT; i++) {
        double f = (i < NFFT / 2) ? (double)i / NFFT : (double)(i - NFFT) / NFFT;
        if (std::fabs(f) < ibw / 2) pm += p[i];
        else if (std::fabs(f - spacing) < ibw / 2) pu += p[i];
        else if (std::fabs(f + spacing) < ibw / 2) pl += p[i];
    }
    *lo = 10 * std::log10(pl / pm);
    *hi = 10 * std::log10(pu / pm);
    return (*lo > *hi) ? *lo : *hi;
}

struct Metrics { double acpr, acpr_l, acpr_u, nmse, evm; };

// u(n) = y(n+d)/G aligned to x(n), n in [EST_SKIP, NBB-EST_SKIP)
static void aligned_output(std::vector<cd> &u, std::vector<cd> &x)
{
    int d = (int)stat[0];
    cd G(stat[1], stat[2]);
    u.clear(); x.clear();
    for (int n = EST_SKIP; n < NBB - EST_SKIP; n++) {
        u.push_back(cd(y_i[n + d].to_double(), y_q[n + d].to_double()) / G);
        x.push_back(cd(x_i[n].to_double(), x_q[n].to_double()));
    }
}

static Metrics measure(std::vector<cd> *mf_syms, bool ideal = false)
{
    std::vector<cd> u, x;
    aligned_output(u, x);
    if (ideal) u = x;                                 // reference: the ideal signal itself
    Metrics m;
    m.acpr = acpr_db(u, &m.acpr_l, &m.acpr_u);

    double e = 0, px = 0;
    for (size_t n = 0; n < u.size(); n++) { e += std::norm(u[n] - x[n]); px += std::norm(x[n]); }
    m.nmse = 10 * std::log10(e / px);

    // EVM: RRC matched filter; symbol k peaks at index SPS*k + (RRC_TAPS-1) after both filters
    const int D2 = RRC_TAPS - 1;
    std::vector<cd> r, s;
    for (int k = 0; k < NSYM; k++) {
        int n = SPS * k + D2 - EST_SKIP;              // index into u
        if (n - (RRC_TAPS - 1) < 0 || n >= (int)u.size()) continue;
        cd acc = 0;
        for (int j = 0; j < RRC_TAPS; j++) acc += RRC_COEF[j].to_double() * u[n - j];
        r.push_back(acc);
        s.push_back(symbol_of(k));
    }
    cd num = 0; double den = 0;
    for (size_t i = 0; i < r.size(); i++) { num += r[i] * std::conj(s[i]); den += std::norm(s[i]); }
    cd a = num / den;                                 // best complex scale
    double err = 0;
    for (size_t i = 0; i < r.size(); i++) err += std::norm(r[i] / a - s[i]);
    m.evm = 100.0 * std::sqrt(err / den);
    if (mf_syms) { mf_syms->clear(); for (size_t i = 0; i < r.size(); i++) mf_syms->push_back(r[i] / a); }
    return m;
}

static void call_top(int mode)
{
    DPD_TOP_CALL(mode, (gain_t)TX_RMS, bytes, dac_word, adc_word,
            x_i, x_q, z_i, z_q, y_i, y_q, coef, stat);
}

static unsigned int noise_seed = 99;
static void analog_chain()
{
    dac_model(dac_word, dac_analog, DAC_BITS);
    pa_model(dac_analog, pa_out);
    adc_model(pa_out, adc_word, FB_ATTEN, ADC_BITS, RX_NOISE, noise_seed);
}

static void save_frame(const char *fname, const char *pa_fname, const char *sym_fname,
                       const std::vector<cd> &syms)
{
    std::vector<cd> u, x;
    aligned_output(u, x);
    FILE *f = fopen(fname, "w");
    fprintf(f, "# x_i x_q u_i u_q z_i z_q   (u = PA output / G, aligned to x)\n");
    for (size_t k = 0; k < u.size(); k++) {
        int n = EST_SKIP + (int)k;
        fprintf(f, "%.9f %.9f %.9f %.9f %.9f %.9f\n", x[k].real(), x[k].imag(),
                u[k].real(), u[k].imag(), z_i[n].to_double(), z_q[n].to_double());
    }
    fclose(f);
    f = fopen(pa_fname, "w");
    for (int n = 0; n < NIF; n++) fprintf(f, "%.9f\n", pa_out[n]);
    fclose(f);
    f = fopen(sym_fname, "w");
    for (size_t k = 0; k < syms.size(); k++) fprintf(f, "%.6f %.6f\n", syms[k].real(), syms[k].imag());
    fclose(f);
}

int main(int argc, char **argv)
{
    // optional argument: number of adaptation iterations (C/RTL co-simulation uses fewer)
    int n_iter = (argc > 1) ? atoi(argv[1]) : N_ITER;
    if (n_iter < 1) n_iter = 1;
    printf("=== DPD system C-simulation: 16-QAM, RRC beta=0.25, %d sps, PA input RMS %.2f ===\n",
           SPS, TX_RMS);
#ifndef DPD_ORTHO
#define DPD_ORTHO 1
#endif
#ifndef EST_DOUBLE
#define EST_DOUBLE 0
#endif
#ifdef SOLVER_MDE
    const char *solver = "Modified Differential Evolution";
#else
    const char *solver = "least squares (Cholesky)";
#endif
    printf("    memory polynomial K=%d M=%d (%d coeffs), ILA, %d iterations\n", DPD_K, DPD_M, DPD_P, n_iter);
    printf("    estimator: %s, %s basis, %s precision\n\n", solver,
           DPD_ORTHO ? "orthogonal-polynomial" : "power-series", EST_DOUBLE ? "double" : "single");
    FILE *fcfg = fopen("config.txt", "w");
    fprintf(fcfg, "ILA, %s, %s basis, %s precision\n", solver,
            DPD_ORTHO ? "orthogonal-polynomial" : "power-series", EST_DOUBLE ? "double" : "single");
    fclose(fcfg);

    FILE *fc = fopen("convergence.txt", "w");
    fprintf(fc, "# iter acpr_worst_dB acpr_lower_dB acpr_upper_dB nmse_dB evm_pct\n");

    // reference: ACPR / EVM of the ideal pulse-shaped signal
    call_top(MODE_RESET);
    make_bytes();
    call_top(MODE_TX_BYPASS);

    // ---------------- frame 0: no DPD ----------------
    analog_chain();
    call_top(MODE_ADAPT);                 // measures G and delay, first coefficient estimate
    std::vector<cd> syms;
    Metrics mi = measure(NULL, true);
    printf("Ideal signal x(n) (floor) : ACPR %6.1f dB, EVM %.2f %%\n", mi.acpr, mi.evm);
    // measurement uses y of this frame and the G / delay found in it
    Metrics m0 = measure(&syms);
    save_frame("frame_nodpd.txt", "pa_if_nodpd.txt", "syms_nodpd.txt", syms);
    printf("Loop delay %d samples, loop gain G = %.4f %+.4fj (|G| = %.3f)\n\n",
           (int)stat[0], stat[1], stat[2], std::sqrt(stat[1] * stat[1] + stat[2] * stat[2]));
    printf(" iter |  ACPR worst (L / U) [dB]  | NMSE [dB] | EVM [%%]\n");
    printf("------+---------------------------+-----------+--------\n");
    printf("  0 * | %6.1f (%6.1f / %6.1f)   |  %6.1f   | %5.2f   (* DPD off)\n",
           m0.acpr, m0.acpr_l, m0.acpr_u, m0.nmse, m0.evm);
    fprintf(fc, "0 %.3f %.3f %.3f %.3f %.4f\n", m0.acpr, m0.acpr_l, m0.acpr_u, m0.nmse, m0.evm);

    // ---------------- adaptation iterations ----------------
    Metrics m = m0;
    for (int it = 1; it <= n_iter; it++) {
        make_bytes();
        call_top(MODE_TX_DPD);
        analog_chain();
        call_top(MODE_ADAPT);
        m = measure(&syms);
        printf(" %3d  | %6.1f (%6.1f / %6.1f)   |  %6.1f   | %5.2f\n",
               it, m.acpr, m.acpr_l, m.acpr_u, m.nmse, m.evm);
        fprintf(fc, "%d %.3f %.3f %.3f %.3f %.4f\n", it, m.acpr, m.acpr_l, m.acpr_u, m.nmse, m.evm);
    }
    fclose(fc);
    save_frame("frame_dpd.txt", "pa_if_dpd.txt", "syms_dpd.txt", syms);

    FILE *fw = fopen("dpd_coeffs.txt", "w");
    printf("\nDPD coefficients w[m][k]  (z = sum w * x(n-m)|x(n-m)|^k):\n");
    for (int p = 0; p < DPD_P; p++) {
        printf("  m=%d k=%d : %+10.4f %+10.4fj\n", p / DPD_K, p % DPD_K, coef[2 * p], coef[2 * p + 1]);
        fprintf(fw, "%d %d %.8f %.8f\n", p / DPD_K, p % DPD_K, coef[2 * p], coef[2 * p + 1]);
    }
    fclose(fw);

    double gain_acpr = m0.acpr - m.acpr;
    printf("\nSUMMARY: ACPR %.1f -> %.1f dB (%.1f dB better), NMSE %.1f -> %.1f dB, EVM %.2f -> %.2f %%\n",
           m0.acpr, m.acpr, gain_acpr, m0.nmse, m.nmse, m0.evm, m.evm);

    bool pass = (gain_acpr >= 10.0) && (m.nmse < -35.0) && (m.evm < m0.evm);
#ifdef DPD_HIL
    pass = hil_report() && pass;
#endif
    printf("%s\n", pass ? "*** TEST PASSED ***" : "*** TEST FAILED ***");
    return pass ? 0 : 1;
}
