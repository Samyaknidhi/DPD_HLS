// =============================================================================
//  rf_models.cpp -- behavioural models of the analog part (test bench only)
// =============================================================================
#include <cmath>
#include <complex>
#include "rf_models.h"

typedef std::complex<double> cd;

// ---------------- Saleh PA parameters (classic TWTA values) ----------------
//   A(r)   = aa r   / (1 + ba r^2)     output amplitude, saturates at r = 1/sqrt(ba)
//   Phi(r) = ap r^2 / (1 + bp r^2)     phase shift [rad]
static const double SALEH_AA = 2.1587, SALEH_BA = 1.1517;
static const double SALEH_AP = 4.0033, SALEH_BP = 9.1040;

// PA memory (linear filter h before the nonlinearity), taps every L_IF IF
// samples = 1 baseband sample:  h = [1, 0.12, -0.04]
static const int    PA_MEM_TAPS = 3;
static const double PA_MEM[PA_MEM_TAPS] = {1.0, 0.12, -0.04};

// Hilbert transformer (type III FIR, 65 taps, Blackman window, delay 32)
static const int HIL_TAPS = 65;
static const int HIL_DELAY = (HIL_TAPS - 1) / 2;

static double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

void dac_model(const dac_t in[NIF], double out[NIF], int bits)
{
    const double lsb = 2.0 / (double)(1 << bits);
    for (int n = 0; n < NIF; n++) {
        double v = clampd(in[n].to_double(), -1.0, 1.0 - lsb);
        out[n] = std::floor(v / lsb + 0.5) * lsb;
    }
}

void pa_model(const double in[NIF], double out[NIF])
{
    static double hil[HIL_TAPS];
    static bool init = false;
    if (!init) {
        const double PI = 3.14159265358979323846;
        for (int k = 0; k < HIL_TAPS; k++) {
            int t = k - HIL_DELAY;
            double w = 0.42 - 0.5 * std::cos(2 * PI * k / (HIL_TAPS - 1))
                            + 0.08 * std::cos(4 * PI * k / (HIL_TAPS - 1));
            hil[k] = (t % 2 != 0) ? 2.0 / (PI * t) * w : 0.0;
        }
        init = true;
    }

    static cd a[NIF];   // analytic IF signal
    for (int n = 0; n < NIF; n++) {
        double re = (n - HIL_DELAY >= 0) ? in[n - HIL_DELAY] : 0.0;
        double im = 0.0;
        for (int k = 0; k < HIL_TAPS; k++)
            if (n - k >= 0) im += hil[k] * in[n - k];
        a[n] = cd(re, im);
    }

    for (int n = 0; n < NIF; n++) {
        // memory filter h (taps spaced L_IF IF samples apart)
        cd u = 0.0;
        for (int m = 0; m < PA_MEM_TAPS; m++)
            if (n - m * L_IF >= 0) u += PA_MEM[m] * a[n - m * L_IF];
        // memoryless Saleh nonlinearity on the envelope
        double r = std::abs(u);
        if (r < 1e-15) { out[n] = 0.0; continue; }
        double A   = SALEH_AA * r / (1.0 + SALEH_BA * r * r);
        double phi = SALEH_AP * r * r / (1.0 + SALEH_BP * r * r);
        cd v = u / r * A * std::polar(1.0, phi);
        out[n] = v.real();          // the antenna sees the real RF signal
    }
}

// uniform -> Gaussian (Box-Muller) with a small LCG, deterministic
static double rand_u(unsigned int &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) + 0.5) / 16777216.0; }
static double rand_n(unsigned int &s)
{
    double u1 = rand_u(s), u2 = rand_u(s);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

void adc_model(const double in[NIF], adc_t out[NIF], double atten, int bits,
               double noise_rms, unsigned int &seed)
{
    const double lsb = 2.0 / (double)(1 << bits);
    for (int n = 0; n < NIF; n++) {
        double v = in[n] * atten + noise_rms * rand_n(seed);
        v = clampd(v, -1.0, 1.0 - lsb);
        out[n] = (adc_t)(std::floor(v / lsb + 0.5) * lsb);
    }
}
