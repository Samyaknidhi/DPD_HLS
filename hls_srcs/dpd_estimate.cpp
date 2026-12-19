// =============================================================================
//  DPD coefficient estimation -- Indirect Learning Architecture (ILA)
//
//      z(n) : predistorter output = PA input        (stored by the TX call)
//      y(n) : PA output, after coupler/ADC/DDC       (feedback)
//
//   1. Delay block : find the loop delay d that maximises |sum z(n) y*(n+d)|
//   2. Gain G      : linear complex loop gain, measured once (first adaptation,
//                    DPD bypassed) and then held fixed
//   3. Post-distorter training: u(n) = y(n+d)/G.  The coefficients c that map
//      u -> z through the basis Psi(u) minimise  sum |z - Psi(u) c|^2.
//      R = Psi^H Psi and p = Psi^H z are accumulated over the frame, then
//      column-normalised and handed to dpd_solve() (least squares or MDE).
//   4. Damped update of c, then mapping to the power-series coefficients w used
//      by the predistorter.
//
//  Basis (DPD_ORTHO = 1, see dpd_estimate.h):
//      psi_k(u) = sum_{l<=k} U[l][k] * v|v|^(l-1),  v = u / ORTHO_A
//        (orthogonal polynomials of Raich, Qian & Zhou, ICASSP 2003)
//      memory taps in difference form:
//        Psi = [ psi(u(n)),  psi(u(n-1)) - psi(u(n)),  psi(u(n-2)) - psi(u(n-1)) ]
//      Both are invertible linear transformations of the power-series basis, so
//      the model is unchanged; only the conditioning of R improves (about 3e7 ->
//      1.4e2), which allows a single-precision estimator.
// =============================================================================
#include "dpd_estimate.h"
#include <cmath>

// Raich orthogonal-polynomial matrix for K = 5 (column k = polynomial k)
static const int ORTHO_U[DPD_K][DPD_K] = {
    { 1, -3,   6,  -10,   15 },
    { 0,  4, -20,   60, -140 },
    { 0,  0,  15, -105,  420 },
    { 0,  0,   0,   56, -504 },
    { 0,  0,   0,    0,  210 }
};

static inline est_t bb2e(bb_t v)
{
#pragma HLS INLINE
    ap_int<24> r;
    r.range(23, 0) = v.range(23, 0);
    return (est_t)r.to_int() * (est_t)(1.0 / 1048576.0);    // 2^-20
}

// basis of one sample: psi_k(u), k = 0..K-1 (or the power series x|x|^k)
static void sample_basis(est_t ur, est_t ui, est_t b_r[DPD_K], est_t b_i[DPD_K])
{
#pragma HLS INLINE
#if DPD_ORTHO
    ur *= (est_t)(1.0 / ORTHO_A);
    ui *= (est_t)(1.0 / ORTHO_A);
#endif
    est_t mag = std::sqrt(ur * ur + ui * ui);
    est_t m_r[DPD_K], m_i[DPD_K];             // power series v|v|^k
    est_t pw = 1;
    for (int k = 0; k < DPD_K; k++) {
        m_r[k] = ur * pw;
        m_i[k] = ui * pw;
        pw *= mag;
    }
#if DPD_ORTHO
    for (int k = 0; k < DPD_K; k++) {
        est_t sr = 0, si = 0;
        for (int l = 0; l <= k; l++) {
            sr += (est_t)ORTHO_U[l][k] * m_r[l];
            si += (est_t)ORTHO_U[l][k] * m_i[l];
        }
        b_r[k] = sr;
        b_i[k] = si;
    }
#else
    for (int k = 0; k < DPD_K; k++) { b_r[k] = m_r[k]; b_i[k] = m_i[k]; }
#endif
}

// coefficients in the estimation basis (c) -> power-series coefficients (w)
static void basis_to_power_series(const est_t c_r[DPD_P], const est_t c_i[DPD_P],
                                  est_t w_r[DPD_P], est_t w_i[DPD_P])
{
#if DPD_ORTHO
    // psi columns of tap m appear as +psi(u(n-m)) in block m and -psi(u(n-m))
    // in block m+1  ->  coefficient of psi(u(n-m)) is d_m = c_m - c_{m+1}
    for (int m = 0; m < DPD_M; m++) {
        est_t ainv = 1;                          // A^-(l+1)
        for (int l = 0; l < DPD_K; l++) {
            ainv *= (est_t)(1.0 / ORTHO_A);
            est_t sr = 0, si = 0;
            for (int k = l; k < DPD_K; k++) {
                est_t dr = c_r[m * DPD_K + k], di = c_i[m * DPD_K + k];
                if (m + 1 < DPD_M) { dr -= c_r[(m + 1) * DPD_K + k]; di -= c_i[(m + 1) * DPD_K + k]; }
                sr += (est_t)ORTHO_U[l][k] * dr;
                si += (est_t)ORTHO_U[l][k] * di;
            }
            w_r[m * DPD_K + l] = sr * ainv;
            w_i[m * DPD_K + l] = si * ainv;
        }
    }
#else
    for (int a = 0; a < DPD_P; a++) { w_r[a] = c_r[a]; w_i[a] = c_i[a]; }
#endif
}

void dpd_estimate(const bb_t z_i[NBB], const bb_t z_q[NBB],
                  const bb_t y_i[NBB], const bb_t y_q[NBB],
                  dpdc_t w_r[DPD_P], dpdc_t w_i[DPD_P],
                  bool &gain_valid, float &g_r, float &g_i, int &delay)
{
    // share a small number of floating-point cores across the whole estimator
#pragma HLS ALLOCATION instances=fmul   limit=2 operation
#pragma HLS ALLOCATION instances=fadd   limit=1 operation
#pragma HLS ALLOCATION instances=fsub   limit=1 operation
#pragma HLS ALLOCATION instances=fdiv   limit=1 operation
#pragma HLS ALLOCATION instances=fsqrt  limit=1 operation
#pragma HLS ALLOCATION instances=dmul   limit=2 operation
#pragma HLS ALLOCATION instances=dadd   limit=1 operation
#pragma HLS ALLOCATION instances=dsub   limit=1 operation
#pragma HLS ALLOCATION instances=ddiv   limit=1 operation
#pragma HLS ALLOCATION instances=dsqrt  limit=1 operation
#pragma HLS ALLOCATION instances=sitofp limit=1 operation
#pragma HLS ALLOCATION instances=sitodp limit=1 operation

    // estimator state: coefficients in the estimation basis (kept so that the
    // damped update and the MDE warm start work in well-conditioned coordinates)
    static est_t c_state_r[DPD_P], c_state_i[DPD_P];

    const int N0 = EST_SKIP;
    const int N1 = NBB - EST_SKIP;

    if (!gain_valid) {
        // first adaptation after a reset: predistorter = identity (w_00 = 1)
    C_RESET:
        for (int a = 0; a < DPD_P; a++) { c_state_r[a] = 0; c_state_i[a] = 0; }
#if DPD_ORTHO
        c_state_r[0] = (est_t)ORTHO_A;           // U[0][0]/A * A = 1
#else
        c_state_r[0] = 1;
#endif
    }

    // ------------------------------------------------------------ 1. delay
    float best = -1.0f, c_r_best = 0.0f, c_i_best = 0.0f;
    int   d_best = 0;
DELAY_LOOP:
    for (int d = 0; d < MAX_LAG; d++) {
        float c_r = 0.0f, c_i = 0.0f;
    XCORR:
        for (int n = N0; n < N1; n++) {
#pragma HLS PIPELINE
            float zr = bb2f(z_i[n]), zi = bb2f(z_q[n]);
            float yr = bb2f(y_i[n + d]), yi = bb2f(y_q[n + d]);
            // y * conj(z)
            c_r += yr * zr + yi * zi;
            c_i += yi * zr - yr * zi;
        }
        float p = c_r * c_r + c_i * c_i;
        if (p > best) { best = p; d_best = d; c_r_best = c_r; c_i_best = c_i; }
    }
    delay = d_best;

    // ------------------------------------------------------------ 2. gain
    if (!gain_valid) {
        float ez = 0.0f;
    ENERGY:
        for (int n = N0; n < N1; n++) {
#pragma HLS PIPELINE
            float zr = bb2f(z_i[n]), zi = bb2f(z_q[n]);
            ez += zr * zr + zi * zi;
        }
        g_r = c_r_best / ez;
        g_i = c_i_best / ez;
        gain_valid = true;
    }
    // 1/G
    est_t gm = (est_t)g_r * g_r + (est_t)g_i * g_i;
    est_t ig_r =  g_r / gm;
    est_t ig_i = -g_i / gm;

    // ------------------------------------------------------------ 3. normal equations
    est_t R_r[DPD_P][DPD_P], R_i[DPD_P][DPD_P];   // R = Psi^H Psi (upper triangle)
    est_t p_r[DPD_P], p_i[DPD_P];                 // p = Psi^H z
    est_t dl_r[DPD_M][DPD_K], dl_i[DPD_M][DPD_K]; // psi of the last M samples
    est_t ph_r[DPD_P], ph_i[DPD_P];               // basis row of the current sample

CLR:
    for (int a = 0; a < DPD_P; a++) {
        p_r[a] = 0; p_i[a] = 0;
        for (int b = 0; b < DPD_P; b++) { R_r[a][b] = 0; R_i[a][b] = 0; }
    }
CLR_DL:
    for (int m = 0; m < DPD_M; m++)
        for (int k = 0; k < DPD_K; k++) { dl_r[m][k] = 0; dl_i[m][k] = 0; }

    // prime the memory taps with samples N0-M+1 .. N0-1
ACC_LOOP:
    for (int n = N0 - DPD_M + 1; n < N1; n++) {
        for (int m = DPD_M - 1; m > 0; m--)
            for (int k = 0; k < DPD_K; k++) {
                dl_r[m][k] = dl_r[m - 1][k];
                dl_i[m][k] = dl_i[m - 1][k];
            }
        // u = y(n+d) / G
        est_t yr = bb2e(y_i[n + d_best]), yi = bb2e(y_q[n + d_best]);
        est_t ur = yr * ig_r - yi * ig_i;
        est_t ui = yr * ig_i + yi * ig_r;
        sample_basis(ur, ui, dl_r[0], dl_i[0]);

        if (n < N0) continue;     // still filling the memory taps

        // basis row: tap 0 as is, taps m >= 1 in difference form (DPD_ORTHO)
    ROW_BUILD:
        for (int m = 0; m < DPD_M; m++)
            for (int k = 0; k < DPD_K; k++) {
                est_t vr = dl_r[m][k], vi = dl_i[m][k];
#if DPD_ORTHO
                if (m > 0) { vr -= dl_r[m - 1][k]; vi -= dl_i[m - 1][k]; }
#endif
                ph_r[m * DPD_K + k] = vr;
                ph_i[m * DPD_K + k] = vi;
            }

        est_t zr = bb2e(z_i[n]), zi = bb2e(z_q[n]);
    ROW:
        for (int a = 0; a < DPD_P; a++) {
            est_t ar = ph_r[a], ai = ph_i[a];
            // conj(ph_a) * z
            p_r[a] += ar * zr + ai * zi;
            p_i[a] += ar * zi - ai * zr;
        COL:
            for (int b = a; b < DPD_P; b++) {
#pragma HLS PIPELINE
#pragma HLS DEPENDENCE variable=R_r inter false
#pragma HLS DEPENDENCE variable=R_i inter false
                // conj(ph_a) * ph_b
                est_t br = ph_r[b], bi = ph_i[b];
                R_r[a][b] += ar * br + ai * bi;
                R_i[a][b] += ar * bi - ai * br;
            }
        }
    }

    // ------------------------------------------------------------ 4. column scaling
    // R' = S R S, p' = S p, S = diag(1/sqrt(R_aa)); solution c = S c'
    est_t s[DPD_P], c0_r[DPD_P], c0_i[DPD_P], cs_r[DPD_P], cs_i[DPD_P];
SCALE:
    for (int a = 0; a < DPD_P; a++) {
        s[a] = 1 / std::sqrt(R_r[a][a]);
        c0_r[a] = c_state_r[a] / s[a];
        c0_i[a] = c_state_i[a] / s[a];
    }
    for (int a = 0; a < DPD_P; a++) {
        p_r[a] *= s[a];
        p_i[a] *= s[a];
        for (int b = a; b < DPD_P; b++) {
            R_r[a][b] *= s[a] * s[b];
            R_i[a][b] *= s[a] * s[b];
        }
    }

    // ------------------------------------------------------------ 5. solve
    dpd_solve(R_r, R_i, p_r, p_i, c0_r, c0_i, cs_r, cs_i);

    // ------------------------------------------------------------ 6. damped update
    est_t wn_r[DPD_P], wn_i[DPD_P];
UPDATE:
    for (int a = 0; a < DPD_P; a++) {
        c_state_r[a] += (est_t)ILA_DAMPING * (cs_r[a] * s[a] - c_state_r[a]);
        c_state_i[a] += (est_t)ILA_DAMPING * (cs_i[a] * s[a] - c_state_i[a]);
    }
    basis_to_power_series(c_state_r, c_state_i, wn_r, wn_i);
WRITE:
    for (int a = 0; a < DPD_P; a++) {
        w_r[a] = f2c((float)wn_r[a]);
        w_i[a] = f2c((float)wn_i[a]);
    }
}
