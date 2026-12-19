// =============================================================================
//  Predistorter f(.)  --  memory polynomial, fixed point
//
//    z(n) = sum_{m=0}^{M-1} sum_{k=0}^{K-1} w[m*K + k] * x(n-m) * |x(n-m)|^k
//
//  The basis functions of each new sample are computed once and pushed into a
//  delay line, so each output needs K*M complex MACs (done sequentially, one
//  per clock, to keep DSP usage low).  |x| uses an integer square root, so the
//  forward path contains no floating point.
// =============================================================================
#include "dpd_params.h"

// digit-by-digit integer square root: floor(sqrt(v)), 44-bit in, 22-bit out
static ap_uint<22> isqrt44(ap_uint<44> v)
{
    ap_uint<46> rem  = 0;
    ap_uint<23> root = 0;
SQRT_LOOP:
    for (int i = 0; i < 22; i++) {
#pragma HLS PIPELINE II=1
        rem = (rem << 2) | (ap_uint<46>)((v >> (42 - 2 * i)) & 3);
        ap_uint<46> trial = ((ap_uint<46>)root << 2) | 1;
        if (rem >= trial) { rem -= trial; root = (root << 1) | 1; }
        else              { root = root << 1; }
    }
    return root;
}

// |x| of one complex sample, 21 fractional bits
static mag_t magnitude(bb_t xi, bb_t xq)
{
#pragma HLS INLINE
    // |x|^2 < 4 with 42 fractional bits
    ap_ufixed<44, 2, AP_TRN, AP_SAT> m2 = xi * xi + xq * xq;
    ap_uint<44> raw = m2.range(43, 0);
    ap_uint<22> r = isqrt44(raw);          // = |x| * 2^21
    mag_t mag;
    mag.range(21, 0) = r;
    return mag;
}

void dpd_forward(const bb_t x_i[NBB], const bb_t x_q[NBB],
                 const dpdc_t w_r[DPD_P], const dpdc_t w_i[DPD_P],
                 bb_t z_i[NBB], bb_t z_q[NBB])
{
    basis_t dl_i[DPD_M][DPD_K], dl_q[DPD_M][DPD_K];   // basis delay line
#pragma HLS ARRAY_PARTITION variable=dl_i complete dim=0
#pragma HLS ARRAY_PARTITION variable=dl_q complete dim=0

INIT:
    for (int m = 0; m < DPD_M; m++)
        for (int k = 0; k < DPD_K; k++) {
#pragma HLS UNROLL
            dl_i[m][k] = 0;
            dl_q[m][k] = 0;
        }

SAMPLE_LOOP:
    for (int n = 0; n < NBB; n++) {
        // shift the delay line
        for (int m = DPD_M - 1; m > 0; m--)
            for (int k = 0; k < DPD_K; k++) {
#pragma HLS UNROLL
                dl_i[m][k] = dl_i[m - 1][k];
                dl_q[m][k] = dl_q[m - 1][k];
            }

        // basis of the newest sample: x, x|x|, x|x|^2, ...
        bb_t xi = x_i[n], xq = x_q[n];
        mag_t mag = magnitude(xi, xq);
        basis_t pw = 1;                     // |x|^k  (saturates just below 1)
    BASIS_LOOP:
        for (int k = 0; k < DPD_K; k++) {
#pragma HLS PIPELINE II=1
            dl_i[0][k] = (basis_t)(xi * pw);
            dl_q[0][k] = (basis_t)(xq * pw);
            pw = (basis_t)(pw * mag);
        }

        acc_t acc_i = 0, acc_q = 0;
    MAC_LOOP:
        for (int p = 0; p < DPD_P; p++) {
#pragma HLS PIPELINE II=1
            int m = p / DPD_K;
            int k = p % DPD_K;
            basis_t br = dl_i[m][k], bi = dl_q[m][k];
            // (w_r + j w_i)(br + j bi)
            acc_i += w_r[p] * br - w_i[p] * bi;
            acc_q += w_r[p] * bi + w_i[p] * br;
        }
        z_i[n] = (bb_t)acc_i;
        z_q[n] = (bb_t)acc_q;
    }
}
