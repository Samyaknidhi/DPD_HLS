// =============================================================================
//  Digital down-converter (feedback path)
//
//   1. quadrature demodulation of the real ADC signal:  b(n) = 2 r(n) e^{-j w n}
//   2. low-pass FIR (removes the 2*w image) and decimation by L_IF
//
//  Only every L_IF-th filter output is computed.  With the same 65-tap filter
//  in DUC and DDC the loop group delay is 64 IF samples = 16 BB samples (+ the
//  PA/analog delay), an integer number of baseband samples.
// =============================================================================
#include "dpd_params.h"
#include "dpd_tables.h"

// circular buffer length (power of two >= LPF_TAPS) -> index wrap is a bit mask
#define DDC_BUF 128

void ddc(const adc_t if_in[NIF], bb_t y_i[NBB], bb_t y_q[NBB])
{
    // mixed samples in a circular buffer (block RAM, one read per clock in the
    // MAC loop) instead of a 65-register shift line with 65:1 read multiplexers
    bb_t buf_i[DDC_BUF], buf_q[DDC_BUF];

INIT:
    for (int t = 0; t < DDC_BUF; t++) {
#pragma HLS PIPELINE II=1
        buf_i[t] = 0;
        buf_q[t] = 0;
    }

    phase_t phase = 0;
    ap_uint<7> wr = 0;               // position of the newest sample

OUT_LOOP:
    for (int m = 0; m < NBB; m++) {
    IN_LOOP:
        // push input samples 4m-3 .. 4m, so that y[m] is aligned with input 4m
        for (int p = 0; p < L_IF; p++) {
#pragma HLS PIPELINE II=1
            int n = L_IF * m - (L_IF - 1) + p;
            if (n >= 0) {
                ap_uint<NCO_LUT_BITS> addr = phase >> (32 - NCO_LUT_BITS);
                phase += IF_FCW;
                wr++;
                // x2: a real signal carries half its power in each sideband
                buf_i[wr] = (bb_t)( 2 * if_in[n] * NCO_COS[addr]);
                buf_q[wr] = (bb_t)(-2 * if_in[n] * NCO_SIN[addr]);
            }
        }

        // decimated FIR output: one MAC per clock, tap t uses sample n - t
        acc_t acc_i = 0, acc_q = 0;
    MAC_LOOP:
        for (int t = 0; t < LPF_TAPS; t++) {
#pragma HLS PIPELINE II=1
            ap_uint<7> rd = wr - t;
            acc_i += LPF_COEF[t] * buf_i[rd];
            acc_q += LPF_COEF[t] * buf_q[rd];
        }
        y_i[m] = (bb_t)acc_i;
        y_q[m] = (bb_t)acc_q;
    }
}
