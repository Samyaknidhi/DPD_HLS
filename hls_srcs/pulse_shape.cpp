// =============================================================================
//  Pulse shaping filter: zero-stuff by SPS and filter with a root-raised-cosine,
//  implemented as a polyphase interpolator (no multiplications by zero).
//
//    x[SPS*k + p] = gain * sum_t RRC[p + SPS*t] * s[k - t]
//
//  RRC is normalised so that sum(h^2) = SPS, i.e. unit-power symbols give a
//  unit-RMS output; 'gain' therefore directly sets the RMS drive level of the PA.
//  The filter is causal: symbol k peaks at sample SPS*k + (RRC_TAPS-1)/2.
// =============================================================================
#include "dpd_params.h"
#include "dpd_tables.h"

void pulse_shape(const bb_t sym_i[NSYM], const bb_t sym_q[NSYM], gain_t gain,
                 bb_t x_i[NBB], bb_t x_q[NBB])
{
    bb_t dl_i[RRC_PHASE_TAPS], dl_q[RRC_PHASE_TAPS];   // symbol delay line
#pragma HLS ARRAY_PARTITION variable=dl_i complete
#pragma HLS ARRAY_PARTITION variable=dl_q complete

INIT:
    for (int t = 0; t < RRC_PHASE_TAPS; t++) {
#pragma HLS UNROLL
        dl_i[t] = 0;
        dl_q[t] = 0;
    }

SYM_LOOP:
    for (int k = 0; k < NSYM; k++) {
    SHIFT:
        for (int t = RRC_PHASE_TAPS - 1; t > 0; t--) {
#pragma HLS UNROLL
            dl_i[t] = dl_i[t - 1];
            dl_q[t] = dl_q[t - 1];
        }
        dl_i[0] = sym_i[k];
        dl_q[0] = sym_q[k];

    PHASE_LOOP:
        for (int p = 0; p < SPS; p++) {
            acc_t acc_i = 0, acc_q = 0;
        TAP_LOOP:
            for (int t = 0; t < RRC_PHASE_TAPS; t++) {
#pragma HLS PIPELINE II=1
                int j = p + SPS * t;
                if (j < RRC_TAPS) {
                    acc_i += RRC_COEF[j] * dl_i[t];
                    acc_q += RRC_COEF[j] * dl_q[t];
                }
            }
            x_i[SPS * k + p] = (bb_t)((bb_t)acc_i * gain);
            x_q[SPS * k + p] = (bb_t)((bb_t)acc_q * gain);
        }
    }
}
