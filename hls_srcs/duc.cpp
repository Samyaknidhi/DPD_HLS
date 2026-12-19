// =============================================================================
//  Digital up-converter + quadrature modulator
//
//   1. interpolate the complex baseband by L_IF with a polyphase low-pass FIR
//   2. quadrature-modulate onto an IF carrier from an NCO:
//          s(n) = I(n) cos(w n) - Q(n) sin(w n)          (real DAC signal)
//
//  The NCO phase is reset at the start of every frame; the DDC does the same,
//  so transmit and feedback local oscillators are coherent (shared LO).
// =============================================================================
#include "dpd_params.h"
#include "dpd_tables.h"

void duc(const bb_t z_i[NBB], const bb_t z_q[NBB], dac_t if_out[NIF])
{
    bb_t dl_i[LPF_PHASE_TAPS], dl_q[LPF_PHASE_TAPS];
#pragma HLS ARRAY_PARTITION variable=dl_i complete
#pragma HLS ARRAY_PARTITION variable=dl_q complete

INIT:
    for (int t = 0; t < LPF_PHASE_TAPS; t++) {
#pragma HLS UNROLL
        dl_i[t] = 0;
        dl_q[t] = 0;
    }

    phase_t phase = 0;

BB_LOOP:
    for (int m = 0; m < NBB; m++) {
        for (int t = LPF_PHASE_TAPS - 1; t > 0; t--) {
#pragma HLS UNROLL
            dl_i[t] = dl_i[t - 1];
            dl_q[t] = dl_q[t - 1];
        }
        dl_i[0] = z_i[m];
        dl_q[0] = z_q[m];

    PHASE_LOOP:
        for (int p = 0; p < L_IF; p++) {
            acc_t acc_i = 0, acc_q = 0;
        TAP_LOOP:
            for (int t = 0; t < LPF_PHASE_TAPS; t++) {
#pragma HLS PIPELINE II=1
                int j = p + L_IF * t;
                if (j < LPF_TAPS) {
                    acc_i += LPF_COEF[j] * dl_i[t];
                    acc_q += LPF_COEF[j] * dl_q[t];
                }
            }
            // x L_IF restores the amplitude lost by zero stuffing
            bb_t bi = (bb_t)(acc_i * L_IF);
            bb_t bq = (bb_t)(acc_q * L_IF);

            ap_uint<NCO_LUT_BITS> addr = phase >> (32 - NCO_LUT_BITS);
            acc_t s = bi * NCO_COS[addr] - bq * NCO_SIN[addr];
            if_out[L_IF * m + p] = (dac_t)s;
            phase += IF_FCW;
        }
    }
}
