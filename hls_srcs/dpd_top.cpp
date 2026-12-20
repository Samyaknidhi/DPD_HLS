// =============================================================================
//  dpd_top  --  synthesis top: the digital (FPGA) part of the DPD transmitter
//
//   TX call   (MODE_TX_DPD / MODE_TX_BYPASS):
//      tx_bytes -> 16-QAM mapper -> pulse shaping -> predistorter -> DUC -> dac_out
//      (x and z are kept internally for the next adaptation)
//
//   ADAPT call (MODE_ADAPT):
//      adc_in -> DDC -> y ;  ILA estimator(z, y) -> new predistorter coefficients
//
//   The analog part (DAC, PA, coupler, ADC) is outside the FPGA and is modelled
//   in the test bench (rf_models.cpp).
// =============================================================================
#include "dpd_params.h"

void dpd_top(
    int     mode,
    gain_t  tx_gain,
    ap_uint<8> tx_bytes[NBYTES],
    dac_t   dac_out[NIF],
    adc_t   adc_in[NIF],
#ifndef DPD_BOARD
    bb_t    mon_x_i[NBB], bb_t mon_x_q[NBB],
    bb_t    mon_z_i[NBB], bb_t mon_z_q[NBB],
    bb_t    mon_y_i[NBB], bb_t mon_y_q[NBB],
#endif
    float   mon_coef[2 * DPD_P],
    float   mon_stat[4])
{
#ifdef DPD_BOARD
    // board build: plain start/done handshake, scalar inputs held by the board
    // logic, single-port memories (word addressed) -> simple to drive from RTL
#pragma HLS INTERFACE ap_ctrl_hs port=return
#pragma HLS INTERFACE ap_none   port=mode
#pragma HLS INTERFACE ap_none   port=tx_gain
#pragma HLS INTERFACE ap_memory port=tx_bytes
#pragma HLS INTERFACE ap_memory port=dac_out
#pragma HLS INTERFACE ap_memory port=adc_in
#pragma HLS INTERFACE ap_memory port=mon_coef
#pragma HLS INTERFACE ap_memory port=mon_stat
#pragma HLS RESOURCE variable=tx_bytes core=RAM_1P
#pragma HLS RESOURCE variable=dac_out  core=RAM_1P
#pragma HLS RESOURCE variable=adc_in   core=RAM_1P
#pragma HLS RESOURCE variable=mon_coef core=RAM_1P
#pragma HLS RESOURCE variable=mon_stat core=RAM_1P
#else
#pragma HLS INTERFACE s_axilite port=mode     bundle=CTRL
#pragma HLS INTERFACE s_axilite port=tx_gain  bundle=CTRL
#pragma HLS INTERFACE s_axilite port=return   bundle=CTRL
#pragma HLS INTERFACE bram port=tx_bytes
#pragma HLS INTERFACE bram port=dac_out
#pragma HLS INTERFACE bram port=adc_in
#pragma HLS INTERFACE bram port=mon_x_i
#pragma HLS INTERFACE bram port=mon_x_q
#pragma HLS INTERFACE bram port=mon_z_i
#pragma HLS INTERFACE bram port=mon_z_q
#pragma HLS INTERFACE bram port=mon_y_i
#pragma HLS INTERFACE bram port=mon_y_q
#pragma HLS INTERFACE bram port=mon_coef
#pragma HLS INTERFACE bram port=mon_stat
#endif

    // ---------------- persistent state ----------------
    static dpdc_t w_r[DPD_P], w_i[DPD_P];     // predistorter coefficients
    static bool   initialised = false;
    static bool   gain_valid  = false;
    static float  g_r = 1.0f, g_i = 0.0f;     // loop gain reference G
    static int    delay = 0;
    static bb_t   z_i[NBB], z_q[NBB];         // last transmitted PA input

    if (!initialised || mode == MODE_RESET) {
    RESET:
        for (int p = 0; p < DPD_P; p++) {
            w_r[p] = (p == 0) ? 1 : 0;        // identity: z = x
            w_i[p] = 0;
        }
        gain_valid = false;
        g_r = 1.0f; g_i = 0.0f; delay = 0;
        initialised = true;
    }

    if (mode == MODE_TX_DPD || mode == MODE_TX_BYPASS) {
        bb_t sym_i[NSYM], sym_q[NSYM];
        bb_t x_i[NBB], x_q[NBB];

        qam16_mapper(tx_bytes, sym_i, sym_q);
        pulse_shape(sym_i, sym_q, tx_gain, x_i, x_q);

        if (mode == MODE_TX_DPD) {
            dpd_forward(x_i, x_q, w_r, w_i, z_i, z_q);
        } else {
        BYPASS:
            for (int n = 0; n < NBB; n++) { z_i[n] = x_i[n]; z_q[n] = x_q[n]; }
        }

        duc(z_i, z_q, dac_out);

#ifndef DPD_BOARD
    MON_TX:
        for (int n = 0; n < NBB; n++) {
            mon_x_i[n] = x_i[n]; mon_x_q[n] = x_q[n];
            mon_z_i[n] = z_i[n]; mon_z_q[n] = z_q[n];
        }
#endif
    } else if (mode == MODE_ADAPT) {
        bb_t y_i[NBB], y_q[NBB];
        ddc(adc_in, y_i, y_q);
        dpd_estimate(z_i, z_q, y_i, y_q, w_r, w_i, gain_valid, g_r, g_i, delay);

#ifndef DPD_BOARD
    MON_RX:
        for (int n = 0; n < NBB; n++) { mon_y_i[n] = y_i[n]; mon_y_q[n] = y_q[n]; }
#endif
    }

MON_COEF:
    for (int p = 0; p < DPD_P; p++) {
        mon_coef[2 * p]     = c2f(w_r[p]);
        mon_coef[2 * p + 1] = c2f(w_i[p]);
    }
    mon_stat[0] = (float)delay;
    mon_stat[1] = g_r;
    mon_stat[2] = g_i;
    mon_stat[3] = gain_valid ? 1.0f : 0.0f;
}
