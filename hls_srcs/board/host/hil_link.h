// =============================================================================
//  hil_link.h -- hardware-in-the-loop replacement for dpd_top (PC side)
//
//  hil_dpd_top() has the signature of the full dpd_top.  For every call it
//    1. runs the C model of dpd_top (golden reference, also fills the monitors)
//    2. runs the same call on the FPGA over the USB-UART (board/rtl/hil_bridge.v)
//    3. returns the FPGA's dac_out, coefficients and status to the caller and
//       logs how far they are from the C model, plus the measured clock cycles
//  Serial port: environment variable DPD_COM (e.g. COM4), 1 Mbaud 8N1.
// =============================================================================
#ifndef HIL_LINK_H
#define HIL_LINK_H

#include "dpd_params.h"

void hil_dpd_top(int mode, gain_t tx_gain, ap_uint<8> tx_bytes[NBYTES],
                 dac_t dac_out[NIF], adc_t adc_in[NIF],
                 bb_t mon_x_i[NBB], bb_t mon_x_q[NBB],
                 bb_t mon_z_i[NBB], bb_t mon_z_q[NBB],
                 bb_t mon_y_i[NBB], bb_t mon_y_q[NBB],
                 float mon_coef[2 * DPD_P], float mon_stat[4]);

// summary of all calls; returns true if the FPGA matched the C model
bool hil_report();

#endif
