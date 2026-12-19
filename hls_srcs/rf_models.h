// =============================================================================
//  rf_models.h -- behavioural models of the analog part (test bench only)
// =============================================================================
#ifndef RF_MODELS_H
#define RF_MODELS_H

#include "dpd_params.h"

// N-bit DAC: rounds/saturates the 16-bit FPGA word to 'bits' bits, full scale +-1
void dac_model(const dac_t in[NIF], double out[NIF], int bits);

// Band-pass PA (Wiener model, diagram block "h(.) -> a(.)"):
//   real IF input -> analytic signal (Hilbert FIR) -> memory filter h
//   -> Saleh AM/AM + AM/PM on the envelope -> real IF output
void pa_model(const double in[NIF], double out[NIF]);

// Coupler attenuation + receiver noise + N-bit ADC (full scale +-1)
void adc_model(const double in[NIF], adc_t out[NIF], double atten, int bits,
               double noise_rms, unsigned int &seed);

#endif
