// =============================================================================
//  dpd_params.h  --  system-wide constants and fixed-point types
//
//  Signal chain (one frame per call, see dpd_top.cpp):
//
//   bytes -> 16-QAM mapper -> RRC pulse shaping (x8) -> DPD f(.) -> DUC (x4, fs/4 IF)
//         -> [DAC -> PA -> coupler -> ADC]   (analog models, test bench only)
//         -> DDC (/4) -> delay alignment -> ILA least-squares estimator -> DPD coeffs
// =============================================================================
#ifndef DPD_PARAMS_H
#define DPD_PARAMS_H

#include <ap_int.h>
#include <ap_fixed.h>

// ---------------- frame / rate parameters ----------------
#define NSYM            512                 // 16-QAM symbols per frame
#define BITS_PER_SYM    4
#define NBYTES          (NSYM * BITS_PER_SYM / 8)   // 256 input bytes per frame
#define SPS             8                   // baseband samples per symbol
#define NBB             (NSYM * SPS)        // 4096 baseband samples per frame
#define L_IF            4                   // DUC interpolation / DDC decimation factor
#define NIF             (NBB * L_IF)        // 16384 IF (DAC/ADC) samples per frame

// ---------------- filters / NCO ----------------
#define RRC_TAPS        97                  // RRC, beta 0.25, span 12 symbols
#define RRC_PHASE_TAPS  13                  // ceil(97 / 8)
#define LPF_TAPS        65                  // DUC/DDC low-pass (group delay 32 IF = 8 BB samples)
#define LPF_PHASE_TAPS  17                  // ceil(65 / 4)
#define NCO_LUT_BITS    10
#define NCO_LUT_SIZE    (1 << NCO_LUT_BITS)
#define IF_FCW          0x40000000u         // IF carrier = fs_if / 4

// ---------------- DPD (memory polynomial) ----------------
//  z(n) = sum_{m=0}^{M-1} sum_{k=0}^{K-1} w[m*K+k] * x(n-m) * |x(n-m)|^k
#define DPD_K           5                   // nonlinearity order (1..5, odd and even)
#define DPD_M           3                   // memory depth
#define DPD_P           (DPD_K * DPD_M)     // 15 complex coefficients
#define MAX_LAG         48                  // loop delay search range (BB samples)
#define EST_SKIP        160                 // frame-edge samples excluded from estimation
#define ILA_DAMPING     0.75f               // w <- w + damping*(w_LS - w)
#define LS_REG          1e-6f               // relative Tikhonov regularisation (LS solver)

// ---------------- Modified Differential Evolution (MDE solver) ----------------
#define MDE_NP          30                  // population size
#define MDE_GEN         2000                // generations per ILA iteration
#define MDE_INIT_SPREAD 0.25                // initial spread around the current solution

// ---------------- operating modes of dpd_top ----------------
#define MODE_TX_BYPASS  0   // transmit one frame, DPD bypassed (z = x)
#define MODE_TX_DPD     1   // transmit one frame through the predistorter
#define MODE_ADAPT      2   // receive the feedback frame and update coefficients (ILA)
#define MODE_RESET      3   // coefficients <- identity, forget gain/delay

// ---------------- fixed-point types ----------------
typedef ap_fixed<18, 2>                  coef_t;   // filter taps / NCO LUT (|v| < 2)
typedef ap_fixed<24, 4, AP_RND, AP_SAT>  bb_t;     // baseband I/Q samples (|v| < 8)
typedef ap_fixed<25, 1, AP_RND, AP_SAT>  basis_t;  // DPD basis functions x|x|^k (|v| < 1)
typedef ap_ufixed<22, 1>                 mag_t;    // |x|
typedef ap_fixed<18, 7, AP_RND, AP_SAT>  dpdc_t;   // DPD coefficients (|v| < 64)
                                                   // 25x18 bit products -> one DSP48 each
typedef ap_fixed<48, 12>                 acc_t;    // MAC accumulators
typedef ap_fixed<16, 1, AP_RND, AP_SAT>  dac_t;    // 16-bit word to DAC, full scale +-1
typedef ap_fixed<16, 1>                  adc_t;    // 16-bit word from ADC, full scale +-1
typedef ap_ufixed<16, 1>                 gain_t;   // transmit gain (sets PA drive level)
typedef ap_uint<32>                      phase_t;  // NCO phase accumulator

// ---------------- cheap fixed <-> float conversion ----------------
// Converting through the raw integer bits uses the shareable sitofp/fptosi cores
// instead of a wide custom shifter at every conversion site.
static inline float bb2f(bb_t v)
{
#pragma HLS INLINE
    ap_int<24> r;
    r.range(23, 0) = v.range(23, 0);
    return (float)r.to_int() * (1.0f / 1048576.0f);          // 2^-20
}
static inline float c2f(dpdc_t v)
{
#pragma HLS INLINE
    ap_int<18> r;
    r.range(17, 0) = v.range(17, 0);
    return (float)r.to_int() * (1.0f / 2048.0f);             // 2^-11
}
static inline dpdc_t f2c(float f)
{
#pragma HLS INLINE
    float s = f * 2048.0f;
    s += (s >= 0.0f) ? 0.5f : -0.5f;
    if (s >  131071.0f) s =  131071.0f;                      // saturate to 18 bits
    if (s < -131072.0f) s = -131072.0f;
    ap_int<18> r = (int)s;
    dpdc_t v;
    v.range(17, 0) = r.range(17, 0);
    return v;
}

// top-level function (synthesis top)
void dpd_top(
    int     mode,
    gain_t  tx_gain,
    ap_uint<8> tx_bytes[NBYTES],
    dac_t   dac_out[NIF],
    adc_t   adc_in[NIF],
#ifndef DPD_BOARD   // board build (DPD_BOARD): no waveform monitors, saves ~18 BRAM36
    bb_t    mon_x_i[NBB], bb_t mon_x_q[NBB],     // pulse-shaped input  x(n)
    bb_t    mon_z_i[NBB], bb_t mon_z_q[NBB],     // predistorter output z(n) (PA input)
    bb_t    mon_y_i[NBB], bb_t mon_y_q[NBB],     // DDC feedback        y(n) (PA output)
#endif
    float   mon_coef[2 * DPD_P],                 // DPD coefficients (re, im interleaved)
    float   mon_stat[4]                          // delay, G_re, G_im, valid
);

// sub-blocks (each in its own .cpp)
void qam16_mapper(const ap_uint<8> bytes[NBYTES], bb_t sym_i[NSYM], bb_t sym_q[NSYM]);
void pulse_shape(const bb_t sym_i[NSYM], const bb_t sym_q[NSYM], gain_t gain,
                 bb_t x_i[NBB], bb_t x_q[NBB]);
void dpd_forward(const bb_t x_i[NBB], const bb_t x_q[NBB],
                 const dpdc_t w_r[DPD_P], const dpdc_t w_i[DPD_P],
                 bb_t z_i[NBB], bb_t z_q[NBB]);
void duc(const bb_t z_i[NBB], const bb_t z_q[NBB], dac_t if_out[NIF]);
void ddc(const adc_t if_in[NIF], bb_t y_i[NBB], bb_t y_q[NBB]);
void dpd_estimate(const bb_t z_i[NBB], const bb_t z_q[NBB],
                  const bb_t y_i[NBB], const bb_t y_q[NBB],
                  dpdc_t w_r[DPD_P], dpdc_t w_i[DPD_P],
                  bool &gain_valid, float &g_r, float &g_i, int &delay);

#endif
