// =============================================================================
//  Constellation mapper: Gray-coded 16-QAM, unit average symbol power.
//  Each byte carries two symbols: bits [7:4] -> first symbol, [3:0] -> second.
//  Within a nibble, bits [3:2] select I and bits [1:0] select Q:
//      00 -> -3,  01 -> -1,  11 -> +1,  10 -> +3      (scaled by 1/sqrt(10))
// =============================================================================
#include "dpd_params.h"

static bb_t gray_level(ap_uint<2> b)
{
#pragma HLS INLINE
    const bb_t L1 = 0.316227766;   // 1/sqrt(10)
    const bb_t L3 = 0.948683298;   // 3/sqrt(10)
    bb_t v;
    switch ((int)b) {
    case 0:  v = -L3; break;
    case 1:  v = -L1; break;
    case 3:  v =  L1; break;
    default: v =  L3; break;   // 2
    }
    return v;
}

void qam16_mapper(const ap_uint<8> bytes[NBYTES], bb_t sym_i[NSYM], bb_t sym_q[NSYM])
{
MAP_LOOP:
    for (int b = 0; b < NBYTES; b++) {
#pragma HLS PIPELINE II=2
        ap_uint<8> v = bytes[b];
        sym_i[2 * b]     = gray_level(v(7, 6));
        sym_q[2 * b]     = gray_level(v(5, 4));
        sym_i[2 * b + 1] = gray_level(v(3, 2));
        sym_q[2 * b + 1] = gray_level(v(1, 0));
    }
}
