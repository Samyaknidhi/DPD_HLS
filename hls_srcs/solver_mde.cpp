// =============================================================================
//  solver_mde.cpp -- Modified Differential Evolution solution of the
//  post-distorter fit, using the same normal equations as the LS solver:
//
//      cost(c) = c^H R c - 2 Re(c^H p)   ( = frame MSE - const, exact )
//
//  so each fitness evaluation costs P^2 MACs instead of a pass over the frame.
//  The search runs on the CORRECTION e = c - c0 around the current solution:
//      cost(c0 + e) - cost(c0) = e^H R e + 2 Re(e^H g),   g = R c0 - p
//  This avoids the catastrophic cancellation of evaluating c^H R c - 2Re(c^H p)
//  directly, which in single precision makes the selection step unreliable.
//  Modifications to classic DE (Storn & Price):
//    - population warm-started around the current solution c0 (elitist seed)
//      and searching the correction e = c - c0
//    - mutation DE/current-to-best/1:  c_i + F (c_best - c_i) + F (c_r1 - c_r2)
//    - binomial crossover, greedy selection
//    - self-adaptive F and CR per individual (jDE, Brest et al. 2006)
// =============================================================================
#include "dpd_estimate.h"
#include <cmath>

// uniform random number in [0,1) from a 32-bit xorshift generator
static est_t mde_rand(ap_uint<32> &st)
{
#pragma HLS INLINE
    ap_uint<32> x = st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    st = x;
    return (est_t)(int)(x >> 8) * (est_t)(1.0 / 16777216.0);
}

static int mde_index(ap_uint<32> &st)
{
#pragma HLS INLINE
    return (int)(mde_rand(st) * MDE_NP) % MDE_NP;
}

// relative cost of a correction e:  e^H R e + 2 Re(e^H g), R Hermitian (upper triangle)
static est_t mde_cost(const est_t v_r[DPD_P], const est_t v_i[DPD_P],
                      est_t R_r[DPD_P][DPD_P], est_t R_i[DPD_P][DPD_P],
                      const est_t g_r[DPD_P], const est_t g_i[DPD_P])
{
#pragma HLS INLINE
    est_t J = 0;
COST_A:
    for (int a = 0; a < DPD_P; a++) {
        J += R_r[a][a] * (v_r[a] * v_r[a] + v_i[a] * v_i[a]);
        J += 2 * (v_r[a] * g_r[a] + v_i[a] * g_i[a]);
    COST_B:
        for (int b = a + 1; b < DPD_P; b++) {
#pragma HLS PIPELINE
            // 2 Re( conj(v_a) R_ab v_b )
            est_t tr = R_r[a][b] * v_r[b] - R_i[a][b] * v_i[b];
            est_t ti = R_r[a][b] * v_i[b] + R_i[a][b] * v_r[b];
            J += 2 * (v_r[a] * tr + v_i[a] * ti);
        }
    }
    return J;
}

void dpd_solve(est_t R_r[DPD_P][DPD_P], est_t R_i[DPD_P][DPD_P],
               const est_t p_r[DPD_P], const est_t p_i[DPD_P],
               const est_t c0_r[DPD_P], const est_t c0_i[DPD_P],
               est_t c_r[DPD_P], est_t c_i[DPD_P])
{
    static ap_uint<32> rng = 0x2545F491u;          // xorshift32 state (persists)

    est_t pop_r[MDE_NP][DPD_P], pop_i[MDE_NP][DPD_P];
    est_t Fi[MDE_NP], CRi[MDE_NP], fit[MDE_NP];
    est_t tr_r[DPD_P], tr_i[DPD_P];

    // gradient at the current solution: g = R c0 - p  (R Hermitian, upper triangle)
    est_t g_r[DPD_P], g_i[DPD_P];
GRAD:
    for (int a = 0; a < DPD_P; a++) {
        est_t sr = -p_r[a], si = -p_i[a];
        for (int b = 0; b < DPD_P; b++) {
            est_t rr, ri;
            if (b >= a) { rr = R_r[a][b]; ri =  R_i[a][b]; }
            else        { rr = R_r[b][a]; ri = -R_i[b][a]; }
            sr += rr * c0_r[b] - ri * c0_i[b];
            si += rr * c0_i[b] + ri * c0_r[b];
        }
        g_r[a] = sr;
        g_i[a] = si;
    }

    // initial spread relative to the size of the current solution
    est_t vmax = 0;
    for (int a = 0; a < DPD_P; a++) {
        est_t m = std::fabs(c0_r[a]) + std::fabs(c0_i[a]);
        if (m > vmax) vmax = m;
    }
    const est_t spread = (est_t)MDE_INIT_SPREAD * vmax;

INIT_POP:
    for (int i = 0; i < MDE_NP; i++) {
        for (int a = 0; a < DPD_P; a++) {
            if (i == 0) {                              // elitist seed: no correction
                pop_r[i][a] = 0;
                pop_i[i][a] = 0;
            } else {
                pop_r[i][a] = spread * (2 * mde_rand(rng) - 1);
                pop_i[i][a] = spread * (2 * mde_rand(rng) - 1);
            }
        }
        Fi[i]  = (est_t)0.5;
        CRi[i] = (est_t)0.9;
        fit[i] = mde_cost(pop_r[i], pop_i[i], R_r, R_i, g_r, g_i);
    }

    int ibest = 0;
    for (int i = 1; i < MDE_NP; i++) if (fit[i] < fit[ibest]) ibest = i;

GEN_LOOP:
    for (int g = 0; g < MDE_GEN; g++) {
    IND_LOOP:
        for (int i = 0; i < MDE_NP; i++) {
            // jDE self-adaptation of the control parameters
            est_t F  = (mde_rand(rng) < (est_t)0.1) ? (est_t)0.1 + (est_t)0.9 * mde_rand(rng) : Fi[i];
            est_t CR = (mde_rand(rng) < (est_t)0.1) ? mde_rand(rng) : CRi[i];

            int r1, r2;
            do { r1 = mde_index(rng); } while (r1 == i);
            do { r2 = mde_index(rng); } while (r2 == i || r2 == r1);
            int jrand = (int)(mde_rand(rng) * DPD_P) % DPD_P;

            // DE/current-to-best/1 + binomial crossover (complex genes)
        MUTATE:
            for (int a = 0; a < DPD_P; a++) {
                if (a == jrand || mde_rand(rng) < CR) {
                    tr_r[a] = pop_r[i][a] + F * (pop_r[ibest][a] - pop_r[i][a]) + F * (pop_r[r1][a] - pop_r[r2][a]);
                    tr_i[a] = pop_i[i][a] + F * (pop_i[ibest][a] - pop_i[i][a]) + F * (pop_i[r1][a] - pop_i[r2][a]);
                } else {
                    tr_r[a] = pop_r[i][a];
                    tr_i[a] = pop_i[i][a];
                }
            }

            // greedy selection
            est_t ft = mde_cost(tr_r, tr_i, R_r, R_i, g_r, g_i);
            if (ft <= fit[i]) {
                for (int a = 0; a < DPD_P; a++) { pop_r[i][a] = tr_r[a]; pop_i[i][a] = tr_i[a]; }
                fit[i] = ft;
                Fi[i] = F;
                CRi[i] = CR;
                if (ft < fit[ibest]) ibest = i;
            }
        }
    }

OUT:
    for (int a = 0; a < DPD_P; a++) { c_r[a] = c0_r[a] + pop_r[ibest][a]; c_i[a] = c0_i[a] + pop_i[ibest][a]; }
}
