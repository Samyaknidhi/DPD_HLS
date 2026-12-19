// =============================================================================
//  dpd_estimate.h -- shared definitions of the ILA coefficient estimator
//
//  Compile-time options (set with -D in the cflags of run_hls.tcl):
//    DPD_ORTHO   1 (default): estimate in an orthogonal-polynomial basis with
//                difference-form memory taps (well conditioned);
//                0: plain power-series basis x|x|^k (badly conditioned)
//    EST_DOUBLE  0 (default): single-precision float estimator
//                1: double-precision estimator
//
//  The predistorter (dpd_forward.cpp) always uses the power-series form;
//  the estimator maps its solution back to that form with a constant matrix,
//  so the choice of basis costs nothing in the forward path.
// =============================================================================
#ifndef DPD_ESTIMATE_H
#define DPD_ESTIMATE_H

#include "dpd_params.h"

#ifndef DPD_ORTHO
#define DPD_ORTHO 1
#endif
#ifndef EST_DOUBLE
#define EST_DOUBLE 0
#endif

#if EST_DOUBLE
typedef double est_t;
#else
typedef float est_t;
#endif

// amplitude scale of the orthogonal polynomials: they are orthogonal for |x/A|
// uniformly distributed on [0,1]; A ~ 0.9 * peak |x| gives the best conditioning
#define ORTHO_A 0.35

// Solver for the column-normalised normal equations  R c = p  (R Hermitian,
// upper triangle stored, unit diagonal).  c0 is the current solution in the same
// coordinates (used by iterative solvers as a warm start).
//   solver_ls.cpp  : Cholesky factorisation (exact least squares)
//   solver_mde.cpp : Modified Differential Evolution
void dpd_solve(est_t R_r[DPD_P][DPD_P], est_t R_i[DPD_P][DPD_P],
               const est_t p_r[DPD_P], const est_t p_i[DPD_P],
               const est_t c0_r[DPD_P], const est_t c0_i[DPD_P],
               est_t c_r[DPD_P], est_t c_i[DPD_P]);

#endif
