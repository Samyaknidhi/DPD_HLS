// =============================================================================
//  solver_ls.cpp -- least-squares solution of the normal equations R c = p
//  by complex Cholesky factorisation R = L L^H (R Hermitian, upper triangle
//  stored, unit diagonal after column scaling) and two triangular solves.
// =============================================================================
#include "dpd_estimate.h"
#include <cmath>

void dpd_solve(est_t R_r[DPD_P][DPD_P], est_t R_i[DPD_P][DPD_P],
               const est_t p_r[DPD_P], const est_t p_i[DPD_P],
               const est_t c0_r[DPD_P], const est_t c0_i[DPD_P],
               est_t c_r[DPD_P], est_t c_i[DPD_P])
{
    (void)c0_r; (void)c0_i;                  // direct solver: no warm start needed

    est_t L_r[DPD_P][DPD_P], L_i[DPD_P][DPD_P];
CHOL_J:
    for (int j = 0; j < DPD_P; j++) {
        est_t dsum = R_r[j][j] + (est_t)LS_REG;   // relative Tikhonov regularisation
        for (int k = 0; k < j; k++) dsum -= L_r[j][k] * L_r[j][k] + L_i[j][k] * L_i[j][k];
        est_t ljj = std::sqrt(dsum > (est_t)1e-30 ? dsum : (est_t)1e-30);
        L_r[j][j] = ljj; L_i[j][j] = 0;
    CHOL_I:
        for (int i = j + 1; i < DPD_P; i++) {
            // R[i][j] = conj(R[j][i]) (only the upper triangle is stored)
            est_t sr = R_r[j][i], si = -R_i[j][i];
            for (int k = 0; k < j; k++) {
                // - L[i][k] * conj(L[j][k])
                sr -= L_r[i][k] * L_r[j][k] + L_i[i][k] * L_i[j][k];
                si -= L_i[i][k] * L_r[j][k] - L_r[i][k] * L_i[j][k];
            }
            L_r[i][j] = sr / ljj;
            L_i[i][j] = si / ljj;
        }
    }
    // forward substitution  L v = p
    est_t v_r[DPD_P], v_i[DPD_P];
FWD:
    for (int i = 0; i < DPD_P; i++) {
        est_t sr = p_r[i], si = p_i[i];
        for (int k = 0; k < i; k++) {
            sr -= L_r[i][k] * v_r[k] - L_i[i][k] * v_i[k];
            si -= L_r[i][k] * v_i[k] + L_i[i][k] * v_r[k];
        }
        v_r[i] = sr / L_r[i][i];
        v_i[i] = si / L_r[i][i];
    }
    // back substitution  L^H c = v
BWD:
    for (int i = DPD_P - 1; i >= 0; i--) {
        est_t sr = v_r[i], si = v_i[i];
        for (int k = i + 1; k < DPD_P; k++) {
            // (L^H)[i][k] = conj(L[k][i])
            sr -= L_r[k][i] * c_r[k] + L_i[k][i] * c_i[k];
            si -= L_r[k][i] * c_i[k] - L_i[k][i] * c_r[k];
        }
        c_r[i] = sr / L_r[i][i];
        c_i[i] = si / L_r[i][i];
    }
}
