#ifndef QUAD_KERNELS_H
#define QUAD_KERNELS_H

#include "common/gauss_rule.h"
#include "common/integrands.h"

static inline double eval_panel_1d_mid(
    Integrand1DFn func,
    double mid,
    double half_h,
    const GaussRule* rule
) {
    double sum = 0.0;
    for (int k = 0; k < rule->order; ++k) {
        double x = mid + half_h * rule->nodes[k];
        sum += rule->weights[k] * func(x);
    }
    return half_h * sum;
}

static inline double eval_panel_1d(
    Integrand1DFn func,
    double left,
    double right,
    const GaussRule* rule
) {
    return eval_panel_1d_mid(func, 0.5 * (left + right), 0.5 * (right - left), rule);
}

static inline double eval_cell_3d(
    Integrand3DFn func,
    double mx,
    double my,
    double mz,
    double half_h,
    double cell_scale,
    const GaussRule* rule
) {
    double cell_sum = 0.0;
    for (int ix = 0; ix < rule->order; ++ix) {
        double x = mx + half_h * rule->nodes[ix];
        double wx = rule->weights[ix];
        for (int iy = 0; iy < rule->order; ++iy) {
            double y = my + half_h * rule->nodes[iy];
            double wxy = wx * rule->weights[iy];
            for (int iz = 0; iz < rule->order; ++iz) {
                double z = mz + half_h * rule->nodes[iz];
                cell_sum += wxy * rule->weights[iz] * func(x, y, z);
            }
        }
    }
    return cell_scale * cell_sum;
}

#endif
