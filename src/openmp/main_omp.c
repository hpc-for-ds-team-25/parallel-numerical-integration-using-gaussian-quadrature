#include <omp.h>
#include <stdio.h>

#include "common/gauss_rule.h"
#include "common/integration_config.h"
#include "common/partition.h"
#include "common/quad_kernels.h"

double integrate_1d_composite_coarse(
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
);

double integrate_1d_composite_fine(
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
);

double integrate_3d_composite_coarse(
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
);

double integrate_3d_composite_fine(
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
);

int main (int argc, char** argv) {

    return 0;
}

double integrate_1d_composite_coarse(
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    double global_total = 0.0;
    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;

#pragma omp parallel default(none) shared(func, a, h, half_h, num_panels, rule, strategy) reduction(+:global_total)
    {
        int thread_id = omp_get_thread_num();
        int thread_count = omp_get_num_threads();

        long long start, end, step;

        compute_static_range(
            num_panels, thread_id, thread_count, strategy, &start, &end, &step
        );


        double local_total = 0.0;
        double remainder = 0.0;
        for (long long i = start; i < end; i += step) {
            double mid = a + i * h + half_h;
            double panel_area = eval_panel_1d_mid(func, mid, half_h, rule);
            double y = panel_area - remainder;
            double t = local_total + y;
            remainder = (t - local_total) - y;
            local_total = t;
        }

        global_total += local_total;
    }

    return global_total;
}

double integrate_1d_composite_fine(
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
) {
    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
    double total = 0.0;

#pragma omp parallel for default(none) shared(func, rule, a, h, half_h, num_panels) reduction(+:total) schedule(runtime)
    for (long long i = 0; i < num_panels; ++i) {
        double mid = a + i * h + half_h;
        total += eval_panel_1d_mid(func, mid, half_h, rule);
    }

    return total;
}

double integrate_3d_composite_coarse(
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    double global_total = 0.0;

    long long m2 = num_panels * num_panels;
    long long total_cells = m2 * num_panels;

    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;

#pragma omp parallel default(none) shared(total_cells, strategy, h, half_h, num_panels, a, func, rule, m2) \
reduction(+:global_total)
{
    long long start, end, step;
    int thread_id = omp_get_thread_num();
    int thread_count = omp_get_num_threads();

    compute_static_range(
        total_cells, thread_id, thread_count, strategy, &start, &end, &step
    );

    double cell_scale = half_h * half_h * half_h;
    double local_total = 0.0;
    double remainder = 0.0;

    for (long long idx = start; idx < end; idx += step) {
        long long kx = idx / m2;
        long long ky = (idx / num_panels) % num_panels;
        long long kz = idx % num_panels;

        double mx = a + kx * h + half_h;
        double my = a + ky * h + half_h;
        double mz = a + kz * h + half_h;

        double cell_vol = eval_cell_3d(func, mx, my, mz, half_h, cell_scale, rule);
        double cy = cell_vol - remainder;
        double ct = local_total + cy;
        remainder = (ct - local_total) - cy;
        local_total = ct;
    }

    global_total += local_total;
}

    return global_total;
}

double integrate_3d_composite_fine(
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
) {
    double global_total = 0.0;

    long long m2 = num_panels * num_panels;
    long long total_cells = m2 * num_panels;

    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
    double cell_scale = half_h * half_h * half_h;

#pragma omp parallel for default(none) shared(total_cells, m2, a, h, half_h, func, cell_scale, rule, num_panels) \
reduction(+:global_total) schedule(runtime)
    for (long long idx = 0; idx < total_cells; ++idx) {
        long long kx = idx / m2;
        long long ky = (idx / num_panels) % num_panels;
        long long kz = idx % num_panels;

        double mx = a + kx * h + half_h;
        double my = a + ky * h + half_h;
        double mz = a + kz * h + half_h;

        global_total += eval_cell_3d(func, mx, my, mz, half_h, cell_scale, rule);
    }

    return global_total;
}
