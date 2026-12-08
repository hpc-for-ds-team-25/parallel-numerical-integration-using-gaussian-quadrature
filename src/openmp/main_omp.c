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

double integrate_3d_composite(
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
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
    double local_total = 0.0;

#pragma omp parallel for default(none) shared(func, rule, a, h, half_h, num_panels) reduction(+:total) schedule(runtime)
    for (long long i = 0; i < num_panels; ++i) {
        double mid = a + i * h + half_h;
        total += eval_panel_1d_mid(func, mid, half_h, rule);
    }

    return total;
}
