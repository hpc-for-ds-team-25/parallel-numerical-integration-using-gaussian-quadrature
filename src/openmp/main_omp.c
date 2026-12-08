#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/adaptive_panel.h"
#include "common/cli.h"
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

double integrate_1d_adaptive_coarse(
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule,
    ParallelStrategy strategy
);

double integrate_1d_adaptive_fine(
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule
);

int main(int argc, char** argv) {
    IntegrationConfig cfg;
    int cli_status = parse_cli(argc, argv, &cfg);
    if (cli_status != 0) {
        return cli_status > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    if (cfg.strategy == STRATEGY_MASTER_WORKER) {
        fprintf(stderr, "Error: --strategy mw is only supported in Pure MPI\n");
        return EXIT_FAILURE;
    }

    if (cfg.mode == MODE_3D &&
        cfg.subintervals_count > LLONG_MAX / cfg.subintervals_count / cfg.subintervals_count) {
        fprintf(stderr, "Error: 3D total cell count overflows 64-bit integer\n");
        return EXIT_FAILURE;
    }

    const Integrand1D* integ_1d = NULL;
    const Integrand3D* integ_3d = NULL;
    const char* func_name = NULL;
    double exact_value = 0.0;

    if (cfg.mode == MODE_3D) {
        integ_3d = get_integrand_3d(cfg.function_id);
        func_name = integ_3d->name;
        exact_value = integ_3d->exact_value;
    } else {
        integ_1d = get_integrand_1d(cfg.function_id);
        func_name = integ_1d->name;
        exact_value = integ_1d->exact_value;
    }

    int num_threads = 1;
    #pragma omp parallel default(none) shared(num_threads)
    {
        #pragma omp single
        num_threads = omp_get_num_threads();
    }

    char impl_name[32];
    snprintf(impl_name, sizeof(impl_name), "omp_%s", parallel_strategy_name(cfg.strategy));

    if (cfg.print_header) {
        print_csv_header();
    }

    for (int run = 1; run <= cfg.repeats; ++run) {
        GaussRule rule;
        double t0 = omp_get_wtime();
        gauss_rule_init(&rule, cfg.order);
        double t1 = omp_get_wtime();

        double result = 0.0;
        if (cfg.mode == MODE_1D) {
            if (cfg.strategy == STRATEGY_FINE) {
                result = integrate_1d_composite_fine(
                    integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule
                );
            } else {
                result = integrate_1d_composite_coarse(
                    integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
                );
            }
        } else if (cfg.mode == MODE_3D) {
            if (cfg.strategy == STRATEGY_FINE) {
                result = integrate_3d_composite_fine(
                    integ_3d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule
                );
            } else {
                result = integrate_3d_composite_coarse(
                    integ_3d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
                );
            }
        } else {
            if (cfg.strategy == STRATEGY_FINE) {
                result = integrate_1d_adaptive_fine(
                    integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count,
                    cfg.tol, cfg.max_depth, &rule
                );
            } else {
                result = integrate_1d_adaptive_coarse(
                    integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count,
                    cfg.tol, cfg.max_depth, &rule, cfg.strategy
                );
            }
        }
        double t2 = omp_get_wtime();

        double abs_error = fabs(result - exact_value);
        print_csv_row(
            impl_name, &cfg, func_name, 1, num_threads, run,
            t1 - t0, t2 - t1, result, abs_error
        );

        gauss_rule_free(&rule);
    }

    return EXIT_SUCCESS;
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

    #pragma omp parallel default(none) \
        shared(func, a, h, half_h, num_panels, rule, strategy) \
        reduction(+:global_total)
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

    #pragma omp parallel for default(none) \
        shared(func, rule, a, h, half_h, num_panels) \
        reduction(+:total) schedule(runtime)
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

    #pragma omp parallel default(none) \
        shared(total_cells, strategy, h, half_h, num_panels, a, func, rule, m2) \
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

    #pragma omp parallel for default(none) \
        shared(total_cells, m2, a, h, half_h, func, cell_scale, rule, num_panels) \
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

double integrate_1d_adaptive_coarse(
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    double global_total = 0.0;
    double h = (b - a) / (double)initial_panels;
    double inv_domain = 1.0 / (b - a);

    #pragma omp parallel default(none) \
        shared(func, a, b, h, inv_domain, initial_panels, tol, max_depth, rule, strategy) \
        reduction(+:global_total)
    {
        int thread_id = omp_get_thread_num();
        int thread_count = omp_get_num_threads();
        long long start, end, step;
        compute_static_range(
            initial_panels, thread_id, thread_count, strategy, &start, &end, &step
        );

        AdaptiveStack stack;
        adaptive_stack_init(&stack, (size_t)max_depth + 8);

        double local_total = 0.0;
        double remainder = 0.0;
        for (long long k = start; k < end; k += step) {
            double l = a + k * h;
            double r = (k == initial_panels - 1) ? b : (a + (k + 1) * h);
            double panel_val = eval_adaptive_panel(
                func, &stack, l, r, tol, inv_domain, max_depth, rule
            );
            double y = panel_val - remainder;
            double t = local_total + y;
            remainder = (t - local_total) - y;
            local_total = t;
        }

        adaptive_stack_free(&stack);
        global_total += local_total;
    }

    return global_total;
}

double integrate_1d_adaptive_fine(
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule
) {
    double global_total = 0.0;
    double h = (b - a) / (double)initial_panels;
    double inv_domain = 1.0 / (b - a);

    #pragma omp parallel default(none) \
        shared(func, a, b, h, inv_domain, initial_panels, tol, max_depth, rule) \
        reduction(+:global_total)
    {
        AdaptiveStack stack;
        adaptive_stack_init(&stack, (size_t)max_depth + 8);

        #pragma omp for schedule(runtime)
        for (long long k = 0; k < initial_panels; ++k) {
            double l = a + k * h;
            double r = (k == initial_panels - 1) ? b : (a + (k + 1) * h);
            global_total += eval_adaptive_panel(
                func, &stack, l, r, tol, inv_domain, max_depth, rule
            );
        }

        adaptive_stack_free(&stack);
    }

    return global_total;
}
