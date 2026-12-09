#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/adaptive_panel.h"
#include "common/cli.h"
#include "common/gauss_rule.h"
#include "common/integrands.h"
#include "common/integration_config.h"
#include "common/partition.h"
#include "common/quad_kernels.h"

double integrate_1d_composite_coarse(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
);

double integrate_1d_composite_fine(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
);

double integrate_3d_composite_coarse(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
);

double integrate_3d_composite_fine(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
);

double integrate_1d_adaptive_coarse(
    int rank,
    int comm_size,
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
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule
);

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int comm_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) {
            fprintf(stderr, "Error: MPI does not support MPI_THREAD_FUNNELED\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    IntegrationConfig cfg;
    int ret = 0;
    if (rank == 0) {
        ret = parse_cli(argc, argv, &cfg);
    }
    MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (ret != 0) {
        MPI_Finalize();
        return ret > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    MPI_Bcast(&cfg, (int)sizeof(cfg), MPI_BYTE, 0, MPI_COMM_WORLD);

    if (cfg.strategy == STRATEGY_MASTER_WORKER) {
        if (rank == 0) {
            fprintf(stderr, "Error: --strategy mw is only supported in Pure MPI\n");
        }
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (cfg.mode == MODE_3D &&
        cfg.subintervals_count > LLONG_MAX / cfg.subintervals_count / cfg.subintervals_count) {
        if (rank == 0) {
            fprintf(stderr, "Error: 3D total cell count overflows 64-bit integer\n");
        }
        MPI_Finalize();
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
    snprintf(impl_name, sizeof(impl_name), "hybrid_%s", parallel_strategy_name(cfg.strategy));

    if (rank == 0 && cfg.print_header) {
        print_csv_header();
    }

    for (int run = 1; run <= cfg.repeats; ++run) {
        GaussRule rule;
        double t_nodes_global = 0.0;
        double t_eval_global = 0.0;

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        gauss_rule_init(&rule, cfg.order);
        double t1 = MPI_Wtime();

        MPI_Barrier(MPI_COMM_WORLD);
        double t2 = MPI_Wtime();
        double result = 0.0;
        if (cfg.mode == MODE_1D) {
            if (cfg.strategy == STRATEGY_FINE) {
                result = integrate_1d_composite_fine(
                    rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule
                );
            } else {
                result = integrate_1d_composite_coarse(
                    rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
                );
            }
        } else if (cfg.mode == MODE_3D) {
            if (cfg.strategy == STRATEGY_FINE) {
                result = integrate_3d_composite_fine(
                    rank, comm_size, integ_3d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule
                );
            } else {
                result = integrate_3d_composite_coarse(
                    rank, comm_size, integ_3d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
                );
            }
        } else {
            if (cfg.strategy == STRATEGY_FINE) {
                result = integrate_1d_adaptive_fine(
                    rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count,
                    cfg.tol, cfg.max_depth, &rule
                );
            } else {
                result = integrate_1d_adaptive_coarse(
                    rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count,
                    cfg.tol, cfg.max_depth, &rule, cfg.strategy
                );
            }
        }
        double t3 = MPI_Wtime();

        double t_nodes_local = t1 - t0;
        double t_eval_local = t3 - t2;

        MPI_Reduce(&t_nodes_local, &t_nodes_global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_eval_local, &t_eval_global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            double abs_error = fabs(result - exact_value);
            print_csv_row(
                impl_name, &cfg, func_name, comm_size, num_threads, run,
                t_nodes_global, t_eval_global, result, abs_error
            );
        }

        gauss_rule_free(&rule);
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}

double integrate_1d_composite_coarse(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    long long start, end, step;
    double rank_total = 0.0;
    double global_total = 0.0;

    compute_static_range(
        num_panels, rank, comm_size, strategy, &start, &end, &step
    );
    long long r_count = (start < end) ? ((end - 1 - start) / step + 1) : 0;
    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;

    #pragma omp parallel default(none) shared(a, h, half_h, func, rule, start, step, r_count, strategy) reduction(+:rank_total)
    {
        long long t_start, t_end, t_step;
        int t_id = omp_get_thread_num();
        int t_count = omp_get_num_threads();

        compute_static_range(
            r_count, t_id, t_count, strategy, &t_start, &t_end, &t_step
        );

        double local_total = 0.0;
        double remainder = 0.0;
        for (long long i = t_start; i < t_end; i += t_step) {
            long long global_idx = start + i * step;
            double mid = a + global_idx * h + half_h;
            double panel_area = eval_panel_1d_mid(func, mid, half_h, rule);
            double y = panel_area - remainder;
            double t = local_total + y;
            remainder = (t - local_total) - y;
            local_total = t;
        }

        rank_total += local_total;
    }

    MPI_Reduce(&rank_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

double integrate_1d_composite_fine(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
) {
    long long start, end, step;
    double rank_total = 0.0;
    double global_total = 0.0;

    compute_static_range(
        num_panels, rank, comm_size, STRATEGY_BLOCK, &start, &end, &step
    );
    long long r_count = (start < end) ? ((end - 1 - start) / step + 1) : 0;
    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;

    #pragma omp parallel for default(none) shared(r_count, start, step, h, half_h, func, rule, a) \
    reduction(+:rank_total) schedule(runtime)
    for (long long i = 0; i < r_count; ++i) {
        long long global_idx = start + i * step;
        double mid = a + global_idx * h + half_h;
        rank_total += eval_panel_1d_mid(func, mid, half_h, rule);
    }

    MPI_Reduce(&rank_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

double integrate_3d_composite_coarse(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    long long start, end, step;
    long long m2 = num_panels * num_panels;
    long long total_cells = m2 * num_panels;

    compute_static_range(
        total_cells, rank, comm_size, strategy, &start, &end, &step
    );

    double rank_total = 0.0;
    double global_total = 0.0;
    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
    double cell_scale = half_h * half_h * half_h;
    long long r_count = (start < end) ? ((end - 1 - start) / step + 1) : 0;

    #pragma omp parallel default(none) \
        shared(strategy, h, half_h, num_panels, a, func, rule, m2, cell_scale, r_count, start, step) \
        reduction(+:rank_total)
    {
        long long t_start, t_end, t_step;
        int thread_id = omp_get_thread_num();
        int thread_count = omp_get_num_threads();

        compute_static_range(
            r_count, thread_id, thread_count, strategy, &t_start, &t_end, &t_step
        );

        double local_total = 0.0;
        double remainder = 0.0;

        for (long long idx = t_start; idx < t_end; idx += t_step) {
            long long global_idx = start + idx * step;
            long long kx = global_idx / m2;
            long long ky = (global_idx / num_panels) % num_panels;
            long long kz = global_idx % num_panels;

            double mx = a + kx * h + half_h;
            double my = a + ky * h + half_h;
            double mz = a + kz * h + half_h;

            double cell_vol = eval_cell_3d(func, mx, my, mz, half_h, cell_scale, rule);
            double cy = cell_vol - remainder;
            double ct = local_total + cy;
            remainder = (ct - local_total) - cy;
            local_total = ct;
        }

        rank_total += local_total;
    }

    MPI_Reduce(&rank_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

double integrate_3d_composite_fine(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
) {
    long long start, end, step;
    long long m2 = num_panels * num_panels;
    long long total_cells = m2 * num_panels;

    compute_static_range(
        total_cells, rank, comm_size, STRATEGY_BLOCK, &start, &end, &step
    );

    double rank_total = 0.0;
    double global_total = 0.0;
    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
    double cell_scale = half_h * half_h * half_h;
    long long r_count = (start < end) ? ((end - 1 - start) / step + 1) : 0;

    #pragma omp parallel for default(none) shared(r_count, start, step, m2, num_panels, a, h, half_h, cell_scale, func, rule) \
    reduction(+:rank_total) schedule(runtime)
    for (long long idx = 0; idx < r_count; ++idx) {
        long long global_idx = start + idx * step;
        long long kx = global_idx / m2;
        long long ky = (global_idx / num_panels) % num_panels;
        long long kz = global_idx % num_panels;

        double mx = a + kx * h + half_h;
        double my = a + ky * h + half_h;
        double mz = a + kz * h + half_h;

        rank_total += eval_cell_3d(func, mx, my, mz, half_h, cell_scale, rule);
    }

    MPI_Reduce(&rank_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

double integrate_1d_adaptive_coarse(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    long long start, end, step;
    compute_static_range(initial_panels, rank, comm_size, strategy, &start, &end, &step);
    long long r_count = (start < end) ? ((end - 1 - start) / step + 1) : 0;

    double h = (b - a) / (double)initial_panels;
    double inv_domain = 1.0 / (b - a);
    double rank_total = 0.0;

    #pragma omp parallel default(none) \
        shared(func, a, b, h, inv_domain, initial_panels, tol, max_depth, rule, start, step, r_count, strategy) \
        reduction(+:rank_total)
    {
        long long t_start, t_end, t_step;
        int t_id = omp_get_thread_num();
        int t_count = omp_get_num_threads();

        compute_static_range(r_count, t_id, t_count, strategy, &t_start, &t_end, &t_step);

        AdaptiveStack stack;
        adaptive_stack_init(&stack, (size_t)max_depth + 8);

        double local_total = 0.0;
        double remainder = 0.0;
        for (long long i = t_start; i < t_end; i += t_step) {
            long long k = start + i * step;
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
        rank_total += local_total;
    }

    double global_total = 0.0;
    MPI_Reduce(&rank_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

double integrate_1d_adaptive_fine(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule
) {
    long long start, end, step;
    compute_static_range(initial_panels, rank, comm_size, STRATEGY_CYCLIC, &start, &end, &step);
    long long r_count = (start < end) ? ((end - 1 - start) / step + 1) : 0;

    double h = (b - a) / (double)initial_panels;
    double inv_domain = 1.0 / (b - a);
    double rank_total = 0.0;

    #pragma omp parallel default(none) \
        shared(func, a, b, h, inv_domain, initial_panels, tol, max_depth, rule, start, step, r_count) \
        reduction(+:rank_total)
    {
        AdaptiveStack stack;
        adaptive_stack_init(&stack, (size_t)max_depth + 8);

        #pragma omp for schedule(runtime)
        for (long long i = 0; i < r_count; ++i) {
            long long k = start + i * step;
            double l = a + k * h;
            double r = (k == initial_panels - 1) ? b : (a + (k + 1) * h);
            rank_total += eval_adaptive_panel(
                func, &stack, l, r, tol, inv_domain, max_depth, rule
            );
        }

        adaptive_stack_free(&stack);
    }

    double global_total = 0.0;
    MPI_Reduce(&rank_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}
