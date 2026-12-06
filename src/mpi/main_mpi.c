#include "common/cli.h"
#include "common/gauss_rule.h"
#include "common/integration_config.h"
#include "common/quad_kernels.h"
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>


double integrate_1d_composite(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    const ParallelStrategy strategy
);

double integrate_3d_composite(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    const ParallelStrategy strategy
);

double integrate_1d_adaptive(
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    const GaussRule* rule
);

void compute_static_range(
    long long total_items,
    int rank,
    int comm_size,
    ParallelStrategy strategy,
    long long *start,
    long long *end,
    long long *step
);

int main (int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    int comm_size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

    IntegrationConfig cfg;
    int ret = parse_cli(argc, argv, &cfg);
    if (ret != 0) {
        MPI_Finalize();
        return ret > 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    if (cfg.mode == MODE_ADAPTIVE || cfg.strategy == STRATEGY_MASTER_WORKER) {
        fprintf(stderr, "Error: selected mode or stragegy is not supported\n");
        return 1;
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

    if (cfg.print_header) {
        print_csv_header();
    }

    for (int run = 1; run <= cfg.repeats; ++run) {
            GaussRule rule;
            double t_eval_global = 0.0;
            double t_nodes_global = 0.0;

            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            gauss_rule_init(&rule, cfg.order);
            double t1 = MPI_Wtime();


            MPI_Barrier(MPI_COMM_WORLD);
            double t2 = MPI_Wtime();
            double result = 0.0;
            if (cfg.mode == MODE_1D) {
                result = integrate_1d_composite(
                    rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
                );
            } else if (cfg.mode == MODE_3D) {
                result = integrate_3d_composite(
                    rank, comm_size, integ_3d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
                );
            }
            /*
            else {
                result = integrate_1d_adaptive(
                    integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count,
                    cfg.tol, cfg.max_depth, &rule
                );
            }
            */

            double t3 = MPI_Wtime();
            double t_nodes_local = t1 - t0;
            double t_eval_local = t3 - t2;

            MPI_Reduce(
                &t_nodes_local,
                &t_nodes_global,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                0,
                MPI_COMM_WORLD
            );

            MPI_Reduce(
                &t_eval_local,
                &t_eval_global,
                1,
                MPI_DOUBLE,
                MPI_MAX,
                0,
                MPI_COMM_WORLD
            );

            double abs_error = fabs(result - exact_value);
            const char* impl_name = cfg.strategy == STRATEGY_BLOCK ? "mpi_block":"mpi_cyclic";
            print_csv_row(impl_name, &cfg, func_name, comm_size, 1, run, t_nodes_global, t_eval_global, result, abs_error);

            gauss_rule_free(&rule);
        }



    MPI_Finalize();
    return 0;
}

double integrate_1d_composite(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    const ParallelStrategy strategy
) {
    long long start, end, step;
    double global_total = 0.0;

   compute_static_range(
       num_panels, rank, comm_size, strategy, &start, &end, &step
   );

    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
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

    MPI_Reduce(&local_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

double integrate_3d_composite(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    const ParallelStrategy strategy
) {
    long long start, end, step;
    double global_total = 0.0;

    long long m2 = num_panels * num_panels;
    long long total_cells = m2 * num_panels;


    compute_static_range(
        total_cells, rank, comm_size, strategy, &start, &end, &step
    );

    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
    double cell_scale = half_h * half_h * half_h;
    double local_total = 0.0;
    double remainder = 0.0;

    for (long long idx = start; idx < end; idx += step) {
        long long kx = idx / (num_panels * num_panels);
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

    MPI_Reduce(&local_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

void compute_static_range(
    long long total_items,
    int rank,
    int comm_size,
    ParallelStrategy strategy,
    long long *start,
    long long *end,
    long long *step
) {
    if (strategy == STRATEGY_BLOCK) {
        long long base = total_items / comm_size;
        long long rem = total_items% comm_size;
        long long local_n = base + (rank < rem ? 1 : 0);

        *step = 1;
        *start = rank * base + (rank < rem ? rank : rem);
        *end = *start + local_n;
        return;
    }

    *step = comm_size;
    *start = rank;
    *end = total_items;
}
