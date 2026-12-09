#include "common/gauss_rule.h"
#include "common/integrands.h"
#include "common/integration_config.h"
#include "common/partition.h"
#include "common/quad_kernels.h"
#include <omp.h>
#include <mpi.h>
#include <stdio.h>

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

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    if (provided < MPI_THREAD_FUNNELED) {
        printf("MPI does not support funneled thread mode\n");
        MPI_Finalize();
        return 1;
    }

    int rank;
    int comm_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);




    MPI_Finalize();
    return 0;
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
