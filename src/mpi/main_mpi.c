#include "common/cli.h"
#include "common/gauss_rule.h"
#include "common/integration_config.h"
#include "common/quad_kernels.h"
#include <mpi.h>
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
