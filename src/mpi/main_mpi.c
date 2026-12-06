#include "common/cli.h"
#include "common/gauss_rule.h"
#include "common/integration_config.h"
#include "common/quad_kernels.h"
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
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule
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
    int start = 0;
    int end = 0;
    int step = 0;
    double global_total = 0.0;

    if (strategy == STRATEGY_BLOCK) {
        int base = num_panels / comm_size;
        int rem = num_panels % comm_size;
        int local_n = base + (rank < rem ? 1 : 0);

        step = 1;
        start = rank * base + (rank < rem ? rank : rem);
        end = start + local_n;
    } else {
        start = rank;
        end = num_panels;
        step = comm_size;
    }

    double h = (b - a) / (double)num_panels;
    double half_h = 0.5 * h;
    double local_total = 0.0;
    double remainder = 0.0;
    for (int i = start; i < end; i += step) {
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
