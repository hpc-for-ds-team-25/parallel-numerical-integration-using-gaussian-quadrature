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

double integrate_3d_composite(
    int rank,
    int comm_size,
    Integrand3DFn func,
    double a,
    double b,
    long long num_panels,
    const GaussRule* rule,
    ParallelStrategy strategy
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
    return 1;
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

    #pragma omp parallel default(none) shared(num_panels, a, b, func, rule, start, end, strategy) reduction(+:rank_total)
    {
        long long t_start, t_end, t_step;
        int t_id = omp_get_thread_num();
        int t_count = omp_get_num_threads();

        compute_static_range(
            end - start, t_id, t_count, strategy, &t_start, &t_end, &t_step
        );

        double h = (b - a) / (double)num_panels;
        double half_h = 0.5 * h;
        double local_total = 0.0;
        double remainder = 0.0;
        for (long long i = t_start; i < t_end; i += t_step) {
            double mid = a + i * h + half_h;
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
