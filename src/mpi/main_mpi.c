#include "common/cli.h"
#include "common/gauss_rule.h"
#include "common/integration_config.h"
#include "common/quad_kernels.h"
#include <limits.h>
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

double integrate_1d_adaptive(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    int budget,
    const GaussRule* rule,
    ParallelStrategy strategy
);

static void compute_static_range(
    long long total_items,
    int rank,
    int comm_size,
    ParallelStrategy strategy,
    long long* start,
    long long* end,
    long long* step
);

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank;
    int comm_size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_size);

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

    if (cfg.strategy == STRATEGY_MASTER_WORKER && cfg.mode != MODE_ADAPTIVE) {
        if (rank == 0) {
            fprintf(stderr, "Error: --strategy mw is only supported with --mode adaptive\n");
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

    if (cfg.mode == MODE_ADAPTIVE && cfg.strategy == STRATEGY_MASTER_WORKER) {
        long long max_rem = (long long)(cfg.budget < cfg.max_depth ? cfg.budget : cfg.max_depth) + 1;
        if (max_rem > (INT_MAX - 1) / 4) {
            if (rank == 0) {
                fprintf(stderr, "Error: adaptive reply buffer size exceeds MPI limit\n");
            }
            MPI_Finalize();
            return EXIT_FAILURE;
        }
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

    char impl_name[32];
    snprintf(impl_name, sizeof(impl_name), "mpi_%s", parallel_strategy_name(cfg.strategy));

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
            result = integrate_1d_composite(
                rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
            );
        } else if (cfg.mode == MODE_3D) {
            result = integrate_3d_composite(
                rank, comm_size, integ_3d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count, &rule, cfg.strategy
            );
        } else {
            result = integrate_1d_adaptive(
                rank, comm_size, integ_1d->integrand_fn, cfg.a, cfg.b, cfg.subintervals_count,
                cfg.tol, cfg.max_depth, cfg.budget, &rule, cfg.strategy
            );
        }
        double t3 = MPI_Wtime();

        double t_nodes_local = t1 - t0;
        double t_eval_local = t3 - t2;

        MPI_Reduce(&t_nodes_local, &t_nodes_global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&t_eval_local, &t_eval_global, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            double abs_error = fabs(result - exact_value);
            print_csv_row(
                impl_name, &cfg, func_name, comm_size, 1, run,
                t_nodes_global, t_eval_global, result, abs_error
            );
        }

        gauss_rule_free(&rule);
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}

double integrate_1d_composite(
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
    ParallelStrategy strategy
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

    MPI_Reduce(&local_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

static void compute_static_range(
    long long total_items,
    int rank,
    int comm_size,
    ParallelStrategy strategy,
    long long* start,
    long long* end,
    long long* step
) {
    if (strategy == STRATEGY_BLOCK) {
        long long base = total_items / comm_size;
        long long rem = total_items % comm_size;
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

typedef struct {
    double l;
    double r;
    double coarse_val;
    int depth;
} AdaptiveTask;

typedef struct {
    AdaptiveTask* data;
    size_t top;
    size_t capacity;
} AdaptiveStack;

enum {
    TAG_WORK = 1,
    TAG_RESULT = 2,
    TAG_STOP = 3
};

static void stack_init(AdaptiveStack* s, size_t initial_capacity) {
    if (initial_capacity < 64) {
        initial_capacity = 64;
    }
    s->data = malloc(initial_capacity * sizeof(AdaptiveTask));
    if (s->data == NULL) {
        fprintf(stderr, "Error: failed to allocate adaptive stack\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    s->top = 0;
    s->capacity = initial_capacity;
}

static void stack_push(AdaptiveStack* s, AdaptiveTask task) {
    if (s->top >= s->capacity) {
        size_t new_cap = s->capacity * 2;
        AdaptiveTask* grown = realloc(s->data, new_cap * sizeof(AdaptiveTask));
        if (grown == NULL) {
            free(s->data);
            fprintf(stderr, "Error: failed to grow adaptive stack\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        s->data = grown;
        s->capacity = new_cap;
    }
    s->data[s->top++] = task;
}

static void stack_free(AdaptiveStack* s) {
    free(s->data);
    s->data = NULL;
    s->top = 0;
    s->capacity = 0;
}

static double eval_adaptive_bounded(
    Integrand1DFn func,
    AdaptiveStack* stack,
    double tol,
    double inv_domain,
    int max_depth,
    int max_steps,
    const GaussRule* rule
) {
    double total = 0.0;
    double remainder = 0.0;
    int steps = 0;

    while (stack->top > 0 && (max_steps <= 0 || steps < max_steps)) {
        AdaptiveTask task = stack->data[--stack->top];
        if (task.depth < 0) {
            task.coarse_val = eval_panel_1d(func, task.l, task.r, rule);
            task.depth = 0;
        }

        double m = 0.5 * (task.l + task.r);
        double left_val = eval_panel_1d(func, task.l, m, rule);
        double right_val = eval_panel_1d(func, m, task.r, rule);
        double fine_val = left_val + right_val;

        double err_est = fabs(fine_val - task.coarse_val);
        double local_tol = tol * (task.r - task.l) * inv_domain;

        if (err_est <= local_tol || task.depth >= max_depth) {
            double y = fine_val - remainder;
            double t = total + y;
            remainder = (t - total) - y;
            total = t;
        } else {
            stack_push(stack, (AdaptiveTask){m, task.r, right_val, task.depth + 1});
            stack_push(stack, (AdaptiveTask){task.l, m, left_val, task.depth + 1});
        }
        ++steps;
    }

    return total;
}

static double integrate_1d_adaptive_static(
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

    AdaptiveStack stack;
    stack_init(&stack, (size_t)max_depth + 8);

    double h = (b - a) / (double)initial_panels;
    double inv_domain = 1.0 / (b - a);
    double local_total = 0.0;
    double remainder = 0.0;

    for (long long k = start; k < end; k += step) {
        double l = a + k * h;
        double r = (k == initial_panels - 1) ? b : (a + (k + 1) * h);
        stack.top = 0;
        stack_push(&stack, (AdaptiveTask){l, r, 0.0, -1});

        double panel_val = eval_adaptive_bounded(
            func, &stack, tol, inv_domain, max_depth, 0, rule
        );
        double y = panel_val - remainder;
        double t = local_total + y;
        remainder = (t - local_total) - y;
        local_total = t;
    }

    stack_free(&stack);

    double global_total = 0.0;
    MPI_Reduce(&local_total, &global_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return global_total;
}

static void dispatch_pending_tasks(
    AdaptiveStack* pool,
    long long* next_panel,
    long long initial_panels,
    double a,
    double b,
    double h,
    int* idle_workers,
    int* idle_top,
    int* active_workers
) {
    while (*idle_top > 0 && (pool->top > 0 || *next_panel < initial_panels)) {
        AdaptiveTask task;
        if (pool->top > 0) {
            task = pool->data[--pool->top];
        } else {
            long long k = (*next_panel)++;
            double l = a + k * h;
            double r = (k == initial_panels - 1) ? b : (a + (k + 1) * h);
            task = (AdaptiveTask){l, r, 0.0, -1};
        }

        int worker = idle_workers[--(*idle_top)];
        double work[4] = {task.l, task.r, task.coarse_val, (double)task.depth};
        MPI_Send(work, 4, MPI_DOUBLE, worker, TAG_WORK, MPI_COMM_WORLD);
        ++(*active_workers);
    }
}

static double integrate_1d_adaptive_mw(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    int budget,
    const GaussRule* rule
) {
    if (comm_size == 1) {
        return integrate_1d_adaptive_static(
            rank, comm_size, func, a, b, initial_panels, tol, max_depth, rule, STRATEGY_BLOCK
        );
    }

    long long max_remaining = (long long)(budget < max_depth ? budget : max_depth) + 1;
    int max_reply_doubles = (int)(1 + 4 * max_remaining);

    if (rank == 0) {
        AdaptiveStack pool;
        stack_init(&pool, (size_t)comm_size * 8);

        int* idle_workers = malloc((size_t)(comm_size - 1) * sizeof(int));
        double* recv_buf = malloc((size_t)max_reply_doubles * sizeof(double));
        if (idle_workers == NULL || recv_buf == NULL) {
            free(idle_workers);
            free(recv_buf);
            stack_free(&pool);
            fprintf(stderr, "Error: failed to allocate master buffers\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        int idle_top = 0;
        for (int w = comm_size - 1; w >= 1; --w) {
            idle_workers[idle_top++] = w;
        }

        int active_workers = 0;
        long long next_panel = 0;
        double h = (b - a) / (double)initial_panels;
        double total = 0.0;
        double remainder = 0.0;

        dispatch_pending_tasks(
            &pool, &next_panel, initial_panels, a, b, h,
            idle_workers, &idle_top, &active_workers
        );

        while (active_workers > 0) {
            MPI_Status status;
            MPI_Recv(
                recv_buf, max_reply_doubles, MPI_DOUBLE,
                MPI_ANY_SOURCE, TAG_RESULT, MPI_COMM_WORLD, &status
            );

            int count = 0;
            MPI_Get_count(&status, MPI_DOUBLE, &count);
            int src = status.MPI_SOURCE;

            --active_workers;
            idle_workers[idle_top++] = src;

            double y = recv_buf[0] - remainder;
            double t = total + y;
            remainder = (t - total) - y;
            total = t;

            int n_returned = (count - 1) / 4;
            for (int j = 0; j < n_returned; ++j) {
                int base = 1 + 4 * j;
                stack_push(&pool, (AdaptiveTask){
                    recv_buf[base],
                    recv_buf[base + 1],
                    recv_buf[base + 2],
                    (int)recv_buf[base + 3]
                });
            }

            dispatch_pending_tasks(
                &pool, &next_panel, initial_panels, a, b, h,
                idle_workers, &idle_top, &active_workers
            );
        }

        for (int w = 1; w < comm_size; ++w) {
            MPI_Send(NULL, 0, MPI_DOUBLE, w, TAG_STOP, MPI_COMM_WORLD);
        }

        free(recv_buf);
        free(idle_workers);
        stack_free(&pool);
        return total;
    }

    AdaptiveStack local_stack;
    stack_init(&local_stack, (size_t)max_remaining + 8);
    double* send_buf = malloc((size_t)max_reply_doubles * sizeof(double));
    if (send_buf == NULL) {
        stack_free(&local_stack);
        fprintf(stderr, "Error: failed to allocate worker send buffer\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    double inv_domain = 1.0 / (b - a);
    for (;;) {
        double work[4];
        MPI_Status status;
        MPI_Recv(work, 4, MPI_DOUBLE, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        if (status.MPI_TAG == TAG_STOP) {
            break;
        }

        local_stack.top = 0;
        stack_push(&local_stack, (AdaptiveTask){work[0], work[1], work[2], (int)work[3]});

        double partial_sum = eval_adaptive_bounded(
            func, &local_stack, tol, inv_domain, max_depth, budget, rule
        );

        send_buf[0] = partial_sum;
        for (size_t j = 0; j < local_stack.top; ++j) {
            int base = 1 + 4 * (int)j;
            send_buf[base] = local_stack.data[j].l;
            send_buf[base + 1] = local_stack.data[j].r;
            send_buf[base + 2] = local_stack.data[j].coarse_val;
            send_buf[base + 3] = (double)local_stack.data[j].depth;
        }

        int send_count = 1 + 4 * (int)local_stack.top;
        MPI_Send(send_buf, send_count, MPI_DOUBLE, 0, TAG_RESULT, MPI_COMM_WORLD);
    }

    free(send_buf);
    stack_free(&local_stack);
    return 0.0;
}

double integrate_1d_adaptive(
    int rank,
    int comm_size,
    Integrand1DFn func,
    double a,
    double b,
    long long initial_panels,
    double tol,
    int max_depth,
    int budget,
    const GaussRule* rule,
    ParallelStrategy strategy
) {
    if (strategy == STRATEGY_MASTER_WORKER) {
        return integrate_1d_adaptive_mw(
            rank, comm_size, func, a, b, initial_panels, tol, max_depth, budget, rule
        );
    }
    return integrate_1d_adaptive_static(
        rank, comm_size, func, a, b, initial_panels, tol, max_depth, rule, strategy
    );
}
