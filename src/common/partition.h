#ifndef PARTITION_H
#define PARTITION_H

#include "common/integration_config.h"

static inline void compute_static_range(
    long long total_items,
    int worker_id,
    int num_workers,
    ParallelStrategy strategy,
    long long* start,
    long long* end,
    long long* step
) {
    if (strategy == STRATEGY_BLOCK) {
        long long base = total_items / num_workers;
        long long rem = total_items % num_workers;
        long long local_n = base + (worker_id < rem ? 1 : 0);

        *step = 1;
        *start = worker_id * base + (worker_id < rem ? worker_id : rem);
        *end = *start + local_n;
        return;
    }

    *step = num_workers;
    *start = worker_id;
    *end = total_items;
}

#endif
