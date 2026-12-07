#ifndef INTEGRATION_CONFIG_H
#define INTEGRATION_CONFIG_H

#include "common/integrands.h"

typedef enum {
    MODE_1D = 0,
    MODE_3D,
    MODE_ADAPTIVE
} IntegrationMode;

typedef enum {
    STRATEGY_BLOCK = 0,
    STRATEGY_CYCLIC,
    STRATEGY_MASTER_WORKER,
    STRATEGY_FINE
} ParallelStrategy;

typedef struct {
    IntegrationMode mode;
    ParallelStrategy strategy;
    FunctionId function_id;
    double a;
    double b;
    long long subintervals_count;
    int order;
    int repeats;
    double tol;
    int max_depth;
    int budget;
    int print_header;
} IntegrationConfig;

#endif
