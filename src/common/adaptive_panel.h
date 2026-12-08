#ifndef ADAPTIVE_PANEL_H
#define ADAPTIVE_PANEL_H

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/gauss_rule.h"
#include "common/integrands.h"
#include "common/quad_kernels.h"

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

static inline void adaptive_stack_init(AdaptiveStack* s, size_t initial_capacity) {
    if (initial_capacity < 64) {
        initial_capacity = 64;
    }
    s->data = malloc(initial_capacity * sizeof(AdaptiveTask));
    if (s->data == NULL) {
        fprintf(stderr, "Error: failed to allocate adaptive stack\n");
        exit(EXIT_FAILURE);
    }
    s->top = 0;
    s->capacity = initial_capacity;
}

static inline void adaptive_stack_push(AdaptiveStack* s, AdaptiveTask task) {
    if (s->top >= s->capacity) {
        size_t new_cap = s->capacity * 2;
        AdaptiveTask* grown = realloc(s->data, new_cap * sizeof(AdaptiveTask));
        if (grown == NULL) {
            free(s->data);
            fprintf(stderr, "Error: failed to grow adaptive stack\n");
            exit(EXIT_FAILURE);
        }
        s->data = grown;
        s->capacity = new_cap;
    }
    s->data[s->top++] = task;
}

static inline void adaptive_stack_free(AdaptiveStack* s) {
    free(s->data);
    s->data = NULL;
    s->top = 0;
    s->capacity = 0;
}

static inline double eval_adaptive_panel(
    Integrand1DFn func,
    AdaptiveStack* stack,
    double l,
    double r,
    double tol,
    double inv_domain,
    int max_depth,
    const GaussRule* rule
) {
    stack->top = 0;
    adaptive_stack_push(stack, (AdaptiveTask){l, r, eval_panel_1d(func, l, r, rule), 0});

    double total = 0.0;
    double remainder = 0.0;

    while (stack->top > 0) {
        AdaptiveTask task = stack->data[--stack->top];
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
            adaptive_stack_push(stack, (AdaptiveTask){m, task.r, right_val, task.depth + 1});
            adaptive_stack_push(stack, (AdaptiveTask){task.l, m, left_val, task.depth + 1});
        }
    }

    return total;
}

#endif
