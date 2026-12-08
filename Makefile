CC ?= gcc
MPICC ?= mpicc
OMP_CC ?= $(CC)
HYBRID_CC ?= $(MPICC)
CFLAGS := -O3 -std=c11 -Wall -Wextra -Isrc -MMD -MP
OMP_CFLAGS := $(CFLAGS) -fopenmp
HYBRID_CFLAGS := $(CFLAGS) -fopenmp
LDLIBS := -lm

BIN_DIR := bin
BUILD_DIR := build

COMMON_SRCS := $(wildcard src/common/*.c)
COMMON_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(COMMON_SRCS))

SERIAL_SRCS := $(wildcard src/serial/*.c)
SERIAL_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(SERIAL_SRCS))
SERIAL_BIN := $(BIN_DIR)/quad_serial

MPI_SRCS := $(wildcard src/mpi/*.c)
MPI_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(MPI_SRCS))
MPI_BIN := $(BIN_DIR)/quad_mpi

OMP_COMMON_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/omp/%.o,$(COMMON_SRCS))
OMP_SRCS := $(wildcard src/openmp/*.c)
OMP_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/omp/%.o,$(OMP_SRCS))
OMP_BIN := $(BIN_DIR)/quad_omp

HYBRID_COMMON_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/hybrid/%.o,$(COMMON_SRCS))
HYBRID_SRCS := $(wildcard src/hybrid/*.c)
HYBRID_OBJS := $(patsubst src/%.c,$(BUILD_DIR)/hybrid/%.o,$(HYBRID_SRCS))
HYBRID_BIN := $(BIN_DIR)/quad_hybrid

DEPS := $(COMMON_OBJS:.o=.d) $(SERIAL_OBJS:.o=.d) $(MPI_OBJS:.o=.d) \
        $(OMP_COMMON_OBJS:.o=.d) $(OMP_OBJS:.o=.d) \
        $(HYBRID_COMMON_OBJS:.o=.d) $(HYBRID_OBJS:.o=.d)

.PHONY: all serial mpi omp hybrid clean

all: serial

serial: $(SERIAL_BIN)

mpi: $(MPI_BIN)

omp: $(OMP_BIN)

hybrid: $(HYBRID_BIN)

$(SERIAL_BIN): $(COMMON_OBJS) $(SERIAL_OBJS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(MPI_BIN): $(COMMON_OBJS) $(MPI_OBJS)
	@mkdir -p $(dir $@)
	$(MPICC) $(CFLAGS) $^ -o $@ $(LDLIBS)

$(OMP_BIN): $(OMP_COMMON_OBJS) $(OMP_OBJS)
	@mkdir -p $(dir $@)
	$(OMP_CC) $(OMP_CFLAGS) $^ -o $@ $(LDLIBS)

$(HYBRID_BIN): $(HYBRID_COMMON_OBJS) $(HYBRID_OBJS)
	@mkdir -p $(dir $@)
	$(HYBRID_CC) $(HYBRID_CFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD_DIR)/mpi/%.o: src/mpi/%.c
	@mkdir -p $(dir $@)
	$(MPICC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/omp/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(OMP_CC) $(OMP_CFLAGS) -c $< -o $@

$(BUILD_DIR)/hybrid/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(HYBRID_CC) $(HYBRID_CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

-include $(DEPS)
