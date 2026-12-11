#!/bin/bash
#PBS -N load_balancing
#PBS -q shortCPUQ
#PBS -l walltime=01:30:00
#PBS -l select=1:ncpus=64:mpiprocs=64:mem=16gb
#PBS -l place=pack:excl

cd "$PBS_O_WORKDIR"
module load MPICH/3.4.2-GCC-10.3.0

mkdir -p results

export OMP_PLACES=cores
export OMP_PROC_BIND=close

hostname
lscpu
gcc --version
mpicc --version

HEADER="impl,mode,func,order,panels,ranks,threads,run_id,t_nodes_s,t_eval_s,t_total_s,result,abs_error"

# Part A: imbalanced 1D composite (heavy_peak_1d, M=30M, order=8)
./bin/quad_serial --mode 1d --func heavy_peak_1d --order 8 --panels 30000000 \
    --repeats 3 > results/lb_1d.csv

for STRAT in block cyclic; do
    for P in 16 64; do
        mpiexec -n "$P" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi \
            --repeats 5 --order 8 --no-header --mode 1d --func heavy_peak_1d \
            --panels 30000000 --strategy "$STRAT" >> results/lb_1d.csv
    done
    for T in 16 64; do
        OMP_NUM_THREADS="$T" ./bin/quad_omp \
            --repeats 5 --order 8 --no-header --mode 1d --func heavy_peak_1d \
            --panels 30000000 --strategy "$STRAT" >> results/lb_1d.csv
    done
    for T in 4 16; do
        OMP_NUM_THREADS="$T" mpiexec -n 4 -bind-to "core:$T" ./scripts/mpi_wrapper.sh ./bin/quad_hybrid \
            --repeats 5 --order 8 --no-header --mode 1d --func heavy_peak_1d \
            --panels 30000000 --strategy "$STRAT" >> results/lb_1d.csv
    done
done

echo "$HEADER" > results/lb_1d_fine_dynamic1024.csv
for T in 16 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="dynamic,1024" ./bin/quad_omp \
        --repeats 5 --order 8 --no-header --mode 1d --func heavy_peak_1d \
        --panels 30000000 --strategy fine >> results/lb_1d_fine_dynamic1024.csv
done
for T in 4 16; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="dynamic,1024" mpiexec -n 4 -bind-to "core:$T" \
        ./scripts/mpi_wrapper.sh ./bin/quad_hybrid \
        --repeats 5 --order 8 --no-header --mode 1d --func heavy_peak_1d \
        --panels 30000000 --strategy fine >> results/lb_1d_fine_dynamic1024.csv
done

echo "$HEADER" > results/lb_1d_fine_guided64.csv
for T in 16 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="guided,64" ./bin/quad_omp \
        --repeats 5 --order 8 --no-header --mode 1d --func heavy_peak_1d \
        --panels 30000000 --strategy fine >> results/lb_1d_fine_guided64.csv
done

# Part B: deep-tree adaptive 1D (heavy_peak_1d, M=64, order=1, tol=1e-10)
./bin/quad_serial --mode adaptive --func heavy_peak_1d --order 1 --panels 64 \
    --tol 1e-10 --max-depth 30 --repeats 5 > results/lb_adaptive.csv

for STRAT in block cyclic; do
    for P in 16 64; do
        mpiexec -n "$P" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi \
            --repeats 5 --order 1 --no-header --mode adaptive --func heavy_peak_1d \
            --panels 64 --tol 1e-10 --max-depth 30 --strategy "$STRAT" >> results/lb_adaptive.csv
    done
    for T in 16 64; do
        OMP_NUM_THREADS="$T" ./bin/quad_omp \
            --repeats 5 --order 1 --no-header --mode adaptive --func heavy_peak_1d \
            --panels 64 --tol 1e-10 --max-depth 30 --strategy "$STRAT" >> results/lb_adaptive.csv
    done
    for T in 4 16; do
        OMP_NUM_THREADS="$T" mpiexec -n 4 -bind-to "core:$T" ./scripts/mpi_wrapper.sh ./bin/quad_hybrid \
            --repeats 5 --order 1 --no-header --mode adaptive --func heavy_peak_1d \
            --panels 64 --tol 1e-10 --max-depth 30 --strategy "$STRAT" >> results/lb_adaptive.csv
    done
done

for B in 16 64 256 1000000; do
    OUT="results/lb_adaptive_mw_b${B}.csv"
    echo "$HEADER" > "$OUT"
    for P in 16 64; do
        mpiexec -n "$P" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi \
            --repeats 5 --order 1 --no-header --mode adaptive --func heavy_peak_1d \
            --panels 64 --tol 1e-10 --max-depth 30 --strategy mw --budget "$B" >> "$OUT"
    done
done

echo "$HEADER" > results/lb_adaptive_fine_dynamic1.csv
for T in 16 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="dynamic,1" ./bin/quad_omp \
        --repeats 5 --order 1 --no-header --mode adaptive --func heavy_peak_1d \
        --panels 64 --tol 1e-10 --max-depth 30 --strategy fine >> results/lb_adaptive_fine_dynamic1.csv
done
for T in 4 16; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="dynamic,1" mpiexec -n 4 -bind-to "core:$T" \
        ./scripts/mpi_wrapper.sh ./bin/quad_hybrid \
        --repeats 5 --order 1 --no-header --mode adaptive --func heavy_peak_1d \
        --panels 64 --tol 1e-10 --max-depth 30 --strategy fine >> results/lb_adaptive_fine_dynamic1.csv
done
