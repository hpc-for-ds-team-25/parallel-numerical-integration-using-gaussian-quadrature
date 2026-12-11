#!/bin/bash
#PBS -N strong_hybrid
#PBS -q shortCPUQ
#PBS -l walltime=01:30:00
#PBS -l select=4:ncpus=16:mpiprocs=16:mem=8gb
#PBS -l place=scatter:excl

cd "$PBS_O_WORKDIR"
module load MPICH/3.4.2-GCC-10.3.0

mkdir -p results

export OMP_PLACES=cores
export OMP_PROC_BIND=close

hostname
lscpu
gcc --version
mpicc --version

mpiexec -n 4 -ppn 1 bash -c 'echo "$(hostname): $(lscpu | grep -m1 "Model name")"'

# serial baseline on the same node
./bin/quad_serial --mode 3d --func heavy_3d --order 8 --panels 126 \
    --repeats 3 > results/strong_hybrid.csv

# 3d small
for T in 1 2 4 8 16; do
    OMP_NUM_THREADS="$T" mpiexec -n 4 -ppn 1 -bind-to "core:$T" ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 126 --strategy block >> results/strong_hybrid.csv
done

for T in 1 2 4 8 16; do
    OMP_NUM_THREADS="$T" mpiexec -n 4 -ppn 1 -bind-to "core:$T" ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 160 --strategy block >> results/strong_hybrid.csv
done

for T in 1 2 4 8 16; do
    OMP_NUM_THREADS="$T" mpiexec -n 4 -ppn 1 -bind-to "core:$T" ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 200 --strategy block >> results/strong_hybrid.csv
done

for T in 1 2 4 8 16; do
    OMP_NUM_THREADS="$T" mpiexec -n 4 -ppn 1 -bind-to "core:$T" ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --repeats 5 --order 8 \
    --no-header --mode 1d --func osc_1d --panels 250000000 --strategy block >> results/strong_hybrid.csv
done

echo "impl,mode,func,order,panels,ranks,threads,run_id,t_nodes_s,t_eval_s,t_total_s,result,abs_error" \
> results/hybrid_splits_p64.csv
for R in 4 8 16 32 64; do
    T=$((64 / R))
    PPN=$((R / 4))
    OMP_NUM_THREADS="$T" mpiexec -n "$R" -ppn "$PPN" -bind-to "core:$T" \
    ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --mode 3d --func heavy_3d --panels 160 --repeats 5 --order 8 \
    --no-header --strategy block >> results/hybrid_splits_p64.csv
done


for R in 4 8 16 32 64; do
    T=$((64 / R))
    PPN=$((R / 4))
    OMP_NUM_THREADS="$T" mpiexec -n "$R" -ppn "$PPN" -bind-to "core:$T" \
    ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --mode 3d --func heavy_3d --panels 200 --repeats 5 --order 8 \
    --no-header --strategy block >> results/hybrid_splits_p64.csv
done

for R in 4 8 16 32 64; do
    T=$((64 / R))
    PPN=$((R / 4))
    OMP_NUM_THREADS="$T" mpiexec -n "$R" -ppn "$PPN" -bind-to "core:$T" \
    ./scripts/mpi_wrapper.sh ./bin/quad_hybrid --mode 1d --func osc_1d --panels 250000000 --repeats 5 \
    --order 8 --no-header --strategy block >> results/hybrid_splits_p64.csv
done

OMP_NUM_THREADS=16 OMP_SCHEDULE="static" mpiexec -n 4 -ppn 1 -bind-to core:16 \
./scripts/mpi_wrapper.sh ./bin/quad_hybrid --repeats 5 --order 8 --no-header \
--mode 3d --func heavy_3d --panels 160 --strategy fine >> results/hybrid_splits_p64.csv
