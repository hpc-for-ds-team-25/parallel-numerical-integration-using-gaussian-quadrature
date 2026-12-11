#!/bin/bash
#PBS -N strong_omp_pack
#PBS -q shortCPUQ
#PBS -l walltime=03:00:00
#PBS -l select=1:ncpus=64:mem=16gb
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

# serial baseline on the same node
OMP_NUM_THREADS="$T" ./bin/quad_serial --mode 3d --func heavy_3d --order 8 --panels 126 \
    --repeats 3 > results/strong_omp_pack.csv

# 3d small
for M in 1 2 4 8 16 32 64; do
    OMP_NUM_THREADS="$T" ./bin/quad_omp --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 126 --strategy block >> results/strong_omp_pack.csv
done

for M in 1 2 4 8 16 32 64; do
    OMP_NUM_THREADS="$T" ./bin/quad_omp --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 160 --strategy block >> results/strong_omp_pack.csv
done

for M in 1 2 4 8 16 32 64; do
    OMP_NUM_THREADS="$T" ./bin/quad_omp --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 160 --strategy cyclic >> results/strong_omp_pack.csv
done

for M in 1 2 4 8 16 32 64; do
    OMP_NUM_THREADS="$T"./bin/quad_omp --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 200 --strategy block >> results/strong_omp_pack.csv
done

for M in 1 2 4 8 16 32 64; do
    OMP_NUM_THREADS="$T" ./bin/quad_omp --repeats 5 --order 8 \
    --no-header --mode 1d --func osc_1d --panels 250000000 --strategy block >> results/strong_omp_pack.csv
done

for M in 1 2 4 8 16 32 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="static" ./bin/quad_omp --repeats 5 --order 8 \
    --no-header --mode 1d --func osc_1d --panels 250000000 --strategy fine >> results/strong_omp_pack.csv
done

HEADER="impl,mode,func,order,panels,ranks,threads,run_id,t_nodes_s,t_eval_s,t_total_s,result,abs_error"
echo "$HEADER" > results/omp_sched_static.csv
for T in 16 32 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="static" ./bin/quad_omp \
        --mode 3d --strategy fine --func heavy_3d --order 8 --panels 160 \
        --repeats 5 --no-header >> results/omp_sched_static.csv
done

echo "$HEADER" > results/omp_sched_dynamic256.csv
for T in 16 32 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="dynamic,256" ./bin/quad_omp \
        --mode 3d --strategy fine --func heavy_3d --order 8 --panels 160 \
        --repeats 5 --no-header >> results/omp_sched_dynamic256.csv
done

echo "$HEADER" > results/omp_sched_guided64.csv
for T in 16 32 64; do
    OMP_NUM_THREADS="$T" OMP_SCHEDULE="guided,64" ./bin/quad_omp \
        --mode 3d --strategy fine --func heavy_3d --order 8 --panels 160 \
        --repeats 5 --no-header >> results/omp_sched_guided64.csv
done
