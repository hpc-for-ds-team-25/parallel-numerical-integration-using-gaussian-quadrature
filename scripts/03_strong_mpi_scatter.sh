#!/bin/bash
#PBS -N strong_mpi_scatter
#PBS -q shortCPUQ
#PBS -l walltime=01:30:00
#PBS -l select=4:ncpus=16:mpiprocs=16:mem=8gb
#PBS -l place=scatter:excl

cd "$PBS_O_WORKDIR"
module load MPICH/3.4.2-GCC-10.3.0

mkdir -p results

hostname
lscpu
gcc --version
mpicc --version

# serial baseline on the same node
./bin/quad_serial --mode 3d --func heavy_3d --order 8 --panels 126 \
    --repeats 3 > results/strong_mpi_scatter.csv

# 3d small
for P in 4 8 16 32 64; do
    PPN=$((P / 4))
    mpiexec -n "$P" -ppn "$PPN" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 126 --strategy block >> results/strong_mpi_scatter.csv
done

for P in 4 8 16 32 64; do
    PPN=$((P / 4))
    mpiexec -n "$P" -ppn "$PPN" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 160 --strategy block >> results/strong_mpi_scatter.csv
done

for P in 4 8 16 32 64; do
    PPN=$((P / 4))
    mpiexec -n "$P" -ppn "$PPN" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 160 --strategy cyclic >> results/strong_mpi_scatter.csv
done

for P in 4 8 16 32 64; do
    PPN=$((P / 4))
    mpiexec -n "$P" -ppn "$PPN" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi --repeats 5 --order 8 \
    --no-header --mode 3d --func heavy_3d --panels 200 --strategy block >> results/strong_mpi_scatter.csv
done

for P in 4 8 16 32 64; do
    PPN=$((P / 4))
    mpiexec -n "$P" -ppn "$PPN" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi --repeats 5 --order 8 \
    --no-header --mode 1d --func osc_1d --panels 250000000 --strategy block >> results/strong_mpi_scatter.csv
done
