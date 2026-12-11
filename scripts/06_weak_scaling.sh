#!/bin/bash
#PBS -N weak_scaling
#PBS -q shortCPUQ
#PBS -l walltime=00:45:00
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

BASE=20000000

./bin/quad_serial --mode 1d --func osc_1d --order 8 --panels "$BASE" \
    --repeats 5 > results/weak_scaling.csv

for P in 1 2 4 8 16 32 64; do
    PANELS=$((P * BASE))
    if [ "$P" -lt 4 ]; then
        PPN=1
    else
        PPN=$((P / 4))
    fi
    mpiexec -n "$P" -ppn "$PPN" -bind-to core ./scripts/mpi_wrapper.sh ./bin/quad_mpi \
        --repeats 5 --order 8 --no-header --mode 1d --func osc_1d \
        --panels "$PANELS" --strategy block >> results/weak_scaling.csv
done

for P in 1 2 4 8 16 32 64; do
    PANELS=$((P * BASE))
    if [ "$P" -eq 1 ]; then
        R=1
        T=1
    elif [ "$P" -eq 2 ]; then
        R=1
        T=2
    else
        R=4
        T=$((P / 4))
    fi
    OMP_NUM_THREADS="$T" mpiexec -n "$R" -ppn 1 -bind-to "core:$T" \
        ./scripts/mpi_wrapper.sh ./bin/quad_hybrid \
        --repeats 5 --order 8 --no-header --mode 1d --func osc_1d \
        --panels "$PANELS" --strategy block >> results/weak_scaling.csv
done
