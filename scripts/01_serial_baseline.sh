#!/bin/bash
#PBS -q shortCPUQ
#PBS -l walltime=01:30:00
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l place=pack:excl

cd "$PBS_O_WORKDIR"
module load MPICH/3.4.2-GCC-10.3.0

mkdir -p results

hostname
lscpu
gcc --version
mpicc --version

./bin/quad_serial --mode 3d --func heavy_3d --order 8 --panels 126 \
    --repeats 5 > results/serial_baseline.csv

./bin/quad_serial --mode 3d --func heavy_3d --order 8 --panels 160 \
    --repeats 5 --no-header >> results/serial_baseline.csv

./bin/quad_serial --mode 3d --func heavy_3d --order 8 --panels 200 \
    --repeats 5 --no-header >> results/serial_baseline.csv

./bin/quad_serial --mode 1d --func osc_1d --order 8 --panels 250000000 \
    --repeats 5 --no-header >> results/serial_baseline.csv

./bin/quad_serial --mode 1d --func osc_1d --order 8 --panels 20000000 \
    --repeats 5 --no-header >> results/serial_baseline.csv

./bin/quad_serial --mode 1d --func heavy_peak_1d --order 8 --panels 30000000 \
    --repeats 5 --no-header >> results/serial_baseline.csv

./bin/quad_serial --mode adaptive --func heavy_peak_1d --order 8 --panels 8000000 \
    --repeats 5 --no-header >> results/serial_baseline.csv
