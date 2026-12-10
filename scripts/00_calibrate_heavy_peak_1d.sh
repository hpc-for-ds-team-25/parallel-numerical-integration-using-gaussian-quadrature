#!/bin/bash
#PBS -q shortCPUQ
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l place=pack:excl
#PBS -l walltime=00:10:00

cd "$PBS_O_WORKDIR"
module load MPICH/3.4.2-GCC-10.3.0

mkdir -p results

hostname
lscpu
gcc --version
mpicc --version

echo "impl,mode,func,order,panels,ranks,threads,run_id,t_nodes_s,t_eval_s,t_total_s,result,abs_error" > results/calibrate_heavy_peak_1d.csv

for M in 2000000 10000000; do
    ./bin/quad_serial --mode 1d --func heavy_peak_1d --order 8 --panels "$M" --repeats 1 --no-header >> results/calibrate_heavy_peak_1d.csv
done


for M in 200000 1000000; do
    ./bin/quad_serial --mode adaptive --func heavy_peak_1d --order 8 --panels "$M" --repeats 1 --no-header >> results/calibrate_heavy_peak_1d.csv
done
