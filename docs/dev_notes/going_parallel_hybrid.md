### Hybrid implementation
- Consists in combining MPI with OpenMP techniques to leverage on the advantanges of both worlds
- Multi-level parallelism:
  1. **MPI level** to have parallelism across nodes (*R* ranks)
  2. **OpenMP level** to parallelize inside a node (*T* threads. *RxT=P* total cores)
- Thread safety: we use **MPI_Init_thread** with **MPI_THREAD_FUNNELED** to guarantee thread safety on the double layer of parallelism
  - With **MPI_THREAD_FUNNELED**, only the master thread can use the MPI functions
  - Also we avoid the mutex-locking that happens when using **MPI_THREAD_MULTIPLE**

#### How do the two techniques combine?
  - For *cyclic* / *block* we have that **MPI** assigns the slice (interval) of the rank, while **OpenMP** runs a *coarse-grain parallel region* on the assigned interval, using local kahan for remainder. **MPI** *reduction* after the omp region
  - For **Fine-grain**, MPI partitions the domain across ranks (`block` for 1D/3D, `cyclic` for 1D adaptive to spread localized peaks across nodes) and each rank executes an `#pragma omp parallel for schedule(runtime)` region (or `#pragma omp parallel` with a private stack per thread + `#pragma omp for schedule(runtime)` in adaptive mode).

#### Mapping and Timing
  - On PBS we allocate N nodes with **mpiprocs=R_per_node** ranks per node and **OMP_NUM_THREADS=T** threads per rank
  - We must keep **R_per_node\*T=physical_cores_per_node** to avoid oversubscription
  - **OMP_PLACES=cores** and **OMP_PROC_BIND=close** to allocate each thread to a physical core
    - Works directly if when we have one rank per node (**mpiprocs=1**)
    - If we have more ranks on a single node (**mpiprocs>1**), we have to use disjoint MPI rank binding, otherwise every rank binds its threads to the first T threads, causing oversubscription
  - For timings we use **MPI_Barrier**+**MPI_Wtime**+**MPI_Reduce(...,MPI_MAX)** outside the OpenMP regions

#### Critical trade-offs
- **Pros**:
  - Shallower MPI reduction tree and fewer MPI buffers and processes per node
  - Lower memory duplication inside each node
  - Simple dynamic load balancing on irregular / adaptive workloads (*cyclic* across ranks, *dynamic/guided* inside each rank without master overhead)
- **Cons**:
  - On some composite functions, MPI_Reduce sends only 8bytes (MPI_DOUBLE), so reducing the MPI ranks saves very little communication overhead, while adding OpenMP fork/join overhead
