### Analysis to transform serial code into OpenMP code
- PCAM logics remain the same as the pureMPI implementation: [going_parallel_PCAM_pureMPI.md]
- What changes from those definitions is:
  - Sharing vs Privatization
  - Fine-grain vs Coarse-grain
  - For 3D: collapse nested for vs idx flattening
  - Mapping and timing 

#### Sharing vs Privatization
In MPI each rank has his own memory. With **OpenMP** each thread lives in the same process, so *memory is shared*. This means that all the variables declared before the parallel section are **shared** (*same memory cell*) between the threads, and all the variables inside the loop are **private** (*different stack copy*).

In our program:
- *rule*, *a*, *b*, *h*, *func*, *num_panels*, *half_h* are **shared** variables, because they are declared before the loop
- All the temporary variables are declared inside the loop, so they are **private** to each thread
- **default(none)** explicit
  - We want to define the default none because it is less error prone: the compiler checks if we have given a sharing definition of each variable   
- We use **reduction(+:total)** to accumulate the local sum of each thread. This means that total has both a private copy that lives on each thread, and a public copy that lives outer scope and its updated at the implicit barrier at the end of the parallel region

#### Fine-grain vs Coarse-grain
Two different approaches to OpenMP parallelization.
##### Fine-grain
- The whole for is parallelized with the pragma **omp parallel for**
- We can try different scheduling techniques by using **schedule(runtime)** and choosing a schedule type at program startup
- Pros:
  - Simple
  - Can try different scheduling techniques without changing the code
- Cons:
  - We lose the Kahan sum, thus the rounding error increases compared to the serial implementation
  - Scheduling overhead when using *dynamic* and *guided* techniques

##### Coarse-grain
- We parallelize a block with the pragma **omp parallel**, without using a for
- Inside the block, each thread behaves like a rank from the MPI implementation
  - We use **omp_get_thread_num()** and **omp_get_num_threads**
  - Each thread calculates its own execution range
  - Final **total+=local_total** reduced by OpenMP
- Pros:
  - We can use Kahan sum to keep down the rounding error
  - Zero scheduling overhead
- Cons:
  - Only static thread distribution, can result in unbalanced execution

#### Composite 3d: flattening vs collapse(3)
- With collapse, the compiler makes the 3 for loops linear. Requires perfectly nested loops (no extra lines of code between for loop blocks)
- With flattening we have the same manual calculations we have seen in the MPI implementation
- We have chosen to use the flattening to maintain coherence between MPI, Coarse-grain and hybrid implementations

#### Adaptive 1D in OpenMP
- Unlike MPI, shared memory lets OpenMP rebalance uneven peaks without explicit messages or a dedicated master process
- Each thread allocates its own private local stack once inside the parallel region and refines the assigned initial panels locally
- **Fine-grain**:
  - uses **omp parallel for schedule(runtime)** over *initial_panels* with **reduction(+:total)**
  - Setting **OMP_SCHEDULE=dynamic,1** or **guided** automatically reassigns remaining panels to idle threads
  - Limitations: scheduling granularity is one initial panel, so initial panels >> number of threads is needed for good balance
- **Coarse-grain**:
  - Mirrors static MPI and acts like a base to measure the gain of OpenMP and shared memory over message passing
  - Each thread statically partitions *initial_panels* via the static_range function, runs local adaptive refinement with kahan summation and reduces once into total

#### Mapping and Timing
- omp parallel regions have implicit barrier, so no explicit barrier is needed
- timings are calculated with the function **omp_get_wtime()**
- Regarding mapping, we use one thread per physical core on a single node (Pure OpenMP cannot span multiple nodes): because our workload is CPU/FPU-bound, running more threads than physical cores only causes oversubscription (context switching and cache thrashing) with no extra FPU throughput.
- **OMP_NUM_THREADS** is used to define how many threads to use for the omp regions
- **OMP_PROC_BIND=true** e **OMP_PLACES=cores** to bind each thread to a physical core
