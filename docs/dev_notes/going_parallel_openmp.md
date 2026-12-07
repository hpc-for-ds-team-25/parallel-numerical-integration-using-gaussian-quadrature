### Analysis to transform serial code into OpenMP code
- PCAM logics remain the same as the pureMPI implementation: [going_parallel_PCAM_pureMPI.md]
- What changes from those definitions is:
  - Sharing vs Privatization
  - Fine-grain vs Coarse-grain
  - For adaptive 1D: collapse nested for vs idx flattening
  - Mapping and timing 

#### Sharing vs Privatization
In MPI each rank has his own memory. With **OpenMP** each thread lives in the same process, so *memory is shared*. This means that all the variables declared before the parallel section are **shared** (*same memory cell*) between the threads, and all the variables inside the loop are **private** (*different stack copy*).

In our program:
- *rule*, *a*, *b*, *h* are **shared** variables, because are declared before the loop
- All the temporary variables are declared inside the loop, so they are **private** to each thread
- **default(none)** explicit
  - We want to define the default none because its less error prone: the compiler checks if we have given a sharing definition of each variable   
- We use **reduction(+:total)** to accumulate the local sum of each thread. This means that total has both a private copy that lives on each thread, and a public copy that lives on the master and is updated at the end of the parallel execution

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
  - Each thread calculates his own execution range
  - Final **total+=local_total** reduced by OpenMP
- Pros:
  - We can use Kahan sum to keep down the rounding error
  - Zero scheduling overhead
- Cons:
  - Only static thread distribution, can result in unbalanced execution
