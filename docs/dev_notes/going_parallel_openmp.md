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
