### PCAM
- To transform a serial program into a parallel one, we can follow these steps:
  - **P**: *Partition* problem solution into tasks
  - **C**: Identity *communication* channels between tasks
  - **A**: Aggregate (*agglomeration*) tasks into composite tasks
  - **M**: *Map* composite tasks to cores

#### Partitioning
- We must identify which parts of the problem represent an elementary task
- This is the task that we can execute on independent ranks
- In our case, we have:
  - *Composite 1D*: Evaluate a single panel *k*
  - *Composite 3D*: Evaluate a single 3D cell (kx,ky,kz)
  - *Composite 1D adaptive*: Refine a single interval \[l, r\] from the stack
