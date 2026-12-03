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

#### Communication 
- Ranks already have the data they need for the computation (a, b, M, rank, size) so no scatter/send is needed
- For merging the independent results into the main (rank 0) value, we use MPI_Reduce, which handles the sum of the individual pieces

#### Agglomeration (Static)
- This method regards the 1D and 3D composite functions
- Two ways to do static agglomeration
  - **Static block**: Allocate contiguous blocks to the threads
    - Rank 0: 0,1,2
    - Rank 1: 3,4,5
    - Rank 2: 6,7,8
    - ...
  - **Static cycle**: Each thread reads with an offset
    - Rank 1: 0, 3, 6
    - Rank 2: 1, 4, 7
    - Rank 3: 2, 5, 8

#### Agglomeration (Dynamic)
- This method regards the 1D adaptive composite function
- This is required because in the 1D adaptive function, the panels are refined to improve accuracy on the peaks. Refinement creates smaller panels, that would be executed un-evenly by the ranks when using static allocation
- TODO
