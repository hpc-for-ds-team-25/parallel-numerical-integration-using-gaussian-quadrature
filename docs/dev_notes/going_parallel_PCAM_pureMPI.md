### PCAM
- To transform a serial program into a parallel one, we can follow these steps:
  - **P**: *Partition* problem solution into tasks
  - **C**: Identify *communication* channels between tasks
  - **A**: Aggregate (*agglomeration*) tasks into composite tasks
  - **M**: *Map* composite tasks to cores

#### Partitioning
- We must identify which parts of the problem represent an elementary task
- This is the task that we can execute on independent ranks
- In our case, we have:
  - *Composite 1D*: Evaluate a single panel *k*
  - *Composite 3D*: Evaluate a single 3D cell (kx,ky,kz). Each cell is represented by a index of a virtual vector from 0...M^3-1
  - *Composite 1D adaptive*: Refine a single interval \[l, r\] from the stack

#### Communication 
- Ranks already have the data they need for the computation (a, b, M, rank, size) so no scatter/send is needed
- In the **static composite functions**, for merging the independent results into the main (rank 0) value, we use MPI_Reduce, which handles the sum of the individual pieces
- In the **dynamic composite function** we use a Master-Worker architecture, thus the communication relies on simple point-to-point communications
- *gauss_rule_init* function is executed on each rank individually without relying on a *broadcast* because the computation is light and the costs of rank communcation is greater

#### Agglomeration (Static)
- This method regards the 1D and 3D composite functions
- Two ways to do static agglomeration
  - **Static block**: Allocate contiguous blocks to the ranks
    - Rank 0: 0,1,2
    - Rank 1: 3,4,5
    - Rank 2: 6,7,8
    - ...
  - **Static cyclic**: Each ranks reads with an offset
    - Rank 1: 0, 3, 6
    - Rank 2: 1, 4, 7
    - Rank 3: 2, 5, 8

##### Static block
- In this version we dont have an outer for, but instead each rank calculates its starting index and ending index, then executes a for between start and end
- For this calculation we have to keep in mind the remainder of the division of the panels *M* and the rank count *size*, because otherwise we could cause index-out-of-bounds exception or duplicate calculations of a cell
- Thus:
  - base = N / size
  - rem = N % size
  - local_n = base + (rank < rem ? 1 : 0)
  - start = rank * base + (rank < rem ? 1 : 0)
- This allocation also balances the remainder cells across the first rem ranks, and each rank has at most 1 extra panel to handle

##### Static cyclic
- Cyclic approach has the advantage of balancing peaks across multiple ranks. This does not happen in the block approach because a peak could fit inside a single block.
- This approach consists of having a single outer loop with:
  - (long long i = rank; i < N; i += size)


#### Agglomeration (Dynamic)
- This method regards the 1D adaptive composite function
- This is required because in the 1D adaptive function, the panels are refined to improve accuracy on the peaks. Refinement creates smaller panels, that would be executed un-evenly by the ranks when using static allocation
- TODO
