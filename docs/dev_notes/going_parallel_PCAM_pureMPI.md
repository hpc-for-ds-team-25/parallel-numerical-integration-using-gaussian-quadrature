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
- In the **dynamic composite function** we use a Master-Worker architecture, thus the communication relies on simple point-to-point communications. 
- *gauss_rule_init* function is executed on each rank individually without relying on a *broadcast* because the computation is light and the costs of rank communication is greater

#### Agglomeration (Static)
- This method regards the 1D and 3D composite functions
- Two ways to do static agglomeration
  - **Static block**: Allocate contiguous blocks to the ranks
    - Rank 0: 0,1,2
    - Rank 1: 3,4,5
    - Rank 2: 6,7,8
    - ...
  - **Static cyclic**: Each rank reads with an offset
    - Rank 0: 0, 3, 6
    - Rank 1: 1, 4, 7
    - Rank 2: 2, 5, 8

##### Static block
- In this version we dont have an outer for, but instead each rank calculates its starting index and ending index, then executes a for between start and end
- For this calculation we have to keep in mind the remainder of the division of the panels *M* and the rank count *size*, because otherwise we could cause index-out-of-bounds exception or duplicate calculations of a cell
- Thus:
  - base = N / size
  - rem = N % size
  - local_n = base + (rank < rem ? 1 : 0)
  - start = rank * base + (rank < rem ? rank : rem)
  - end = start + local_n
- This allocation also balances the remainder cells across the first rem ranks, and each rank has at most 1 extra panel to handle

##### Static cyclic
- Cyclic approach has the advantage of balancing peaks across multiple ranks. This does not happen in the block approach because a peak could fit inside a single block.
- This approach consists of having a single outer loop with:
  - (long long i = rank; i < N; i += size)


#### Agglomeration (Dynamic)
- This method regards the 1D adaptive composite function
- This is required because in the 1D adaptive function, the panels are refined to improve accuracy on the peaks. Refinement creates smaller panels, that would be executed un-evenly by the ranks when using static allocation
- The **Master-Worker** pattern has been chosen: there is a distributed task pool, where rank 0 is the master and ranks \[1, size-1\] are the workers
  - The master stores the *total result* and the *global stack* of the intervals
  - Master sums the partial_sums to the total as the execution goes on
  - Master stops the computation when the *global panel stack* is clear and *active_workers* is 0
- Two ways we could implement it, changing the task granularity:
  - **Task bag**: a task represent the initial interval
    - Master splits \[a,b\] into many (K >> p) intervals, and distributes them to the workers
    - Worker finds every subinterval until convergence, calculates the partial_sum and returns the result to the master
    - Master adds the partial_sum of the worker to the total
    - *Limitation*: unbalanced since a single worker could take care of a steep peak
  - **Local budget**: Each worker has a total budget he could spend while calculating sub-intervals
    - Worker receives interval \[l, r\] and finds sub-intervals for at most **B** iterations
    - If reaches convergence before the budget is spent, calculates the partial_sum
    - If budget ends before convergence, returns both the local sub-interval stack and the accumulated local sum to the master, which reallocates the subitnervals to other workers
  - **Master-Worker trade offs**:
    - With too small budget or task size, we have too many messages flowing between master and the workers, causing a communication bottleneck
    - On the other hand, if the budget or task size is too big, we have that some workers could take longer than others, reducing efficiency and wasting workers
    - *Fixed cost of the master*: on *p* ranks, only *p-1* actually work, because the master waits for results. Thus if we execute with  p = 2, we actually lose performance! (only 1 core executes the code, and there is the communication overhead) 

#### Mapping
- In pure MPI we map one mpi rank to physical core to avoid oversubscription
- On the PBS side, we could choose between pack:excl and scatter:excl
  - pack has the advantage of running in the same node, but we have less cores available
  - scatter enables us to use much more cores, but we have to consider the network overhead and the network traffic caused by other tasks running in the cluster

#### Timing and verification
- To synchronize ranks and properly get the timings, we use a barrier before calling the timer function
- Reduce with operator *MAX* on the local timings because the total execution time depends on the slowest rank
- Result verification has more error than the serial execution due to kahan sum executed on smaller pieces
