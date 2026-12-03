### How should we parallelise the 3d_composite?
Two roads:
- Partition on **kx**
- *Flatten* the cube on a sequence **0..M^3 -1**

**Question**: how much does it cost to calculate a single *cell*, and how much does it cost to calculate the index? The cell is heavier since its composed by a multiplication of several **exp()** and **sin()**.

##### Partition on kx
- Each process receives a **kx** interval
- With M < *p*, so with the panels number smaller than the processes number, we have some *idle* cores
- With M > *p*, we have some cores that have an higher load than others, uneven balancing
- With M = *p*, each cores has same amount of computation to do
- Calls f(x,y,z) order^3 times on each iteration

#### Flatten the cube
- Every **idx** has to calculate a tuple (kx,ky,kz) and (mx,my,mz)
- Better balancing of the cores:
  - M = 10, p = 16 -> 1000 cells on 16 cores
    - 8 cores have 63 cells
    - 8 cores have 62 cells
- One f(x,y,z) function call per iteration

### Data dependences
- The structure of the function is like the 1D composite, but with multiple dimensions
- Thus, the dependences table would be the same, and there is no point in replicating 60+ rows
