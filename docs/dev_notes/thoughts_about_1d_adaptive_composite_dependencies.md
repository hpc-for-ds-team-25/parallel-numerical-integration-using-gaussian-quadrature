#### How does the 1D adaptive composite function differ from the standard 1D?
- There is a mutating data structure, the **stack**, that is shared between iterations
- The stack can grow or shrink at each iteration, based on the structure of the function
  - For example, if there is a peak, the function increases the density of the panels in that zone of the function to increase accuracy
  - This causes the iteration to add smaller panels to the stack
- So, **stack**, **capacity** and **top** are *loop-carried data flow* dependences on a *mutating data structure* shared between iterations

###### Static partitioning
- Its not possible to partition the *N* blocks into *p* processes, because *N* is discovered during execution

###### Load imbalance
- If we were to partition the blocks statically based on the initial panels we encouter a load imbalance
- Ranks on the flat zones of the function finish instantly since they have to calculate only a cell
- Ranks on the peaks spawn additional panels and thus have to calculate the cell value multiple times

#### Dynamic model
- The nature of the function forces us to adopt a dynamic scheduling model
- Two possible models:
  - **master-worker**
  - **task pool**

### Data dependences
- See gauss_integration_data_deps.ods file
