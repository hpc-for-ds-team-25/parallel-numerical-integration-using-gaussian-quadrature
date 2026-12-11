# Benchmark Observations & Cluster Findings (HPC3 `shortCPUQ`)

Log operativo delle osservazioni sperimentali raccolte durante calibrazione ed esecuzione dei benchmark sul cluster UniTN HPC3, da riutilizzare nella sezione *Experimental Setup* e *Critical Discussion* del report.

---

## 1. Ambiente Cluster & Eterogeneità Hardware
- **Coda:** `shortCPUQ`, modulo `MPICH/3.4.2-GCC-10.3.0`, rete UCX forzata via `scripts/mpi_wrapper.sh` (`UCX_TLS=tcp,self,sm`, `UCX_NET_DEVICES` dinamico).
- **Nodo campionato inizialmente (`hpc3-c07-n02`):** 4 × Intel Xeon Gold 6140M @ 2.30 GHz (72 core fisici, 4 socket NUMA × 18 core, SMT disabilitato), L1d 32 KiB/core, L2 1 MiB/core, L3 99 MiB.
- **Nodi eterogenei tra chassis diversi:** la coda `shortCPUQ` include nodi con CPU e frequenze sensibilmente diverse (es. chassis `c03`, `c06`, `c07`).
  - `3D Small` (`heavy_3d`, `order=8`, `panels=126`, seriale): `72.68 s` in `results/serial_baseline.csv` vs `52.42 s` su `hpc3-c03-n25` (differenza ~39%).
  - **Regola operativa adottata:** includere sempre un sanity check `quad_serial` dentro ogni job parallelo e loggare `hostname` + modello CPU di **tutti** i nodi allocati (`mpiexec -n 4 -ppn 1 bash -c 'echo "$(hostname): $(lscpu | grep -m1 "Model name")"'`).

---

## 2. Straggler Effect Multi-Nodo (`03_strong_mpi_scatter.sh`, job `754494`)
- **Allocazione PBS (`select=4:ncpus=16:mpiprocs=16:mem=8gb`, `place=scatter:excl`):**
  - 3 nodi su chassis `c03`: `hpc3-c03-n25` (head node), `hpc3-c03-n26`, `hpc3-c03-n22`
  - 1 nodo su chassis `c06`: `hpc3-c06-n01`
- **Risultati iniziali osservati (`3D Small`, `heavy_3d`, `order=8`, `panels=126`):**
  - `serial` su `hpc3-c03-n25` (head): **`52.42 s`** (`abs_error = 1.318e-16`, `CV < 0.01%`)
  - `mpi_block`, `P = 4` (1 rank/nodo): **`19.93 s`** (`abs_error = 1.318e-16`)
  - `mpi_block`, `P = 8` (2 rank/nodo): **`9.72 s`** (`abs_error = 1.249e-16`)
- **Diagnosi:**
  - Lo speedup apparente rispetto al seriale sul nodo head a `P = 4` è `52.42 / 19.93 = 2.63×` (efficienza `65.7%`), ma **non è overhead di rete MPI**.
  - Raddoppiando da `P = 4` a `P = 8` il tempo scende da `19.93 s` a `9.72 s` (speedup relativo **`2.05×`**, efficienza relativa `> 100%`).
  - Con partizione statica uniforme e timing `MPI_MAX`, il tempo globale è dettato dal **nodo più lento (`hpc3-c06-n01`)**, che ha un tempo seriale equivalente di `~4 × 19.93 ≈ 79.7 s`.
  - **Spunto per il report:** in sistemi distribuiti eterogenei, la partizione statica uniforme soffre di *straggler bottleneck*; riportare sia lo speedup assoluto sia lo speedup relativo da `P = 4` a `P = 64` separa nettamente l'effetto dell'eterogeneità hardware dal (trascurabile) overhead di comunicazione MPI.
  - Verifica che anche a `P = 64`, `3D Small` rimane `~1.2 s` (`> 1 s`).

---

## 3. Pinning Collision in Hybrid MPI + OpenMP (`-ppn > 1`)
- Quando girano più rank MPI sullo stesso nodo (`-ppn > 1`), `OMP_PROC_BIND=close` senza binding disgiunto a livello di processo MPI fa collidere i thread dei diversi rank sui primi `T` core del nodo (oversubscription).
- **Evidenza sperimentale (test locale `4×4`):** `0.574 s` con collisione vs `0.285 s` con binding disgiunto (`2.0×` di perdita).
- **Soluzione adottata in tutti gli script Hybrid:** usare `1 rank/nodo` (`-ppn 1`) oppure passare sempre **`mpiexec -bind-to "core:$T"`** insieme a `OMP_PLACES=cores` e `OMP_PROC_BIND=close`.

---

## 4. Accuratezza Numerica: Kahan Summation (`block` vs `fine`)
- Su `osc_1d` (`order=8`), `omp_block` (Kahan per thread) e `omp_fine` (`reduction(+:...)` senza Kahan) mostrano lo stesso tempo di esecuzione, ma:
  - `omp_block` mantiene errore deterministico `~1.9e-16`
  - `omp_fine` presenta errore più alto e variabile tra run (`~8.9e-16`) per il riordino non deterministico della riduzione floating-point.
- Mai usare `-ffast-math` in compilazione perché ottimizzazioni associative annullano la compensazione di Kahan.

---

## 5. Osservazioni di Design per il Benchmark Load Balancing (`07_load_balancing.sh`)
- **Perché `heavy_peak_1d` (`--mode 1d`, `panels=30000000`) è sbilanciato:** la funzione fa early-return `0.0` fuori da `[0.049, 0.201]` e valuta 1000 gaussiane solo nel 15.2% del dominio. Con `block` a `P=64`, solo ~10 rank lavorano mentre ~54 restano idle (speedup saturato a `~6.5×`), mentre `cyclic` bilancia su tutti i rank.
- **Perché NON eseguire `mpi_mw` su `--mode adaptive --order 8 --panels 8000000`:**
  - Con `panels=8000000`, ogni pannello iniziale ha larghezza $h = 1.25 \times 10^{-7} \ll \sigma = 10^{-4}$ → **zero suddivisioni ricorsive** (`steps = 1`, costo esattamente $3\times$ del 1D confermato in `calibrate_heavy_peak_1d.csv` e `serial_baseline.csv`).
  - Il Master dovrebbe inviare/ricevere 8 milioni di messaggi MPI singoli (collo di bottiglia puro di latenza) e `--budget` non verrebbe mai raggiunto.
  - Per dimostrare il vantaggio reale di **Master–Worker + Local Budget (`--budget 16/64/256/1000000`)**, occorrono **pochi pannelli iniziali (`--panels 64`)** con ordine basso (`--order 2 --tol 1e-14` oppure `--order 1 --tol 1e-10`), così che solo ~10 pannelli generino alberi profondi che né `block` né `cyclic` né `mw` unbounded riescono a bilanciare.
- **Differenza `hybrid_fine` tra `1d` e `adaptive`:**
  - In `src/hybrid/main_hybrid.c`, `integrate_1d_composite_fine` usa `STRATEGY_BLOCK` tra rank MPI + `schedule(runtime)` intra-nodo → in `--mode 1d` su `heavy_peak_1d`, il bilanciamento solo intra-nodo non risolve lo sbilanciamento tra rank.
  - `integrate_1d_adaptive_fine` usa invece `STRATEGY_CYCLIC` tra rank MPI + `schedule(runtime)` intra-nodo.
- **Schema CSV:** `print_csv_row` non registra `OMP_SCHEDULE` né `--budget`; mantenere quindi file CSV separati per ciascuno schedule / budget (come fatto in `04_strong_omp.sh`).
