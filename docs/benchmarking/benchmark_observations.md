# Benchmark Observations & Cluster Findings (HPC3 `shortCPUQ`)

Log operativo delle osservazioni sperimentali raccolte durante calibrazione ed esecuzione dei benchmark sul cluster UniTN HPC3, da riutilizzare nella sezione *Experimental Setup* e *Critical Discussion* del report.

---

## 1. Ambiente Cluster & Eterogeneità Hardware
- **Coda:** `shortCPUQ`, modulo `MPICH/3.4.2-GCC-10.3.0`, rete UCX forzata via `scripts/mpi_wrapper.sh` (`UCX_TLS=tcp,self,sm`, `UCX_NET_DEVICES` dinamico).
- **Zero errori in tutti i log `.e*`** (`execution_outputs/`): solo il caricamento del modulo MPICH/UCX e il debug `UCX_NET_DEVICES`.
- **Mappa completa dei 4 modelli di CPU incontrati su `shortCPUQ` (da `execution_outputs/*.o*`):**

| Job / Esperimento | Nodi allocati | Modello CPU | Core / Nodo (Socket × Core) | Base / 1-Core Turbo | Note chiave |
| --- | --- | --- | --- | --- | --- |
| `01_serial_baseline` (`750719`) | `hpc3-c06-n01` | Intel Xeon E5-2650 v3 (Haswell-EP) | 20 (`2×10`, L2 256 KiB, L3 50 MiB) | 2.30 / 3.00 GHz | `3D Small = 72.68 s`, `osc_1d 20M = 9.792 s` |
| `02_strong_mpi_pack` (`754493`) | `hpc3-c07-n07` | Intel Xeon Gold 6140M (Skylake-SP) | 72 (`4×18`, L2 1 MiB, L3 99 MiB) | 2.30 / 3.70 GHz | `3D Small P=1 = 45.50 s`; all-core turbo ~2.6 GHz → `E(64) = 67%` |
| `03_strong_mpi_scatter` (`754494`) | `c03-n25/26/22` + `c06-n01` | 3× Xeon Gold 5118 + 1× E5-2650 v3 | 48 (`4×12`) + 20 (`2×10`) | 2.30 / 3.20 GHz + 2.30 / 3.00 GHz | Head `c03-n25` `52.42 s` (`45.5×3.7/3.2 ≈ 52.6 s`); straggler `c06-n01` |
| `04_strong_omp` (`754496`) | `hpc3-c07-n06` | Intel Xeon Gold 6154 (Skylake-SP) | 72 (`4×18`, L2 1 MiB, L3 99 MiB) | **3.00** / 3.70 GHz | `3D Small P=1 = 45.44 s`; base/all-core turbo più alto → `E(64) = 86–89%` |
| `05_strong_hybrid` (`755143`) | `c05-n03/04` + `c07-n06` + `c06-n01` | 2× Gold 6140M + 1× Gold 6154 + 1× E5-2650 v3 | 72 + 72 + 20 | misto | Straggler `c06-n01`, efficienza relativa `P=4→64`: `96.5–101.2%` |
| `06_weak_scaling` (`755162`) | `c05-n03/04` + `c07-n06` + `c06-n01` | 2× Gold 6140M + 1× Gold 6154 + 1× E5-2650 v3 | 72 + 72 + 20 | misto | `P=1,2`: `5.70 s` (`Gold 6140M`); da `P=4` entra `c06-n01` → `9.81 s` = esatto `9.792 s` di `01_serial_baseline`! |
| `07_load_balancing` (`755163`) | `hpc3-c07-n10` | Intel Xeon Gold 6140M (Skylake-SP) | 72 (`4×18`, L2 1 MiB, L3 99 MiB) | 2.30 / 3.70 GHz | Singolo nodo omogeneo per tutti i paradigmi |

- **Spiegazione esatta del divario `02_strong_mpi_pack` (`67%`) vs `04_strong_omp_pack` (`88%`):**
  - Entrambi girano su nodi Skylake-SP a 72 core con identico **1-core Turbo a 3.70 GHz** → tempi a `P=1` identici (`45.50 s` vs `45.44 s`).
  - A 64 core, `Gold 6154` (base **3.00 GHz**, all-core turbo ~3.2+ GHz) mantiene ~86–88% della frequenza 1-core (`E(64) = 86–89%`), mentre `Gold 6140M` (base **2.30 GHz**, all-core turbo ~2.5–2.6 GHz) scende a ~70% della frequenza 1-core (`E(64) = 67%`).
  - Non è quindi un overhead di MPI vs OpenMP, ma il diverso **all-core Turbo headroom** fra `Gold 6140M` (`c07-n07`) e `Gold 6154` (`c07-n06`)!
- **Verifica quantitativa perfetta del Weak Scaling (`06` vs `01`):**
  - Su `hpc3-c06-n01` (Haswell `E5-2650 v3`), `01_serial_baseline.csv` misura `osc_1d (20M)` = **`9.792 s`**.
  - In `06_weak_scaling.csv`, appena entra `hpc3-c06-n01` a `P = 4`, `hybrid_block` misura `9.811 s` (`P=4`), `9.813 s` (`P=8`), `9.838 s` (`P=16`), `9.814 s` (`P=32`), `10.092 s` (`P=64`, 1.28 miliardi di pannelli) — coincidenza al **99.8%** con il tempo seriale di `c06-n01`!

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

---

## 6. Risultati Completati: `02_strong_mpi_pack`, `03_strong_mpi_scatter`, `04_strong_omp`
- **Tutti i 6 CSV completi (`CV < 1%`, zero righe mancanti):**
  - `results/strong_mpi_pack.csv` (178 righe), `results/strong_mpi_scatter.csv` (128 righe), `results/strong_omp_pack.csv` (213 righe), `results/omp_sched_{static,dynamic256,guided64}.csv` (15 righe ciascuno).
- **Prova sperimentale di Kahan su cluster (`strong_omp_pack.csv`, `osc_1d`, `M = 250M`, `P = 64`):**
  - `omp_block` (Kahan): `1.307 s`, `max_err = 3.64e-16`
  - `omp_fine` (senza Kahan): `1.293 s`, `max_err = 4.53e-15` (**12.5× peggiore** a parità di tempo).
- **Pure OpenMP single-node (`04`, `pack:excl`):**
  - Scala fino a `55–57×` su 64 core (`3D Large`: `185.57 s → 3.305 s`, `E = 87.7%`; `1D osc_1d`: `74.51 s → 1.307 s`, `E = 89.1%`).
  - **Firma Intel Turbo Boost:** efficienza `96–100%` per `T ∈ {1, 2, 4, 8}`, gradino netto tra `T = 8 → 16` (`~86%`, passaggio a frequenza Turbo all-core), poi raddoppio perfettamente lineare da `16 → 32 → 64`.
  - **`schedule(runtime)` su `3D Medium` (`P = 64`):** `dynamic,256` (`1.644 s`) e `guided,64` (`1.640 s`) superano `static` (`1.730 s`) di ~5% assorbendo micro-oscillazioni di frequenza/jitter tra core.
- **Pure MPI `pack:excl` (`02`) vs `scatter:excl` (`03`):**
  - `pack:excl` (`3D Large`): `189.92 s → 4.422 s` (`S = 42.95×`, `E = 67.1%`), con gradino netto tra `P = 8 → 16` (`90.5% → 72.8%`) seguito da raddoppio quasi perfetto `16 → 32 → 64` (verificare `lscpu` nei `.o*` di `02` e `04` per confrontare il modello CPU esatto).
  - `scatter:excl` (4 nodi × 16 core): efficienza **relativa da `P = 4` a `P = 64` del `92–96%`** (`3D Small`: `61.6×` / `96.3%`, `3D Medium`: `60.3×` / `94.2%`, `3D Large`: `60.0×` / `93.8%`, `1D`: `58.8×` / `91.8%`): con al massimo 16 core attivi per nodo, lo scaling multi-nodo evita il throttling all-core pesante e conferma overhead di rete MPI trascurabile.

---

## 7. Risultati Completati: `05_strong_hybrid`, `06_weak_scaling`, `07_load_balancing`
- **Tutti i CSV completi al 100% (1,108 righe totali in `results/*.csv`, zero errori o timeout).**
- **Hybrid Strong Scaling (`strong_hybrid.csv`, 4 nodi × `T` thread, `scatter:excl`):**
  - Efficienza relativa da `P = 4` a `P = 64` quasi ideale (**`96.5% – 101.2%`**):
    - `3D Small (126)`: `19.33 s → 1.235 s` (`S_rel = 62.61×`, `E_rel = 97.8%`)
    - `3D Medium (160)`: `41.15 s → 2.541 s` (`S_rel = 64.77×`, `E_rel = 101.2%`)
    - `3D Large (200)`: `78.73 s → 4.951 s` (`S_rel = 63.60×`, `E_rel = 99.4%`)
    - `1D osc_1d (250M)`: `30.66 s → 1.985 s` (`S_rel = 61.76×`, `E_rel = 96.5%`)
- **Hybrid Split `R × T` a `P = 64` (`hybrid_splits_p64.csv`):**
  - `4×16` (1 rank/nodo × 16 thread) batte `64×1` su tutti e 3 i dataset:
    - `3D Medium`: `2.541 s` vs `2.691 s` (~6% più veloce)
    - `3D Large`: `4.951 s` vs `5.084 s` (~3% più veloce)
    - `1D osc_1d`: `1.940 s` vs `2.195 s` (~13% più veloce)
- **Weak Scaling (`weak_scaling.csv`, `osc_1d`, 20M pannelli/core fino a 1.28B pannelli):**
  - `P = 1, 2` girano su nodi veloci (`5.70 s`, `E = 100%`).
  - A `P = 4` entra il nodo più lento del set di 4 nodi (`straggler`), causando un gradino netto a `9.81 s` (`hybrid`) / `10.36 s` (`mpi`).
  - Da `P = 4` a `P = 64` (da 80M a **1.28 miliardi** di pannelli) il tempo resta **completamente piatto**:
    - `hybrid_block`: `9.811 s → 9.813 s → 9.838 s → 9.814 s → 10.092 s` (**`97.2%` efficienza relativa da `P=4` a `P=64`**)
    - `mpi_block`: `10.357 s → 10.201 s → 10.134 s → 9.820 s → 10.027 s` (**`~100%` efficienza relativa da `P=4` a `P=64`**)
- **Load Balancing — 1D Composite sbilanciato (`lb_1d*.csv`, `heavy_peak_1d`, `M=30M`, `T_s = 42.94 s`):**
  - `block` (`mpi`/`omp`/`hybrid`) satura a `7.3× – 8.8×` a `P = 64` (`4.86 – 5.85 s`).
  - `cyclic` (`mpi`/`omp`/`hybrid`) e `omp_fine (dynamic,1024)` raggiungono **`46.9× – 50.1×`** (`0.857 – 0.916 s`, **5.5–6.5× più veloci**).
  - **`omp_fine (guided,64)` fallisce (`4.437 s`, `9.68×`):** `guided` assegna chunk enormi all'inizio del dominio, esattamente dove si concentrano i picchi `[0.05, 0.20]`.
  - **`hybrid_fine (dynamic,1024)` arriva solo a `12.31×` (`3.488 s`):** la partizione inter-rank è `block` (1 solo rank su 4 prende `[0, 0.25]` e i suoi 16 thread lo bilanciano internamente), confermando che il bilanciamento solo intra-nodo non basta se i rank MPI sono sbilanciati (`hybrid_cyclic` fa `47.19×`).
  - **Accuratezza Kahan su `heavy_peak_1d`:** `cyclic` con Kahan mantiene `4.4e-16 – 6.7e-16` vs `1.3e-14 – 5.6e-14` di `fine` senza Kahan (~80× peggiore).
- **Load Balancing — Deep-Tree Adaptive 1D (`lb_adaptive*.csv`, `heavy_peak_1d`, `M=64, order=1, tol=1e-10`, `T_s = 25.54 s`):**
  - A `P = 64`, **tutte** le strategie statiche e di solo bilanciamento dei pannelli iniziali (`mpi_block`, `mpi_cyclic`, `omp_block/cyclic/fine(dyn,1)`, `hybrid_block/cyclic/fine(dyn,1)` e `mpi_mw` unbounded `B=10^6`) si fermano a **`7.3× – 9.3×`** (`2.76 – 3.49 s`), limitate dai ~10 pannelli iniziali pesanti.
  - **`mpi_mw` con Local Budget spezza gli alberi adattivi dinamicamente su tutti i 63 worker** e mostra una curva a U / gomito da manuale a `P = 64`:
    - `B = 16`: `0.685 s` (`37.27×`, leggero overhead di comunicazione)
    - `B = 64`: `0.575 s` (`44.41×`)
    - **`B = 256` (ottimo):** **`0.560 s` (`45.57×`)** — **6.1× più veloce di `mpi_cyclic` e 5.0× più veloce di `omp_fine (dynamic,1)`!**
    - `B = 10^6` (unbounded): `3.490 s` (`7.32×`, crolla al livello statico).


