# SmogCast - Phase 1 Serial Baseline (CC425 PDC, Fall 2026)

**Members:** Muhmmad Ahsan Bashir (F20232661140), Muhmmad Talha Shamas (F2023266413), Abdul Majid (F2023266946)

## Contents
| File | Purpose |
|---|---|
| `serial.cpp` | Serial reference implementation (C++11, single thread, no external libraries) |
| `generate_smogcast_dataset.py` | Instructor's synthetic generator (same logic and seed 42), with grid size and output folder as optional arguments |
| `benchmark_results.txt` | Measured output of the 5-run benchmark on 64x64, 120x120, 256x256, 480x480 |
| `out_ds64/` | Sample output on the 64x64 dataset: `hourly_stats.csv`, `top20_hotspots.csv`, `final_field.csv` |

## Requirements
g++ with C++11 support (tested with g++ 14.2.0, MSYS2/UCRT64 on Windows) and Python 3 (standard library only).

## 1. Generate the input data
```
python generate_smogcast_dataset.py 64 64 ds64        # also: 120 120 ds120, 256 256 ds256, 480 480 ds480
```
Arguments: `ROWS COLS OUTPUT_DIR`. With no arguments it writes a 64x64 set to `SmogCast_Dataset`. Seed is fixed at 42, so the data are reproducible. Each folder contains `initial_conditions.csv`, `hourly_forcing.csv`, `metadata.json`. Input files are never modified by the program.

## 2. Build
```
g++ -O2 -std=c++11 -o serial serial.cpp
```

## 3. Run
```
serial.exe ds64 5 out_ds64        (Windows PowerShell:  .\serial.exe ds64 5 out_ds64)
./serial ds64 5 out_ds64          (Linux / macOS / WSL)
```
Usage: `serial <dataset_dir> [reps=1] [output_dir=out] [dx_m=auto] [lambda=2e-5] [K=50] [--ccp-dt]`
- `reps`: number of timed repetitions (the program prints each run, mean and min).
- `--ccp-dt`: use the CCP's worst-case |u|=|v|=3 m/s in the stability formula (gives 1,200 steps at 1 km and 5,232 at 250 m). Default uses the actual maximum wind in the data.

Expected result on 64x64 (any machine; timings differ):
```
CHECKSUM final: sum=114733.665825 mean=28.011149 max=40.221183
```
Other checksums: 120x120 sum=355223.263142; 256x256 sum=1434560.741277; 480x480 sum=4886008.216906.

## Model implemented (from the CCP statement)
C(n+1)[i,j] = C[i,j] + dt * ( K*(C[i+1,j]+C[i-1,j]+C[i,j+1]+C[i,j-1]-4C[i,j])/dx^2 - A[i,j] - lambda*C[i,j] + S[i,j] )

- A = first-order upwind advection: u*(C[i,j]-C[i,j-1])/dx if u>0, else u*(C[i,j+1]-C[i,j])/dx; same for v along rows.
- 5-point stencil, explicit Euler, **double buffered**: all cells are read from `cur` and written to `nxt`; the arrays are swapped only after the whole step.
- dt = 3600 / ceil(3600 / dt_max), dt_max = 0.9 / ((|u|max+|v|max)/dx + 4K/dx^2), so an integer number of steps fills each hour.
- Emission S is read in ug/m3/h and converted to ug/m3/s. Forcing is constant within each hour.
- Zero-gradient boundaries; negative values clamped to 0.

**Assumptions (to confirm with the instructor):** lambda = 2e-5 /s (not given); dx = 120 km / columns; no extra boundary inflow; temperature and humidity are read but unused; the dataset has no district mask or population grid, so statistics are region-wide. See `01_Problem_Analysis.pdf`.

## Outputs
- `hourly_stats.csv`: hour, mean PM2.5, max PM2.5, cells > 150, cells > 250 ug/m3
- `top20_hotspots.csv`: the 20 highest cells at hour 48
- `final_field.csv`: full field at hour 48 (reference for Phase 2)

## Verification
- Independent NumPy implementation of the same equations agrees with the C++ output on 64x64 (sum 114733.665825, max 40.221183).
- 256x256 checksum matches the reference run.
- Step counts from the stability formula reproduce the CCP work table when `--ccp-dt` is used (1,200 / 5,232 steps).

## Timing method
Wall-clock `std::chrono::steady_clock` around the full 48-hour simulation (all steps plus hourly reductions), excluding file reading and output writing. Each run prints a stencil / reductions split. See `04_Baseline_Performance.pdf`.

## AI assistance disclosure
AI (Claude, Anthropic) was used to understand the problem and to help write the reports.

## References
Instructor-provided CCP statement, SmogCast Phase Guidelines and Dataset Generation Guide; I. Foster, *Designing and Building Parallel Programs*.
