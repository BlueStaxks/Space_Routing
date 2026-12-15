# Progress log

Work order from `ROUTE_SEARCH_BRIEF.md` section 9. Times are wall clock on the RTX 5080.

## Step 0: safety net

Commits `cc590f2`, `cea3a21` (on top of `d55cc31`, the untouched code).

- `git init` with `.gitignore` for `x64/`, `.vs/`, `CudaRuntime1/`, `*.bin` and `out/`.
  `ephemeris.bin` stays on disk but is not in git.
- Build: neither configuration built as found. The user-wide vcpkg integration now
  points at `C:\Projects\vcpkg`, which has no GLEW/GLFW/GLM, and the Debug paths
  pointed at the unzipped-never `pre_installations` folders. Both configurations
  now use `..\vcpkg\installed\x64-windows` (debug libs for Debug), target `sm_120`,
  and copy the GLEW/GLFW DLLs next to the exe. Implicit vcpkg integration is off.
- **Deviation:** CUDA 13.2 refuses the MSVC 14.52 STL ("expected CUDA 13.4 or
  newer"), and `cudafe++` then crashes. `_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH`
  is defined for the CUDA compile. Remove it once CUDA 13.4+ is installed.
- `--headless --bench phase1 [--grid N] [--out-dir DIR]` runs the old Phase 1
  without a window and writes the porkchop PNG, raw coarse heatmap, survivors and
  a summary to `out/`.
- **Bug fixed:** the Phase 1 fine pass wrote to a null heatmap pointer and always
  died with "illegal memory access". The coarse PNG matched the committed
  `tli_porkchop_coarse.png` byte for byte before the fix.
- **Deviation:** a full 500x500 Release run takes more than 5 minutes (coarse
  pass about 5 min; the fine pass runs survivors for the whole week), so the
  baseline uses `--grid 100` (10 000 threads per pass). No Debug baseline was run
  (skipped on Henry's request).

Baseline, Release, `--grid 100`:

| | value |
| --- | --- |
| coarse pass | 21.0 s, 604 survivors |
| fine pass | 29.7 s, 8884 survivors |
| heatmap hash | `2aecaa0bf85ba9af` |
| survivor hash (sorted) | `50c3a89a4c986160` |

## Step 1: refactor, same behaviour

- `compute.cu` split into `force_model.cuh` (1.5PN pull, unchanged maths),
  `propagator.cuh` (the one ship step, still semi-implicit Euler),
  `legacy_phase1.cu` (Phase 1 kernels and worker, on the shared step),
  `nbody.cu`, `viz_kernels.cu`. `main.cpp` split into `app.cpp` (window, input,
  loop), `solar_system_data.cpp`, `headless.cpp` and a small `main.cpp`.
  `config.h` holds `MissionConfig`; kernels take it by value.
- Phase 2 deleted (kernel, worker, key 2, buffers, winner logic).
- `glabals.cpp` renamed `globals.cpp`.
- Live mode now saves its week to `out/ephemeris_live.bin`; it used to overwrite
  `ephemeris.bin`.
- Check: `--bench phase1 --grid 100` gives the same coarse heatmap (byte
  identical) and the same 604 / 8884 survivors with the same sorted hash.
  Time 49.6 s.
- GPU use for steps 0-1: three Release Phase 1 runs (two full-grid attempts of
  about 5 min each, stopped or crashed in the fine pass, then 51 s and 50 s on
  the 100x100 grid).
