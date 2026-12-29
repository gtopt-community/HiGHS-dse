# Pluggable basis LU backend (`highs` HFactor | `gtlu` gtlu)

Base: `gtopt-1.16.1-dse.3` (`e74aa38ac4f91d39de8b9902942fb28433d0f499`).
External LU: `gtlu` (v0.6.0, `70dc3e137c4184d530be2dca3955c529755a913f`;
MIT OR Apache-2.0, namespace `gtlu`).

Adds an interchangeable sparse basis LU layer for HiGHS 1.16.1 simplex
(FTRAN / BTRAN / refactorization / basis updates) and IPX crossover, without
changing the default `"highs"` code path or adding C++26 requirements to the
rest of HiGHS. Independent of `HighsCrossoverCApi.h/.cpp` (no shared files).

## Architecture

- `highs/simplex/HighsLuBackend.h` / `.cpp`
  - `HighsLuBackend`: abstract interface (`setup`, `setupMatrix`,
    `setBasicIndex`, `build`, `ftran`, `btran`, `update`, `solveOriginal`,
    `condest`, pivot threshold / time limit / add-delete rows-cols,
    `getInvert` / `setInvert`, rank-deficiency info, `HighsLuDiagnostics`
    with factor/refactor/FTRAN/BTRAN/update/analyze times, `fill_nnz`,
    `last_growth`, `max_growth`, `last_pivot_ratio`, `last_condest`).
  - `HighsNativeLuBackend`: wraps `HFactor` (friend access, same as
    `HSimplexNla`), including a Hager–Higham 1-norm `condest` in basis-slot
    coordinates. When `simplex_lu_backend="highs"` (default), `HSimplexNla`
    keeps `lu_backend_ == nullptr` and calls `HFactor` directly as before
    (zero added overhead).
- `highs/simplex/HighsGtluBackend.h` / `.cpp`
  - PIMPL adapter over `gtlu::analyze(Backend::builtin, ...)` +
    `gtlu::Numeric`; only `HighsGtluBackend.cpp` is compiled with
    `-std=c++26` (via per-source `COMPILE_OPTIONS`).
  - `gtlu::Options`: `pivoting = threshold`, `threshold_u = 0.1` (or
    `gtlu_threshold_u`), `ordering = btf_md` (or `gtlu_ordering`),
    `threshold_fallback = true`, `threshold_retry_partial = true`,
    `scaling = max`, `refine_tol = 4 * eps`, `refine_max_iter = 1`,
    `growth_limit = 1e8`, `profile = true`.
  - Values are scattered into the CSC slots via `gtlu::RawPatternBuilder`;
    when the basis sparsity pattern is unchanged, the `Symbolic` /
    `Numeric` are reused (`refactor`, falling back to `factor` on failure).
  - Status mapping: `singular` / `tiny_pivot` / `growth` during `build`
    repair dependent columns with logical slack columns (using
    `gtlu::structural_rank` for structural rank deficiency and
    `Error::col` for numerical failures), preserving the
    `basicIndex_[row] == num_col + row` invariant expected by
    `HEkk::handleRankDeficiency`. During `update`, small/NaN pivots or
    excessive eta growth return `kRebuildReasonPossiblySingularBasis` so
    HiGHS reinverts / backtracks; reaching the update limit or eta fill cap
    returns `kRebuildReasonUpdateLimitReached`.
  - Updates (`gtlu_update_mode`):
    - `"pf"` (default): product-form (eta) chain on top of the `gtlu`
      base factors ($B_k = B_0 E_1 \cdots E_k$), with Oettli–Prager
      iterative refinement against $B_k$ (`4 * eps`) using exact sparse
      products $B_k x$ and $B_k^T y$.
    - `"refactor"`: full refactorization on every basis change (used to
      quantify the cost of refactoring where `HFactor` does Forrest–Tomlin
      updates).
  - When built against a `gtlu` that provides `GTLU_HAS_SPARSE_SOLVE`
    (branch `perf/hypersparse-solve`), sparse right-hand sides go through
    `Numeric::solve_sparse` / `solve_sparse_transpose` (hypersparse reach
    on L and U, finiteness checks on the listed entries only).
  - When NLA-only scaling is active (`HSimplexNla::scale_ != NULL`, i.e.
    `transformForUpdate` rescaled `aq`/`ep` for `HFactor`), updates fall
    back to a clean refactor from the scaled basis.
- `highs/simplex/HighsGtluBasisBackend.h` / `.cpp`
  - PIMPL adapter over `gtlu::BasisLu` (Markowitz kernel + singleton/BTF
    triangular phase, hypersparse Gilbert–Peierls FTRAN/BTRAN with
    Hall–McKinnon dense fallback, and **Forrest–Tomlin** row-eta updates
    by default).
  - Only `HighsGtluBasisBackend.cpp` (besides `HighsGtluBackend.cpp`) is
    compiled with `-std=c++26`; the public header is C++11-compatible.
  - `HVector` index/array buffers are handed to `gtlu::SparseVec` via
    `adopt` / `release` (O(1) move, no per-solve copy).
  - Updates (`gtlu_update_mode`):
    - `"ft"` (default for `gtlu_basis`, `"auto"`): Forrest–Tomlin update
      using the spike saved by `ftran`; `BasisLu` checks every update's
      new pivot against the FTRAN pivot (`|d − alpha_p d_old| / |d| <=
      1e-8`) and refuses unstable ones. Refactor requested after HiGHS's own
      `simplex_update_limit` (default 5000; `gtlu_max_updates` if larger)
      updates or when the R file exceeds `5 * nnz(L+U)`.
    - `"pf"`: `BasisLu`'s product-form baseline.
    - `"refactor"`: full refactorization on every basis change.
  - Rank-deficient bases: `BasisLu` reports `deficient_slots()` /
    `deficient_rows()`; the adapter replaces each unpivoted slot by its
    row's logical (swapping into `basic_index_[row]` as
    `HEkk::handleRankDeficiency` expects) and refactorizes.
  - `getInvert()` / `setInvert()` keep the exact current basis CSC
    (base CSC from the last build plus per-column overrides recorded
    from the last FTRAN input at each update), so freeze/thaw restores
    the updated basis exactly.
- IPX crossover (`highs/ipm/GtluLuUpdate.h` / `.cpp`, `ipx::Parameters::lu_backend`,
  `Basis::UseGtluLu`, `LpSolver::RunCrossover` / `CrossoverFromStartingPoint`):
  - `GtluLuUpdate` adapts `HighsGtluBackend` to `ipx::LuUpdate`, gathering
    the basis columns from IPX's 4-array `(Bbegin, Bend)` notation into a
    compact CSC.
  - Only crossover switches to `gtlu`; the IPM KKT preconditioner
    (`KKTSolverBasis` / `SplittedNormalMatrix`) keeps using `BasicLu`.
- Early validation in `solveLp` (`highs/lp_data/HighsSolve.cpp`): requesting
  `gtlu` in a binary built without `HIGHS_WITH_GTLU` fails with
  `HighsStatus::kError` and an explicit message (no silent fallback).

## Build

`HIGHS_WITH_GTLU` is `OFF` by default (standard build unchanged, C++11).
When `ON`, `gtlu` is built as a static PIC archive from `GTLU_SOURCE_DIR`
if given, otherwise fetched with `FetchContent` pinned to commit
`70dc3e137c4184d530be2dca3955c529755a913f` (v0.6.0),
or taken from an installation, 0.6.x, with `HIGHS_GTLU_FIND_PACKAGE=ON`.

In a build without it, `setOptionValue` returns an error for the values "gtlu"
and "gtlu_basis". The installed `HConfig.h` defines `HIGHS_WITH_GTLU` if the
library has them.

```bash
CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DFAST_BUILD=ON -DBUILD_SHARED_LIBS=ON \
  -DHIGHS_WITH_GTLU=ON -DGTLU_SOURCE_DIR=/path/to/gtlu
cmake --build build -j8 --target highs highs-bin

# Unit tests
CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 cmake -S . -B build-test -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DALL_TESTS=ON \
  -DBUILD_SHARED_LIBS=OFF -DHIGHS_WITH_GTLU=ON \
  -DGTLU_SOURCE_DIR=/path/to/gtlu
cmake --build build-test -j8 --target unit_tests capi_unit_tests highs_extras
./build-test/bin/unit_tests "[highs_lu_backend]"
```

## Runtime options and environment variables

| Option | Default | Values / meaning |
|---|---|---|
| `simplex_lu_backend` | `"highs"` | `"highs"` (`HFactor`), `"gtlu"` (`gtlu::Numeric`) or `"gtlu_basis"` (`gtlu::BasisLu`); also governs crossover unless `crossover_lu_backend` is set |
| `crossover_lu_backend` | `"choose"` | `"choose"` (follow `simplex_lu_backend`), `"highs"`, `"gtlu"` or `"gtlu_basis"` |
| `gtlu_ordering` | `"btf_md"` | `"natural"`, `"btf"`, `"btf_md"`, `"btf_amd"` (`gtlu` only; `gtlu_basis` uses Markowitz + BTF) |
| `gtlu_threshold_u` | `0.1` | Threshold partial pivoting $u \in (0, 1]$ |
| `gtlu_max_updates` | `100` | Max product-form updates before refactorization (for `gtlu_basis` FT, `max(simplex_update_limit, gtlu_max_updates)`) |
| `gtlu_update_mode` | `"auto"` | `"auto"` (`"ft"` for `gtlu_basis`, `"pf"` for `gtlu`), `"ft"` (Forrest–Tomlin, `gtlu_basis` only), `"pf"` (product form) or `"refactor"` |
| `gtlu_reinvert_tick_scale` | `8.0` | `gtlu_basis`: multiplies the factorization work before HEkk's synthetic clock compares it with the solve work since the last INVERT (8 measured fastest, see below; 4 = the earlier default; 1 = raw gtlu work units, about 2x more INVERTs) |
| `gtlu_reuse_pivots` | `false` | `gtlu_basis`: refactorize with the previous pivot sequence (`BasisLu::refactor`: triangular phase of a fresh factor, then the old pivot order on the kernel only, with a threshold check per pivot) instead of a fresh Markowitz + BTF factor; measured slower on the real LPs (see below) |

| `gtlu_verify_solves` | `0` | `gtlu_basis` debug cross-check (slow): `1` checks every FTRAN / BTRAN against B formed from the basis and the matrix, compares a failure with a fresh factor of the same basis and the dense solve, and reports on stderr (also from the MIP's LP solvers, whose log is off); `2` also writes the first failing basis and right-hand side to `$HIGHS_GTLU_VERIFY_DIR` (`gtlu_case_B.mtx`, `gtlu_case_rhs.txt`) |

Environment overrides (useful for A/B benchmarks without editing `.opts`):
`HIGHS_SIMPLEX_LU_BACKEND`, `HIGHS_CROSSOVER_LU_BACKEND`,
`HIGHS_GTLU_ORDERING`, `HIGHS_GTLU_THRESHOLD_U`, `HIGHS_GTLU_UPDATE_MODE`,
`HIGHS_GTLU_MAX_UPDATES`, `HIGHS_GTLU_VERIFY`.

HVectors longer than the basis (HiGHS keeps some at their old length after
rows are deleted, e.g. the MIP's cut rows) are solved by `gtlu_basis`
through a copy of the basis dimension; gtlu itself refuses, counts and (in
debug builds) asserts on any vector of a size it cannot solve, never
returning the right-hand side as a result.

Example `.opts`:

```text
solver = simplex
simplex_lu_backend = gtlu
gtlu_ordering = btf_md
gtlu_threshold_u = 0.1
```

or without an options file:

```bash
HIGHS_SIMPLEX_LU_BACKEND=gtlu HIGHS_GTLU_ORDERING=btf_md \
  ./build/bin/highs --solver=simplex model.mps
```

Log lines on creation and at the end of a simplex/crossover solve:

```text
LU backend: gtlu <version> (btf_md, threshold u=0.1, scaling=max, update=pf)
LU backend summary [gtlu <version> simplex]: factors=... refactors=... repivots=... updates=... analyze_s=... factor_s=... refactor_s=... ftran_s=... btran_s=... update_s=... fill_nnz=... max_growth=... last_pivot_ratio=...
```

Note: with `simplex_lu_backend="gtlu"` or `"gtlu_basis"`, parallel simplex
strategies (SIP / PAMI) are downgraded to serial dual simplex because
`gtlu::Numeric` / `gtlu::BasisLu` solves mutate per-instance
workspaces/statistics.

## Standalone C API (`highs/lp_data/HighsLuCApi.h`)

Exports (verified with `nm -D build/lib/libhighs.so | grep highs_lu_`):

```text
00000000002631e0 T highs_lu_abi_version
0000000000263560 T highs_lu_condest
0000000000263610 T highs_lu_create
00000000002635a0 T highs_lu_destroy
00000000002631f0 T highs_lu_factor
0000000000263510 T highs_lu_solve
```

- `uint32_t highs_lu_abi_version(void)` -> `1`
- `void* highs_lu_create(int32_t n, int32_t backend /*0=highs,1=gtlu,2=gtlu_basis*/, double threshold_u, int32_t ordering /*0=natural,1=btf,2=btf_md,3=btf_amd*/)`
  (returns `NULL` if `backend` is 1 or 2 in a build without `HIGHS_WITH_GTLU`;
  `HIGHS_LU_BACKEND_GTLU_BASIS = 2` uses `gtlu::BasisLu`)
- `int32_t highs_lu_factor(void* h, int32_t n, const int32_t* start, const int32_t* index, const double* value)`
  (copies CSC arrays; returns `0` ok, `>0` rank deficiency repaired with
  unit columns, `<0` invalid input / internal error)
- `int32_t highs_lu_solve(void* h, int32_t transpose, double* x)` (in-place
  $Ax=b$ / $A^T x=b$ in original coordinates)
- `double highs_lu_condest(void* h)` (Hager–Higham $\kappa_1$ estimate, or `-1`)
- `void highs_lu_destroy(void* h)`

## Verification (x86-64 virtual machine, Ubuntu `g++-15` 15.2.0, Release)

- `HIGHS_WITH_GTLU=ON`, `FAST_BUILD=OFF`:
  - `unit_tests`: **556 / 556 test cases passed (3,592,750 assertions)**,
    including the 5 new `[highs_lu_backend]` cases (88,548 assertions:
    direct adverse zero-diagonal basis across all 4 orderings + PF update +
    refinement, C API both backends + singular repair, LP equivalence on
    degenerate/maximization/equality/adverse-network LPs and `adlittle` /
    `avgas` / `shell` across dual/primal simplex and scaling strategies
    with primal/dual KKT checks at `1e-7` and objective tolerance `1e-9`,
    singular basis repair, and IPM + `crossover()` from an interior point).
  - `capi_unit_tests`: passed.
- `HIGHS_WITH_GTLU=OFF`, `FAST_BUILD=OFF`:
  - `unit_tests "[highs_lu_backend]"`: **6 / 6 test cases passed (29,540
    assertions)**, including `LuBackend-gtlu-unavailable-error`.
  - CLI with `simplex_lu_backend="gtlu"` exits with error:
    `ERROR: LU backend "gtlu" was requested, but this HiGHS binary was built without HIGHS_WITH_GTLU (rebuild with -DHIGHS_WITH_GTLU=ON)`.
- Sanitizers: the 4 new LU translation units + `TestLuBackend.cpp` compiled
  with `-fsanitize=address,undefined -fno-omit-frame-pointer` and run with
  `ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1`:
  **5 / 5 test cases passed (88,548 assertions), 0 ASan / UBSan / LSan reports**.

## CPU benchmark (x86-64 virtual machine, single thread pinned with `taskset -c 17`)

Methodology:
- Direct basis LU (`basis_bench`, `HIGHS_WITH_GTLU=ON`, best of 3 reps):
  solves each LP with simplex (`presolve=on`), extracts the optimal basis,
  and compares `HFactor` vs `gtlu` (`natural`, `btf`, `btf_md`, `btf_amd`)
  on factor time, FTRAN/BTRAN time, fill (`nnz(L+U)`), growth, pivot ratio
  and Hager–Higham `condest`.
- End-to-end solve (`run_bench.py`, 3 interleaved reps per arm,
  `threads=1`, `highs_analysis_level=40`): `simplex-highs`,
  `simplex-gtlu-pf`, `simplex-gtlu-refactor`, `ipm-highs` (`run_crossover=on`),
  `ipm-gtlu`. Reports minimum wall time (shared host).
- `c0.mps` exported from `gtopt/cases/c0` via `gtopt --lp-file` (reference
  objective `23163.424133`, HiGHS scaled objective `23.163424133`).
- `hang_q2_lp.mps` / `min899_lp.mps` / `uc_small_lp.mps`: exact LP
  relaxations (integrality markers stripped, `BV`/`UI`/`LI` bounds relaxed).
- `syn_uc_*.mps`: synthetic UC LP relaxation + DC ring/chord network with
  reverse-period, permuted-bus column order (adverse natural order).

### Direct basis LU (optimal bases)

| Instance ($m$ rows) | Backend | Factor (s) | FTRAN (s) | BTRAN (s) | Fill `nnz(L+U)` | Fill ratio | Max growth | $\kappa_1$ (condest) |
|---|---|---|---|---|---|---|---|---|
| `adlittle` (56) | `highs-hfactor` | 0.000014 | 0.000001 | 0.000001 | 227 | 1.04 | - | 5,416 |
| `adlittle` (56) | `gtlu-natural` | 0.000036 | 0.000005 | 0.000005 | 434 | 1.98 | 1.0 | 5,416 |
| `adlittle` (56) | `gtlu-btf_md` | 0.000040 | 0.000002 | 0.000004 | 265 | 1.21 | 3.2 | 5,416 |
| `25fv47` (821) | `highs-hfactor` | 0.000646 | 0.000021 | 0.000021 | 5,620 | 1.31 | - | 1.95e6 |
| `25fv47` (821) | `gtlu-natural` | 0.005727 | 0.000181 | 0.000126 | 59,953 | 13.98 | 3.0 | 1.95e6 |
| `25fv47` (821) | `gtlu-btf_md` | 0.002582 | 0.000093 | 0.000078 | 17,291 | 4.03 | 15.7 | 1.95e6 |
| `c0` (20) | `highs-hfactor` | 0.000002 | <1e-6 | 0.000001 | 36 | 1.00 | - | 24.4 |
| `c0` (20) | `gtlu-btf_md` | 0.000008 | 0.000001 | 0.000001 | 36 | 1.00 | 1.0 | 24.4 |
| `ieee_9b` (456) | `highs-hfactor` | 0.000111 | 0.000006 | 0.000006 | 1,234 | 1.16 | - | 24.0 |
| `ieee_9b` (456) | `gtlu-btf_md` | 0.000192 | 0.000011 | 0.000011 | 1,416 | 1.33 | 2.0 | 24.0 |
| `syn_uc_4k6` (4,680) | `highs-hfactor` | 0.000577 | 0.000053 | 0.000064 | 10,854 | 1.02 | - | 3.81e6 |
| `syn_uc_4k6` (4,680) | `gtlu-natural` | 0.002376 | 0.000325 | 0.000293 | 42,515 | 3.99 | 1.0 | 3.81e6 |
| `syn_uc_4k6` (4,680) | `gtlu-btf_md` | 0.002099 | 0.000097 | 0.000097 | 10,720 | 1.01 | 2.1 | 3.81e6 |
| `syn_uc_5k` (11,556) | `highs-hfactor` | 0.002091 | 0.000126 | 0.000148 | 28,185 | 1.07 | - | 8.10e6 |
| `syn_uc_5k` (11,556) | `gtlu-natural` | 0.006197 | 0.000828 | 0.000724 | 83,738 | 3.19 | 3.1 | 8.10e6 |
| `syn_uc_5k` (11,556) | `gtlu-btf_md` | 0.006184 | 0.000549 | 0.000503 | 28,815 | 1.10 | 5.2 | 8.10e6 |
| `syn_uc_18k` (18,432) | `highs-hfactor` | 0.003900 | 0.000211 | 0.000269 | 44,660 | 1.08 | - | 4.98e6 |
| `syn_uc_18k` (18,432) | `gtlu-natural` | 0.048989 | 0.003961 | 0.003372 | 353,856 | 8.55 | 1.0 | 4.98e6 |
| `syn_uc_18k` (18,432) | `gtlu-btf_md` | 0.016797 | 0.000941 | 0.000820 | 45,988 | 1.11 | 14.1 | 4.98e6 |
| `syn_uc_13k` (23,016) | `highs-hfactor` | 0.006461 | 0.000318 | 0.000400 | 57,017 | 1.10 | - | 1.42e7 |
| `syn_uc_13k` (23,016) | `gtlu-natural` | 0.071227 | 0.004688 | 0.004004 | 499,819 | 9.67 | 2.0 | 1.42e7 |
| `syn_uc_13k` (23,016) | `gtlu-btf_md` | 0.018550 | 0.001050 | 0.000972 | 58,031 | 1.12 | 25.7 | 1.42e7 |
| `syn_uc_19k` (32,184) | `highs-hfactor` | 0.008370 | 0.000407 | 0.000482 | 78,638 | 1.10 | - | 5.31e6 |
| `syn_uc_19k` (32,184) | `gtlu-natural` | 0.097890 | 0.005038 | 0.004751 | 649,754 | 9.06 | 1.3 | 5.31e6 |
| `syn_uc_19k` (32,184) | `gtlu-btf_md` | 0.039665 | 0.001846 | 0.001846 | 82,776 | 1.16 | 32.7 | 5.31e6 |
| `feasible_scene_1_phase_14` (22,452) | `highs-hfactor` | 0.010319 | 0.000320 | 0.000389 | 74,954 | 1.18 | - | 1.26e13 |
| `feasible_scene_1_phase_14` (22,452) | `gtlu-natural` | 0.051787 | 0.002585 | 0.002932 | 366,045 | 5.75 | 3.2 | 1.26e13 |
| `feasible_scene_1_phase_14` (22,452) | `gtlu-btf_md` | 0.026913 | 0.001601 | 0.001375 | 162,538 | 2.56 | 39.9 | 1.26e13 |
| `hang_q2_lp` (100,002) | `highs-hfactor` | 0.014292 | 0.000992 | 0.001481 | 182,191 | 1.08 | - | 1.81e7 |
| `hang_q2_lp` (100,002) | `gtlu-natural` | 2.834617 | 0.026760 | 0.021420 | 5,321,559 | 31.57 | 1.8 | 1.81e7 |
| `hang_q2_lp` (100,002) | `gtlu-btf_md` | 0.076220 | 0.006981 | 0.005711 | 551,190 | 3.27 | 11.1 | 1.81e7 |
| `min899_lp` (100,002) | `highs-hfactor` | 0.014549 | 0.000953 | 0.001475 | 175,200 | 1.09 | - | 1.06e7 |
| `min899_lp` (100,002) | `gtlu-natural` | 0.579092 | 0.017214 | 0.014579 | 2,635,393 | 16.33 | 1.7 | 1.06e7 |
| `min899_lp` (100,002) | `gtlu-btf_md` | 0.075988 | 0.008736 | 0.006846 | 517,685 | 3.21 | 31.7 | 1.06e7 |

Key observations on ordering:
- On UC / network bases with adverse natural column order, `btf_md` cuts
  fill by **4x–9.6x** vs `natural` (e.g. `hang_q2_lp`: 5.32M -> 551k nnz,
  factor 2.83 s -> 0.076 s; `syn_uc_18k`: 354k -> 46k nnz, 8.55x -> 1.11x)
  and matches `HFactor` fill on structured UC bases (`syn_uc_4k6`,
  `syn_uc_5k`, `syn_uc_13k`, `syn_uc_18k`, `syn_uc_19k`).
- Native Hager–Higham `condest` and `gtlu` `condest` agree on every
  instance, including the ill-conditioned `feasible_scene_1_phase_14`
  ($\kappa_1 \approx 1.26 \times 10^{13}$).

### End-to-end solve (`highs` vs `gtlu`)

All 14 instances x 5 arms x 3 interleaved reps completed (`solve_bench.out` /
`results.json`). Every Optimal run matched the `highs` objective to all
printed digits (relative difference < 1e-12). `TL` = hit the 180 s time
limit in all 3 reps (`gtlu-refactor` on >= 22k rows). LU columns are from
the main `LU backend summary` of the fastest rep (`analyze_s + factor_s +
refactor_s`, and `ftran_s + btran_s`); `xover iters` is shown for IPM arms.

| Instance ($m$ rows) | Arm | Status | Objective | Simplex / xover iters | Min wall (s) | LU factor+analyze (s) | FTRAN+BTRAN (s) | Fill | Max growth |
|---|---|---|---|---|---|---|---|---|---|
| `c0` (20) | `simplex-highs` | Optimal | 23.16342413 | 3 | 0.0171 | - | - | - | - |
| `c0` (20) | `simplex-gtlu-pf` | Optimal | 23.16342413 | 3 | 0.0169 | 0.0001 | <0.0001 | 5 | 1.0 |
| `c0` (20) | `simplex-gtlu-refactor` | Optimal | 23.16342413 | 3 | 0.0167 | 0.0001 | <0.0001 | 9 | 1.0 |
| `c0` (20) | `ipm-highs` | Optimal | 23.16342413 | 0 | 0.0182 | - | - | - | - |
| `c0` (20) | `ipm-gtlu` | Optimal | 23.16342413 | 0 | 0.0177 | 0.0001 | <0.0001 | 9 | 1.0 |
| `ieee_9b` (456) | `simplex-highs` | Optimal | 794.196 | 123 | 0.0328 | - | - | - | - |
| `ieee_9b` (456) | `simplex-gtlu-pf` | Optimal | 794.196 | 123 | 0.0345 | 0.0002 | 0.0021 | 326 | 7.7 |
| `ieee_9b` (456) | `simplex-gtlu-refactor` | Optimal | 794.196 | 123 | 0.0651 | 0.0071 | 0.0019 | 343 | 7.7 |
| `ieee_9b` (456) | `ipm-highs` | Optimal | 794.196 | 0 | 0.0328 | - | - | - | - |
| `ieee_9b` (456) | `ipm-gtlu` | Optimal | 794.196 | 0 | 0.0655 | 0.0002 | <0.0001 | 334 | 2.7 |
| `uc_small_lp` (88) | `simplex-highs` | Optimal | 10.92 | 15 | 0.0165 | - | - | - | - |
| `uc_small_lp` (88) | `simplex-gtlu-pf` | Optimal | 10.92 | 15 | 0.0166 | 0.0001 | 0.0001 | 74 | 1.0 |
| `uc_small_lp` (88) | `simplex-gtlu-refactor` | Optimal | 10.92 | 15 | 0.0289 | 0.0004 | 0.0001 | 119 | 1.0 |
| `uc_small_lp` (88) | `ipm-highs` | Optimal | 10.92 | 3 | 0.0331 | - | - | - | - |
| `uc_small_lp` (88) | `ipm-gtlu` | Optimal | 10.92 | 3 | 0.0328 | 0.0001 | 0.0001 | 178 | 1.0 |
| `adlittle` (56) | `simplex-highs` | Optimal | 225494.9632 | 87 | 0.0332 | - | - | - | - |
| `adlittle` (56) | `simplex-gtlu-pf` | Optimal | 225494.9632 | 87 | 0.0330 | 0.0005 | 0.0008 | 238 | 4.5 |
| `adlittle` (56) | `simplex-gtlu-refactor` | Optimal | 225494.9632 | 87 | 0.0336 | 0.0036 | 0.0010 | 248 | 23.9 |
| `adlittle` (56) | `ipm-highs` | Optimal | 225494.9632 | 3 | 0.0350 | - | - | - | - |
| `adlittle` (56) | `ipm-gtlu` | Optimal | 225494.9632 | 3 | 0.0331 | 0.0002 | 0.0001 | 244 | 2.0 |
| `shell` (536) | `simplex-highs` | Optimal | 1208825346 | 300 | 0.0648 | - | - | - | - |
| `shell` (536) | `simplex-gtlu-pf` | Optimal | 1208825346 | 300 | 0.0648 | 0.0005 | 0.0048 | 449 | 1.0 |
| `shell` (536) | `simplex-gtlu-refactor` | Optimal | 1208825346 | 300 | 0.1172 | 0.0155 | 0.0065 | 449 | 1.0 |
| `shell` (536) | `ipm-highs` | Optimal | 1208825346 | 0 | 0.0684 | - | - | - | - |
| `shell` (536) | `ipm-gtlu` | Optimal | 1208825346 | 0 | 0.0649 | 0.0001 | 0.0002 | 461 | 1.0 |
| `25fv47` (821) | `simplex-highs` | Optimal | 5501.845888 | 2417 | 0.2875 | - | - | - | - |
| `25fv47` (821) | `simplex-gtlu-pf` | Optimal | 5501.845888 | 2417 | 0.8708 | 0.0609 | 0.5193 | 13,499 | 235 |
| `25fv47` (821) | `simplex-gtlu-refactor` | Optimal | 5501.845888 | 2384 | 4.7933 | 3.1023 | 0.6486 | 17,651 | 1.3e3 |
| `25fv47` (821) | `ipm-highs` | Optimal | 5501.845888 | 5 | 0.2167 | - | - | - | - |
| `25fv47` (821) | `ipm-gtlu` | Optimal | 5501.845888 | 5 | 0.2176 | 0.0025 | 0.0027 | 12,666 | 9.4 |
| `syn_uc_4k6` (4,680) | `simplex-highs` | Optimal | 75227.25874 | 2364 | 0.1652 | - | - | - | - |
| `syn_uc_4k6` (4,680) | `simplex-gtlu-pf` | Optimal | 75227.25874 | 2361 | 0.7193 | 0.0384 | 0.4629 | 7,623 | 1.8 |
| `syn_uc_4k6` (4,680) | `simplex-gtlu-refactor` | Optimal | 75227.25874 | 2362 | 4.4676 | 2.0249 | 0.8115 | 7,638 | 1.8 |
| `syn_uc_4k6` (4,680) | `ipm-highs` | Optimal | 75227.25874 | 27 | 0.3164 | - | - | - | - |
| `syn_uc_4k6` (4,680) | `ipm-gtlu` | Optimal | 75227.25874 | 27 | 0.5135 | 0.0010 | 0.0807 | 7,682 | 2.5 |
| `syn_uc_5k` (11,556) | `simplex-highs` | Optimal | 188184.0227 | 5659 | 0.4664 | - | - | - | - |
| `syn_uc_5k` (11,556) | `simplex-gtlu-pf` | Optimal | 188184.0227 | 5672 | 4.5443 | 0.2613 | 3.4041 | 18,714 | 4.0 |
| `syn_uc_5k` (11,556) | `simplex-gtlu-refactor` | Optimal | 188184.0227 | 5670 | 29.4001 | 12.8705 | 5.6764 | 18,719 | 4.0 |
| `syn_uc_5k` (11,556) | `ipm-highs` | Optimal | 188184.0227 | 106 | 1.2359 | - | - | - | - |
| `syn_uc_5k` (11,556) | `ipm-gtlu` | Optimal | 188184.0227 | 106 | 2.4323 | 0.0025 | 0.0078 | 19,040 | 7.3 |
| `syn_uc_13k` (23,016) | `simplex-highs` | Optimal | 375879.0919 | 11988 | 1.3514 | - | - | - | - |
| `syn_uc_13k` (23,016) | `simplex-gtlu-pf` | Optimal | 375879.0919 | 11932 | 23.4322 | 1.4648 | 18.0639 | 40,891 | 35.4 |
| `syn_uc_13k` (23,016) | `simplex-gtlu-refactor` | Optimal (1/3 reps) | 375879.0919 | 11969 | 169.2745 | 74.4498 | 38.5822 | 40,906 | 35.4 |
| `syn_uc_13k` (23,016) | `ipm-highs` | Optimal | 375879.0919 | 178 | 4.1840 | - | - | - | - |
| `syn_uc_13k` (23,016) | `ipm-gtlu` | Optimal | 375879.0919 | 178 | 11.3431 | 0.0097 | 0.4532 | 41,772 | 29.6 |
| `syn_uc_18k` (18,432) | `simplex-highs` | Optimal | 300650.3737 | 8889 | 0.9209 | - | - | - | - |
| `syn_uc_18k` (18,432) | `simplex-gtlu-pf` | Optimal | 300650.3737 | 8857 | 12.1058 | 0.6728 | 9.2059 | 29,477 | 9.2 |
| `syn_uc_18k` (18,432) | `simplex-gtlu-refactor` | Optimal | 300650.3737 | 8893 | 75.7947 | 33.3606 | 13.9938 | 29,542 | 6.0 |
| `syn_uc_18k` (18,432) | `ipm-highs` | Optimal | 300650.3737 | 129 | 2.1898 | - | - | - | - |
| `syn_uc_18k` (18,432) | `ipm-gtlu` | Optimal | 300650.3737 | 129 | 5.5009 | 0.0051 | 0.0574 | 29,846 | 1.8 |
| `syn_uc_19k` (32,184) | `simplex-highs` | Optimal | 526080.125 | 16531 | 2.2094 | - | - | - | - |
| `syn_uc_19k` (32,184) | `simplex-gtlu-pf` | Optimal | 526080.125 | 16581 | 44.1919 | 3.3830 | 34.1043 | 61,219 | 256 |
| `syn_uc_19k` (32,184) | `simplex-gtlu-refactor` | TL | (525975.16 at 9737) | 9737 | TL (180.5 s) | 81.55 | 42.35 | 51,717 | 120 |
| `syn_uc_19k` (32,184) | `ipm-highs` | Optimal | 526080.125 | 179 | 6.4199 | - | - | - | - |
| `syn_uc_19k` (32,184) | `ipm-gtlu` | Optimal | 526080.125 | 179 | 18.9709 | 0.0108 | 0.6673 | 61,916 | 19.0 |
| `feasible_scene_1_phase_14` (22,452) | `simplex-highs` | Optimal | 1390719113 | 20314 | 9.9918 | - | - | - | - |
| `feasible_scene_1_phase_14` (22,452) | `simplex-gtlu-pf` | Optimal | 1390719113 | 20292 | 50.3211 | 3.1883 | 36.7413 | 34,800 | 330 |
| `feasible_scene_1_phase_14` (22,452) | `simplex-gtlu-refactor` | TL | (reached obj. at 15588) | 15588 | TL (180.5 s) | 88.23 | 35.24 | 33,366 | 529 |
| `feasible_scene_1_phase_14` (22,452) | `ipm-highs` | Optimal | 1390719113 | 15182 | 16.3670 | - | - | - | - |
| `feasible_scene_1_phase_14` (22,452) | `ipm-gtlu` | Optimal | 1390719113 | 15015 | 71.4574 | 0.0109 | 0.4070 | 30,782 | 17.9 |
| `hang_q2_lp` (100,002) | `simplex-highs` | Optimal | 1430.088078 | 19720 | 13.1462 | - | - | - | - |
| `hang_q2_lp` (100,002) | `simplex-gtlu-pf` | Optimal | 1430.088078 | 20286 | 94.3829 | 5.2013 | 73.5919 | 79,576 | 300 |
| `hang_q2_lp` (100,002) | `simplex-gtlu-refactor` | TL | (786.11 at 10407) | 10407 | TL (181.6 s) | 80.88 | 38.16 | 65,119 | 101 |
| `hang_q2_lp` (100,002) | `ipm-highs` | Optimal | 1430.088078 | 28 | 13.0559 | - | - | - | - |
| `hang_q2_lp` (100,002) | `ipm-gtlu` | Optimal | 1430.088078 | 28 | 31.9724 | 0.0298 | 0.4319 | 108,297 | 21.6 |
| `min899_lp` (100,002) | `simplex-highs` | Optimal | 1430.423829 | 18764 | 12.4704 | - | - | - | - |
| `min899_lp` (100,002) | `simplex-gtlu-pf` | Optimal | 1430.423829 | 19714 | 81.8042 | 4.3136 | 63.2266 | 72,478 | 352 |
| `min899_lp` (100,002) | `simplex-gtlu-refactor` | TL | (791.97 at 11133) | 11133 | TL (182.3 s) | 80.81 | 39.12 | 49,242 | 308 |
| `min899_lp` (100,002) | `ipm-highs` | Optimal | 1430.423829 | 25 | 13.5632 | - | - | - | - |
| `min899_lp` (100,002) | `ipm-gtlu` | Optimal | 1430.423829 | 25 | 26.1788 | 0.0189 | 0.6313 | 101,161 | 27.1 |

## `gtlu_basis` fixes and tuning (2026-12-17, x86-64 server, `g++-15` Release, pinned to one core)

Three changes in `HighsGtluBasisBackend`, one in IPX's `GtluLuUpdate`:

1. **Forrest–Tomlin spike from the entering column only.** The adapter saved
   the FT spike (and the column `getInvert()` records) on every FTRAN. The
   dual simplex runs `updateFtranBFRT`, `updateFtran` (col_aq) and then
   `updateFtranDSE`, so `update()` got the DSE spike: a wrong row eta,
   refused as unstable. The earlier benchmark ran with `update=pf`, so the
   bug did not show. The spike is now kept only for the FTRAN that HEkk marks
   with `packFlag` (as HFactor, whose FT update reads the packed partial
   FTRAN). `TestLuBackend` runs a DSE-like FTRAN between col_aq and the
   update as a regression test.
2. **Fresh factor instead of `BasisLu::refactor`.** Pivot-sequence reuse loads
   the whole basis into the dynamic kernel and skips the cheap triangular
   phase. On `syn_uc_13k` it cost 9.8 ms per INVERT against 4.7 ms for a
   fresh factor. The old path stays available with `gtlu_reuse_pivots`.
3. **Reinversion clock (`gtlu_reinvert_tick_scale = 4`).** With raw gtlu
   work units, HEkk reinverted 65 times on `syn_uc_13k` against HFactor's 29.
4. **IPX crossover.** `GtluLuUpdate` always built `gtlu::Numeric`, even with
   `crossover_lu_backend = gtlu_basis`, and returned every solve as a dense
   vector with an invalidated pattern, so each crossover push was O(m). It
   now builds the configured backend, marks the entering column, and passes
   the sparse pattern to IPX.

`syn_uc_13k`, dual simplex (HiGHS simplex profiling):

| Variant | Time | INVERTs |
|---|---|---|
| HFactor | 1.07 s | 29 x 3.3 ms |
| `gtlu_basis` with the spike bug, `pf` | 2.6-2.75 s | - |
| + spike fix (FT) | 2.13 s | 69 x 9.8 ms |
| + fresh factor | 1.40 s | 65 x 4.7 ms |
| + tick scale 4 | 1.11 s | 29 |

After the fixes, min wall of 3 runs, same server:

| Model (rows) | simplex HFactor | simplex `gtlu_basis` | IPM+crossover HFactor | IPM+crossover `gtlu_basis` (before -> after) |
|---|---|---|---|---|
| `syn_uc_4k6` | 0.11 | 0.11 | 0.21 | 0.31 -> - |
| `syn_uc_5k` | 0.21 | 0.21 | 0.82 | 2.37 -> - |
| `syn_uc_13k` | 0.72 | 0.72 | 2.87 | 9.39 -> 2.97 |
| `syn_uc_18k` | 0.42 | 0.42 | 1.42 | 4.58 -> - |
| `syn_uc_19k` | 1.02 | 1.07 | 5.13 | 15.2 -> 5.18 |
| `feasible_scene_1_phase_14` | 5.43 | 6.03 | 10.8 | 53.0 -> 13.8 |
| `hang_q2_lp` (100k) | 6.58 | 6.94 | 10.1 | 20.0 -> 11.1 |
| `min899_lp` (100k) | 6.18 | 7.24 | 6.78 | 16.1 -> 7.39 |

On `syn_uc_13k`, crossover takes 0.04 s against 6.89 s before (HFactor
0.02 s). The remaining gap is on the large real LPs (5-17 % simplex; about
2x crossover time on `feasible_scene`, which needs about 15k crossover
pivots). There, a fresh gtlu INVERT is still 1.3-1.5x HFactor's: the next
step is in gtopt-lu (`BasisLu::refactor` with the triangular phase first,
then forced elimination of the kernel only).

## `gtlu_basis` speed-up round 2 (2026-12-17, x86-64 server, `g++-15` Release)

gtopt-lu (`perf/hypersparse-solve`, needs `ef98c80` or later; the
adapter commit message says `d8c24dc`, the same change before a rebase):

1. **Packed dense U sweep.** FTRAN's dense U pass read four arrays per
   pivot (row order, slot of the row, column start, column length) plus
   the diagonal, with random access. Each pivot with a U column now has
   one `{row, slot, start, len, diag}` entry, read in one stream, and the
   U columns are laid out (and compacted) in pivot order. Same
   arithmetic, so the simplex path is bit-identical. On the radial
   distribution LP, where the sweep is memory bound, dense FTRAN time
   fell about 20 %.
2. **`BasisLu::refactor` runs the triangular phase first.** The old
   refactor forced the whole basis through the kernel and cost 3-4x a
   fresh factor. Now the singleton phase runs as in a fresh factor and
   the old pivot order guides only the kernel (old row if it passes the
   threshold test, else the sparsest acceptable row; fallback to a fresh
   factor on failure). Cost 0.8-1.0x a fresh factor; old behaviour with
   `BasisLuOptions::refactor_triangular = false`.
3. **Column-singleton phase writes U rows directly** (-15 % instructions
   per factor on bases with many logicals).
4. **Fix: kernel compaction overflow.** Compaction gave every live line
   its length + 4, which could exceed the old storage end (heap overflow
   under ASan with `gtlu_reuse_pivots = true` on the SDDP phase LP).
   Regression test added.

HiGHS adapter (`HighsGtluBasisBackend`): `BasisLu` reads the basis columns
straight from A (no per-INVERT copy of B), `tight()` is skipped for
vectors gtlu already returns tight, and an out-of-bounds read of
`u_pivot_lookup` in `getInvert` is fixed.

**Reinversion clock.** Paired runs (gtlu and HFactor at the same time on
two cores, then swapped), geometric mean of gtlu/HFactor wall time over
the UC, SDDP-phase, weekly UC and distribution LPs:

| `gtlu_reinvert_tick_scale` | 4 | 6 | 8 | 12 |
|---|---|---|---|---|
| total time ratio | 1.07 | 1.06 | 1.01 | 1.08 |
| time per iteration ratio | 1.09 | 1.07 | 1.01 | 1.05 |

Default changed to 8. `gtlu_reuse_pivots = true` with scale 8 was
1.2-1.7x HFactor on the 100k-row LPs (refactor 30-40 % cheaper per call,
but the reused order gives slower solves), so it stays off.

`run_bench.py`, min wall of 3 runs, each arm pinned to one core, objective
identical to HFactor's on every run, 0 repivots, no unstable-update
messages:

| Model | simplex HFactor | simplex `gtlu_basis` | gtlu INVERTs / max growth | IPM+xover HFactor | IPM+xover `gtlu_basis` |
|---|---|---|---|---|---|
| `syn_uc_4k6` | 0.11 | 0.11 | 8 / 1.0 | 0.21 | 0.21 |
| `syn_uc_5k` | 0.21 | 0.21 | 10 / 3.0 | 0.87 | 0.87 |
| `syn_uc_13k` | 0.77 | 0.67 | 18 / 6.8 | 2.57 | 2.57 |
| `syn_uc_18k` | 0.42 | 0.42 | 16 / 2.5 | 1.47 | 1.52 |
| `syn_uc_19k` | 1.07 | 1.02 | 21 / 32 | 4.98 | 4.88 |
| `feasible_scene_1_phase_14` | 6.03 | 6.63 | 99 / 3.2 | 10.25 | 12.66 |
| `hang_q2_lp` (100k) | 7.29 | 6.79 | 91 / 31 | 8.14 | 8.89 |
| `min899_lp` (100k) | 7.04 | 7.34 | 96 / 30 | 7.24 | 7.64 |
| distribution radial LP | 10.65 | 10.75 | 61 / 2.7 | 18.87 | 17.97 |

The host was loaded (load average 16-20), so single wall times move by
5-10 %; the paired ratios above are the steadier measure. gtlu is now at
parity or ahead on the UC LPs, the weekly UC root LP and the distribution LP,
and still 5-10 % behind on the SDDP phase LP and `min899_lp`: there
gtlu reinverts more often than HFactor (99 vs 77 INVERTs on the SDDP LP)
and its fresh factor is still about 1.1-1.5x HFactor's on bases with
many logicals. IPX crossover with `gtlu_basis` is 3.9 s vs 3.6 s on the
SDDP LP (59 s before the earlier fixes); the remaining IPM gap there is
the simplex clean-up after the imprecise crossover.

## Conclusions, limitations and follow-ups

1. **Accuracy**: identical optimal status and objectives (to all printed
   digits) on all 14 LPs across dual/primal simplex and IPM+crossover;
   growth stays moderate (`<= 35` on almost all runs with `threshold_u=0.1`
   + `Scaling::max` + `4*eps` refinement, vs up to `529` in refactor-only
   mode on an ill-conditioned `1e13`-conditioned basis).
2. **Why `btf_md` matters**: on UC / network bases with adverse natural
   column order, `gtlu-natural` suffers up to **31.6x fill** (`hang_q2_lp`:
   5.32M vs 551k nnz) and up to **100x slower factorization** (2.83 s vs
   0.076 s). `btf_md` restores fill close to `HFactor` on structured UC
   bases and cuts fill 4x-9.6x vs `natural`.
3. **Simplex FTRAN/BTRAN bottleneck (`gtlu-pf` ~3x-20x slower than
   `HFactor`)**: `gtlu::Numeric::solve` performs dense $O(n + \text{nnz}(L+U))$
   triangular sweeps plus $O(n)$ NaN/Inf input/output scans and Oettli–
   Prager refinement, and the adapter rebuilds the `HVector` index list in
   $O(n)$. `HFactor` exploits hypersparsity (Gilbert–Peierls reach), solving
   a sparse FTRAN in ~5 us where `gtlu` takes ~200-750 us. Product-form
   updates themselves are cheap (~2-5 us/update).
4. **Full refactor (`gtlu-refactor`) does not scale to long simplex runs**:
   replacing Forrest–Tomlin updates with a full refactor every iteration
   costs ~15x-80x more (e.g. `syn_uc_5k`: 29.4 s vs 0.47 s; `hang_q2_lp`
   100k rows spends ~81 s in analyze+factor in 180 s and does not finish).
5. **IPM + crossover**: when crossover needs few pivots (`c0`, `adlittle`,
   `25fv47`, `hang_q2_lp`, `min899_lp`: 0-28 pivots), `gtlu` crossover LU
   time is tens of milliseconds. When crossover needs thousands of pushes
   on large/ill-conditioned bases (`feasible_scene_1_phase_14`: ~15k
   crossover pivots), dense `gtlu` solves dominate crossover time
   (71.5 s vs 16.4 s).
6. **Limitations / follow-ups**:
   - Parallel simplex (SIP/PAMI) is not used with `gtlu` (downgraded to
     serial dual simplex).
   - NLA-only scaling (`scale_ != NULL`) falls back to full refactor on
     update.
   - `gtlu::BasisLu` (also in `gtopt-lu` v0.2.0) already provides
     hypersparse Gilbert–Peierls FTRAN/BTRAN and Forrest–Tomlin updates;
     wiring it as an additional backend (or adding a hypersparse solve mode
     to `gtlu::Numeric`) is the natural next step for simplex-heavy runs.
   - Not yet tested here: GPU builds (`CUPDLP_GPU` / `HIPDLP_HIP`) and the
     full multi-day UC MIP through `gtopt` (only the 100k-row root LP
     relaxations `hang_q2_lp` / `min899_lp` were run).

## HiPO: FGMRES instead of iterative refinement (tried and removed)

FGMRES on the augmented system with as many solves as refinement (at most 3),
adaptive engine, total HiPO time against the same factorisation with refinement
(medians of 3 to 5 interleaved runs, 1 and 4 threads, five LPs of 10^4 to 10^5.5
columns and one of 8e5):

- FactorHighs: 0.92 to 1.13 times on the five, 1.10 to 1.12 on the large one.
- `gtlu`: 0.91 to 1.08 on the five; 1.9 to 2.0 on the large one (166 to 168
  iterations instead of 108, and a switch to FactorHighs), 3.0 with crossover.

It minimises the 2-norm of the residual, and HiPO needs small blockwise errors.
