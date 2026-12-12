# Build & measure: HiGHS 1.16.1 + `extend_invert_when_adding_rows` patch

Worktree: `<work>/highs-patch-116` (branch `patch/extend-invert-addrows`,
base tag `v1.16.1` = `ae2dc9ee9`, the gtopt pin per `cmake_local/FindHiGHS.cmake`).
The patch adds the run-time option `extend_invert_when_adding_rows` (default
**off**): when on, `Highs::addRows` extends the L/U invert incrementally
(bordering scheme, new slacks basic) instead of discarding it, so the next
simplex re-solve skips the full INVERT. Default off = bit-identical to
v1.16.1. See commit messages for the full analysis.

Do NOT overwrite `~/opt/highs-1.16.1` (the production prefix the deployed
gtopt 1.4 links against). Everything below goes to a NEW prefix
`~/opt/highs-1.16.1-p1`.

## 0. Preflight (any host)

```sh
cd <work>/highs-patch-116
git status          # branch patch/extend-invert-addrows, clean
git log --oneline v1.16.1..HEAD   # the patch commits
```

## 1. Build the patched HiGHS (when the build host is free; -j4 max on the build host)

```sh
cd <work>/highs-patch-116
cmake -S . -B build-p1 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=$HOME/opt/highs-1.16.1-p1 \
      -DBUILD_SHARED_LIBS=ON
cmake --build build-p1 -j4
cmake --install build-p1
# sanity: version banner must say 1.16.1
LD_LIBRARY_PATH=$HOME/opt/highs-1.16.1-p1/lib $HOME/opt/highs-1.16.1-p1/bin/highs --version
```

Note: `-j4` is the cap for the build host; on a free host use `-j$(nproc)`.
HiPO/extras: leave `HIPO` off (production `~/opt/highs-1.16.1` ships
`libhighs_extras.so`, but the patch only touches simplex/IPM-free paths;
build with `-DHIPO=ON` if an apples-to-apples extras comparison is wanted).

## 2. HiGHS's own test for the patch

The patch adds `TEST_CASE("LP-add-rows-extend-invert")` to
`check/TestLpModification.cpp` (runs the add-rows/re-solve sequence twice,
option off and on with `highs_debug_level=max` so the extended invert is
validated by `debugNlaCheckInvert`).

```sh
cd <work>/highs-patch-116
cmake -S . -B build-test -DCMAKE_BUILD_TYPE=Release -DFAST_BUILD=ON
cmake --build build-test -j4 --target highs-unit-tests   # or "unit_tests" per CMake target name
./build-test/bin/highs-unit-tests "LP-add-rows-extend-invert" -s
# then the whole modification suite as regression:
./build-test/bin/highs-unit-tests "[highs_test_lp_modification]" -s
```

(Target name check: `cmake --build build-test --target help | grep -i test`.)

## 3. Point gtopt at the patched prefix

- Rebuild route (plugin + goldens): configure gtopt with
  `HIGHS_ROOT_DIR=$HOME/opt/highs-1.16.1-p1` (env or `-D`), rebuild, run
  `ctest -R highs` in the gtopt build tree.
- No-rebuild route (behavioural A/B with the deployed gtopt 1.4 binary):
  the plugin's RUNPATH lists `~/opt/highs-1.16.1/lib`, but `LD_LIBRARY_PATH`
  wins over RUNPATH, so:

```sh
LD_LIBRARY_PATH=$HOME/opt/highs-1.16.1-p1/lib \
  <work>/wt-final14/build/standalone/gtopt -s <case> --solver highs ...
```

  The plugin version check compares version strings (1.16.1 == 1.16.1), so
  it passes. The option is exposed through the gtopt `highs_warmstart.opts`
  sibling mechanism only for warm solves; to turn it on for ALL solves use a
  param file or patch `plugins/highs` later — simplest A/B: the ctypes
  experiment below (step 4) exercises exactly the patched code path.

## 4. The cut re-solve experiment (ctypes, direct lib A/B)

`cutresolve_exp.py` now takes `--lib` (or `$HIGHS_LIB`):

```sh
cd <work>/prof1076
# production baseline (already measured, re-run for same-machine noise band):
python3 cutresolve_exp.py guat_p1_feas.mps --iters 15 --state-cols 48 \
    --lib $HOME/opt/highs-1.16.1/lib/libhighs.so.1 --json-out exp_p1_base.json
# patched lib, option OFF via default (must match baseline):
LD_LIBRARY_PATH=$HOME/opt/highs-1.16.1-p1/lib \
python3 cutresolve_exp.py guat_p1_feas.mps --iters 15 --state-cols 48 \
    --lib $HOME/opt/highs-1.16.1-p1/lib/libhighs.so.1 --json-out exp_p1_patch_off.json
# patched lib + extension forced ON for the warm mode (see note):
```

NOTE: the experiment's `gtopt-warm` mode mirrors the plugin's warm path
(simplex dual + presolve off + crossover off) but does NOT set the new
option. To A/B the extension inside the experiment, add
`lib.Highs_setStringOptionValue(h, b"extend_invert_when_adding_rows", b"on")`
in `setopts()` behind an env flag `HIGHS_EXTEND_INVERT=1` (one-line change,
kept out of the committed script to preserve the baseline semantics), or set
it once per Highs instance right after `load_lib()` in each mode.

Expected signal: the `gtopt-warm` re-solve median (baseline 0.64 s on this
LP) should drop by the full-INVERT share once rows are added between solves;
watch `rows` growth and per-iteration `solve_s` bimodality.

## 5. gtopt `ctest -R highs` against the patched prefix

```sh
cd <gtopt-build>
cmake -DHIGHS_ROOT_DIR=$HOME/opt/highs-1.16.1-p1 .
cmake --build . -j4 --target all
ctest -R highs --output-on-failure
```

## 6. Acceptance criteria

1. HiGHS unit test `LP-add-rows-extend-invert` passes, and
   `[highs_test_lp_modification]` shows no new failures vs v1.16.1.
2. `exp_p1_patch_off.json` == `exp_p1_base.json` (option off ≡ stock 1.16.1).
3. Extension ON: identical objective trajectory (already asserted in the
   unit test; verify `obj` arrays equal in the experiment JSONs).
4. Extension ON: `gtopt-warm` median re-solve improves or does not regress
   by >5% vs baseline on `guat_p1_feas.mps`.
5. gtopt `ctest -R highs` green (same optimal values; degenerate-vertex dual
   fingerprints may shift if the extension changes pivot order — if a golden
   dual differs, inspect before accepting).

## 7. What was NOT patched (analysis in commit/report)

Crossover-after-infeasible-IPM: upstream IPX (lp_solver.cc:64-66) already
runs crossover only for `IPX_STATUS_optimal` (or `imprecise` under
choose/on). The 6.8k-iteration crossovers observed in the guatemala profile
were `imprecise`-IPM cases whose crossover basis is what makes the
downstream infeasibility confirmation cheap — skipping it would likely cost
more, so no change.
