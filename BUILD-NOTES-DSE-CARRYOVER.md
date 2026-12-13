# DSE weight carry-over when adding rows (patch/dse-weight-carryover)

Base: `v1.16.1` (`ae2dc9ee9`), pure. Companion to gtopt issue #1076
(profiling: the O(num_row) DSE weight recompute is 57% of the warm
re-solve after `Highs_addRows`).

## What it does

Runtime option `carry_over_dse_weights_when_adding_rows` (advanced,
default **off** => bit-identical to v1.16.1). When on, adding rows to
an LP whose basis is useful and valid no longer forces a full recompute
of the dual steepest edge weights at the next dual simplex solve:

- The weights of the basic variables of the original rows are norms of
  rows of the inverse basis matrix; extending the basis with basic
  slacks for the new rows leaves those inverse rows unchanged, so the
  weights remain valid. The new basic slacks get the unit weight of a
  logical variable (a lower bound on their true weight, self-corrected
  by the DSE update).
- Weights are identified with the basic **variables**, not with their
  positions in `basicIndex_`: INVERT and simplex iterations permute the
  order of the basic variables in the resident EKK basis, while
  `HEkk::setBasis` forms the next solve's basis in canonical order
  (basic columns in column order, then basic rows in row order). The
  caller scatters the resident weights by basic variable and gathers
  them in canonical order - the same scatter/gather pattern that
  `HEkk::getNonsingularInverse` applies around INVERT.
- Carry-over happens only when all of the following hold (else it falls
  back to the current recompute):
  - option on; HiGHS basis useful and valid, so the next solve loads
    that basis extended with basic slacks for the new rows;
  - `has_dual_steepest_edge_weights` is true and the resident weight
    vector has one entry per pre-add row;
  - the set of basic variables of the resident EKK basis equals the
    set of basic variables of the HiGHS basis (order-free check);
  - the resident EKK basis was extended with the new basic slacks;
  - the LP scaling is unchanged: the scaling state (has_scaling,
    strategy) at addRows time is snapshot and re-checked at the next
    dual solve entry (`HEkk::discardCarriedDualEdgeWeightsIfScaleChanged`);
    a mismatch discards the carried weights and recomputes.

Compile-time switch `kCarryOverDseWeightsWhenAddingRows` (HConst.h,
default true) mirrors the `kExtendInvertWhenAddingRows` pattern; set it
to false for a bit-identical binary regardless of the runtime option.

## Files

- `highs/lp_data/HConst.h` - compile-time switch
- `highs/lp_data/HighsOptions.h` - runtime option (default off)
- `highs/lp_data/HighsInterface.cpp` - gate (option && useful && valid
  && weights known && basis-set match) + scatter/canonical-gather of
  the carried weights in `Highs::addRowsInterface`
- `highs/simplex/HEkk.{h,cpp}` - `HEkk::addRows` carries the weights
  (extend with unit weights, restore `has_dual_steepest_edge_weights`
  after `updateStatus(kNewRows)` clears the Ekk data); scaling
  snapshot + `discardCarriedDualEdgeWeightsIfScaleChanged`
- `highs/simplex/HEkkDual.cpp` - discard carried weights at dual solve
  entry if the LP scaling changed
- `check/TestLpModification.cpp` - `LP-add-rows-dse-weight-carryover`:
  add-rows/re-solve with the option off and on; on => one carry-over
  log per added row, no "compute steepest edge weights" logs, identical
  optimal objectives

## Build (gcc-15, Release)

```
CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DFAST_BUILD=ON
cmake --build build -j8 --target highs          # lib in build/lib
# unit tests need FAST_BUILD=OFF:
CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 cmake -S . -B build-test \
  -DCMAKE_BUILD_TYPE=Release -DFAST_BUILD=OFF -DBUILD_TESTING=ON
cmake --build build-test -j8 --target unit_tests highs_extras
./build-test/bin/unit_tests                      # 544/544
```

## Validation (guat_p1_feas.mps, cutresolve_exp.py --iters 15)

Experiment copies and A/B results in `~/tmp_marcelo/dse-exp/` (3
interleaved rounds each: base lib `~/opt/highs-1.16.1` vs patch ON vs
Devex `simplex_dual_edge_weight_strategy=1` on the base lib; medians of
the 15 gtopt-warm re-solves):

| config  | gtopt-warm median | vs base | median iters | objectives |
|---------|-------------------|---------|--------------|------------|
| base    | 0.5118 s          | -       | 9            | 51535.0606 |
| patch ON| 0.0332 s          | -93.5%  | 10           | identical  |
| Devex   | 0.0350 s          | -93.2%  | 9            | identical  |

The base run is bimodal (slow solves ~0.50-0.62 s with the O(num_row)
DSE weight recompute, fast solves ~0.02 s near-optimal/Devex); with the
patch every re-solve is 0.017-0.053 s. addRows overhead of the
carry-over: ~+0.26 ms per call (scatter/gather + basis-set check).

Unit tests: 544/544 cases pass (`./build-test/bin/unit_tests`), incl.
the new `LP-add-rows-dse-weight-carryover`.
