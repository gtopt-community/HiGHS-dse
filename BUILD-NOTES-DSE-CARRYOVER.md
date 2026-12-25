# DSE weight carry-over when modifying the LP or setting a basis
(patch/dse-weight-carryover)

Base: `v1.16.1` (`ae2dc9ee9`), pure. Companion to gtopt issue #1076
(profiling: the O(num_row) DSE weight recompute is 57% of the warm
re-solve after `Highs_addRows`, and dominates the re-solves after
`Highs_addCols` and `Highs_setBasis` as well).

The patch has three parts, each with its own runtime option (advanced,
default **off** => bit-identical to v1.16.1):

1. `carry_over_dse_weights_when_adding_rows` - carry over when rows
   are added (gtopt-1.16.1-dse.1);
2. `carry_over_dse_weights_when_adding_cols` - carry over when columns
   are added (gtopt-1.16.1-dse.2);
3. `carry_over_dse_weights_when_setting_identical_basis` - carry over
   when a basis with the same basic variables as the resident basis is
   set (gtopt-1.16.1-dse.2).

## Part 1 - carry-over when adding rows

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
The other two parts have their own compile-time switches,
`kCarryOverDseWeightsWhenAddingCols` and
`kCarryOverDseWeightsWhenSettingIdenticalBasis` (HConst.h, default
true).

## Part 2 - carry-over when adding columns

Runtime option `carry_over_dse_weights_when_adding_cols`. When on,
adding columns to an LP whose basis is useful and valid no longer
forces a full recompute of the dual steepest edge weights at the next
dual simplex solve:

- The new columns are nonbasic - `Highs::addColsInterface` extends the
  HiGHS basis with nonbasic statuses for them - so the basis of the
  next solve is exactly the resident basis, and the inverse basis
  matrix is unchanged: the weights of its basic variables - norms of
  rows of the inverse basis matrix in the scaled space of the LP -
  remain valid as they are.
- As in part 1, the weights are identified with the basic variables -
  the resident EKK basis order is changed by INVERT and simplex
  iterations, while the next solve's basis is formed in canonical
  order - so the caller scatters the resident weights by basic
  variable and gathers them in canonical order. Appending columns
  shifts the indices of the basic row slacks, and
  `appendNonbasicColsToBasisInterface` shifts the resident EKK basis
  accordingly - dual steepest edge weights are known only when the EKK
  basis is valid, the basis artifacts being invalidated together - so
  the order-free basis-set check and the scatter use the new number of
  columns.
- Carry-over happens only when all of the following hold (else it
  falls back to the current recompute):
  - option on; HiGHS basis useful and valid, with the new columns
    nonbasic, so the next solve loads the unchanged basis;
  - `has_dual_steepest_edge_weights` is true and the resident weight
    vector has one entry per row (adding columns does not change the
    number of rows);
  - the set of basic variables of the resident EKK basis equals the
    set of basic variables of the HiGHS basis (order-free check);
  - the LP scaling is unchanged: as in part 1, the scaling state is
    snapshot at addCols time and re-checked at the next dual solve
    entry, discarding the carried weights on a mismatch.
- `HEkk::addCols` passes the carried weights through
  `updateStatus(kNewCols)` - which clears the Ekk data as before - and
  restores `has_dual_steepest_edge_weights` afterwards; the scattered
  weight vector is sized for the LP after the addition.

Measured on the gtopt elastic-slack pattern (`Highs_addCols` of penalty
columns on a resident object, a private feasibility LP): the DSE recompute in
the next re-solve drops from ~0.85 s to the carried-over path (~0.067 s
with Devex-like re-solves, identical objectives).

## Part 3 - carry-over when setting an identical basis

Runtime option `carry_over_dse_weights_when_setting_identical_basis`.
When on, setting a basis that has the same basic variables as the
resident simplex basis no longer forces a full recompute of the dual
steepest edge weights at the next dual simplex solve:

- `Highs::setBasis` only invalidates the simplex basis artifacts in EKK
  (`LpAction::kNewBasis`); the weight *data* in `HEkk::dual_edge_weight_`
  survives, identified with the basic variables of the resident basis.
  If the incoming basis has the same set of basic variables - reload of
  a saved basis in a low-memory run, seeding of clones with the basis
  that was saved - the weights remain valid and are restored, in the
  canonical order in which `HEkk::setBasis` forms the basis of the next
  solve (scatter by basic variable, canonical gather, as in parts 1
  and 2).
- If the incoming basis has a different set of basic variables, the
  weights are invalidated exactly as before, irrespective of the
  option.
- A basis set through the C API - or otherwise marked alien - is
  accommodated before it is used, and the accommodation may modify its
  basic variables, so the resident basis is snapshotted before the
  accommodation and the carry-over proceeds only when the basis that
  results from the accommodation has the same basic variables as the
  resident basis.
- Carry-over happens only when all of the following hold (else it
  falls back to the current invalidation):
  - option on; the basis being set is not alien;
  - `has_dual_steepest_edge_weights` is true and the resident weight
    vector and basis have one entry per row;
  - the set of basic variables of the resident EKK basis equals the
    set of basic variables of the basis being set (order-free check);
  - the LP scaling is unchanged: as in parts 1 and 2, the scaling
    state of the LP at setBasis time is snapshot and re-checked at the
    next dual solve entry.
- Note: a `Highs::run()` right after `Highs::setBasis` without any LP
  modification may not run the simplex at all (the model status is
  still optimal, or the useful-basis KKT check passes), so no weights
  are computed in any arm; the carry-over is observable in the log and
  in the re-solves that do run after modifying the LP.

Measured on the gtopt resident-object + setBasis-per-solve pattern
(a private feasibility LP): the DSE weight recompute per solve (~0.83 s) drops
to the carried-over path (~0.057 s with Devex, identical objectives).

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
  entry if the LP scaling changed (generic over all three parts)
- `highs/lp_data/Highs.cpp` - `Highs::setBasis` gate (option && !alien
  && weights known && basis-set match) + restore after
  `newHighsBasis()`; `HEkk::gatherCarriedDualEdgeWeights`
  scatters/gathers the weights identified with the basic variables
- `check/TestLpModification.cpp` - `LP-add-rows-dse-weight-carryover`:
  add-rows/re-solve with the option off and on; on => one carry-over
  log per added row, no "compute steepest edge weights" logs, identical
  optimal objectives. `LP-add-cols-dse-weight-carryover`: same pattern
  for addCols. `LP-set-basis-identical-dse-weight-carryover` and
  `LP-set-basis-different-dse-weight-invalidation`: identical basis =>
  carried weights (logged) and no recompute; different basis =>
  invalidation and recompute as before.
  `LP-add-cols-dse-weight-carryover-row-slack`: adding a column when
  the resident basis has a basic row slack, so that the slack index is
  shifted. `LP-set-basis-alien-identical-dse-weight-carryover`: setting
  the identical basis marked alien, as the C API does. `LP-dse-weight-carryover-mixed-modifications`:
  mixed addRows/addCols/setBasis sequence, options on and off, with
  identical objectives and expected log counts in both arms

## Build (gcc-15, Release)

```
CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DFAST_BUILD=ON
cmake --build build -j8 --target highs          # lib in build/lib
# unit tests, with FAST_BUILD=ON as released:
CC=/usr/bin/gcc-15 CXX=/usr/bin/g++-15 cmake -S . -B build-test \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DALL_TESTS=ON \
  -DBUILD_SHARED_LIBS=OFF -DHIPO=ON -DBUILD_OPENBLAS=ON -DHIGHS_WITH_GTLU=ON
cmake --build build-test -j8 --target unit_tests highs_extras
./build-test/bin/unit_tests
```

## Validation (a private feasibility LP, cutresolve_exp.py --iters 15)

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

## Part 4 - initial weights from a set basis (`dual_steepest_edge_initial_weights`)

The carry-over needs weights to carry. A basis set on a freshly
passed LP (a model reloaded from a snapshot, a clone, a new `Highs`
object per solve) has none, and the dual simplex then computes the
exact weights: one BTRAN per row. On a 21.7 k-row SDDP backward LP
whose seed basis (the forward optimal basis plus a new cut row) needs
288 dual pivots, that is ~0.72 s of a 0.85 s solve.

Runtime option `dual_steepest_edge_initial_weights` (advanced, int,
default **0** => bit-identical to before):

- `0` exact: compute the weights (the v1.16.1 behaviour);
- `1` unit: steepest edge with unit initial weights, refined by the
  DSE update;
- `2` Devex: price the solve with Devex.

Since dse.5, option `dual_steepest_edge_initial_weights_max_work`
(default **10**, inf = no limit) limits the work of the exact weights to
that multiple of the work to factorize the basis; beyond it, unit weights.

It acts only where the dual simplex would compute the weights: a
non-logical basis without known weights that is not near-optimal
(near-optimal already selects Devex). A logical basis keeps its unit
weights, and resident or carried-over weights are still used.

Measured (the LP above, fresh `Highs` per solve, presolve off, dual
simplex, same seed basis, gcc-15 Release, one core):

| option | run() | dual pivots | objective |
|--------|-------|-------------|-----------|
| 0 exact | 0.85 s | 288 | identical |
| 1 unit  | 0.23 s | 306 | identical |
| 2 Devex | 0.13 s | 209 | identical |

In the SDDP run itself (one fresh object per seeded backward / forward
solve) Devex took the backward pass from ~0.80 s to ~0.09 s per solve
with identical bounds. Unit test: `LP-dse-initial-weights-advanced-basis`
(check/TestLpModification.cpp).
