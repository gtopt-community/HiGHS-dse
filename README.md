## gtopt fork — DSE weight carry-over (gtopt-1.16.1-dse.12)

This branch carries experimental patches on top of upstream HiGHS 1.16.1
(base `ae2dc9ee9`) so that dual steepest edge (DSE) weights - recomputed
from scratch (one BTRAN per row) whenever the simplex basis is rebuilt from
a HiGHS basis after modifying the LP - can be carried over instead:

- when rows are added to a solved LP, the weights of the basic variables of
  the original rows remain valid (the basis is extended with basic slacks
  for the new rows), so they are carried over extended with unit weights
  for the new rows. Runtime option
  `carry_over_dse_weights_when_adding_rows` (default **off**);
- when columns are added, the new columns are nonbasic, so the basis - and
  the weights of its basic variables - is unchanged and the weights are
  carried over as they are. Runtime option
  `carry_over_dse_weights_when_adding_cols` (default **off**);
- when a basis is set that has the same basic variables as the resident
  simplex basis - reloading a saved basis, seeding clones - setting it only
  invalidates the basis artifacts, and the weights remain valid, so they
  are carried over; a basis with different basic variables invalidates them
  as before. Bases set through the C API (marked alien) are carried over
  too when the accommodation leaves their basic variables unchanged.
  Runtime option
  `carry_over_dse_weights_when_setting_identical_basis` (default **off**).

Measured on SDDP warm re-solves from gtopt: −27..−93 % solve time, identical
objectives and iteration counts.

IPM "no progress" with crossover: upstream runs crossover only after an
optimal or imprecise IPM, so when HiPO (and its IPX restart) or IPX stops
with "no progress", the simplex clean-up starts without a basis. Runtime
option `ipm_no_progress_crossover` (default **on**) runs IPX crossover from
the final iterate when its relative primal and dual residuals are at most
`ipm_no_progress_crossover_tolerance` (default 1e-3), and the clean-up
starts from that basis; off restores the upstream behaviour. The log says
which path ran ("IPM made no progress: ... running crossover from the final
iterate" and "clean up with simplex from the crossover basis" / "without a
basis").

Clean-up after postsolve: the simplex clean-up of the original LP starts from
a basis that is usually dual feasible with a handful of primal
infeasibilities, yet upstream computes exact dual steepest edge weights for
it (one BTRAN per row of the original LP) unless every infeasibility is below
1e-3. Option `postsolve_cleanup_near_optimal_max_primal_infeasibility`
(default **1e3**; 1e-3 restores upstream) lets that clean-up use Devex
without cost perturbation when the basis is dual feasible with fewer than
1000 primal infeasibilities. On an LP with more than 1M rows the clean-up
goes from 228 s to 4 s (total solve 965 s -> 739 s, mean of two runs each).
When the basis is primal feasible instead, primal simplex runs. Upstream
perturbs the bounds unless the basis is near-optimal; removing the perturbation
can leave thousands of primal infeasibilities for dual simplex to repair. Option
`postsolve_cleanup_primal_bound_perturbation_multiplier` (default **0**: no
perturbation; 1 restores upstream) limits it in this clean-up only. On an LP
with 1.4M rows the clean-up goes from 96288 iterations (4012 s) to 80
iterations (2.4 s).

HiPO engine: option `hipo_engine` (default **v1**) selects the HiPO
implementation. `adaptive` is the one of upstream HiGHS after 1.16.1 (commit
cc72ec558a, December 2026, `highs/ipm/hipo`), adapted to this fork; `v1` is
the one of HiGHS 1.16.1 (`highs/ipm/hipo_v1`). The static primal
regularisation of `v1`, 1e-12, is too small once the scaling of nearly free
columns exceeds about 1e13: the normal equations lose the small entries by
cancellation, the Newton directions are wrong and the steps collapse, so
HiPO stops with "no progress" and IPX has to finish. `adaptive` raises the
regularisation only for the columns and at the iterations that need it.
METIS orderings stay serial, as in 1.16.1.
`adaptive` is opt-in: on large LPs where `v1` stalls it converges without IPX
and takes less than half the time, but on at least one small convex QP it ends
"Unknown" close to the optimum, where `v1` is optimal.
Known limit of `v1`: on a few small LPs with badly scaled coefficients (5 of
4000 random ones) a NaN in the direction ends the solve with an error;
`adaptive` solves them.

LDL^T of HiPO (`adaptive` engine, since dse.12): `hipo_ldlt_backend` (default
**native**: FactorHighs) = `gtlu` uses gtlu, in a build with
`-DHIGHS_WITH_GTLU=ON`. It eliminates the columns of the augmented system with
at most 4 entries before the analyse phase, and factorises what is left with
1x1 and 2x2 pivots; results do not depend on the number of threads. Refinement
uses the matrix without the pivots that gtlu replaces. If it leaves the first
direction of an iteration with a blockwise error above 1e-12, or a componentwise
error above 1e-6, the direction is computed again with a factorisation in
double-double (logged with `log_dev_level` = 1), and the next factorisation is
plain again; where that fails again and again, double-double stays for longer.
If the factor needs more than 3e9 operations, there is no double-double, and
FactorHighs takes over from the first direction with an error above 1e-6 on.
`auto` uses gtlu when at least half of the columns have at most 4 entries, the
reduced system has at least 4000 rows and the factor at most a fifth of the
entries of a dense Cholesky factor of the normal equations. The rule is symbolic: no times are measured.
`hipo_double_double_retry` (default **off**; same build) does this for FactorHighs:
from the first direction with an error above 1e-6 on, gtlu factorises in
double-double, below the same number of operations. If that fails, or the
iterations stop making progress, FactorHighs comes back.

When `hipo_ldlt_backend` = `gtlu` or `auto` helps. Measured on dse.8
against `native` (`adaptive` engine); only the last row was repeated on
dse.11. The machine was shared, so there is one rule for all times: only
repetitions in which other work disturbed none of the variants count; the
median per LP is taken, then the sum; an LP without such a repetition has no
valid time and is left out. Cycles are user CPU cycles of the whole solve,
median of all repetitions of every LP; they vary by 8 to 18 % with the load.
IPM time is that of HiPO without crossover.

| LPs | threads | effect |
|---|---|---|
| 79 LPs of power systems and MIPLIB, used during development | 4 | 28 % fewer cycles in total, fewer on 61 of the 79; on the 64 with a valid time, IPM 181 s instead of 244 s, whole solve 278 s instead of 388 s |
| 12 of them, unit commitment relaxations of one day | 4 | 29 % fewer cycles in total, fewer on all 12; only 4 have a valid time: IPM 65 s instead of 72 s, less on 2 of the 4 |
| 36 other power system LPs, not used before | 4 | on the 33 with a valid time, IPM 50 s instead of 85 s, whole solve 89 s instead of 127 s; IPM is faster on 27 and slower on 4, on one of them 1.6 times |
| 3 unit commitment relaxations of one day | 1 | **slower**: 13 to 15 % more CPU cycles |
| 2 unit commitment relaxations of 168 hours, 0.8 million rows | 4 | **no gain**: cycles of the whole solve 9 % lower on one, 1 % higher on the other; on dse.11 9 % lower and 4 % higher |

- It helps small and medium LPs with 4 threads, and it helps accuracy: on the
  one-day relaxations with 1 thread 2 or 3 directions stay inaccurate instead
  of 31 to 41. One LP on which `native` stops making progress is solved.
- It does not help LPs whose factor needs more than 3e9 operations. There
  FactorHighs takes over at the first inaccurate direction (iterations 44 and
  30 of the two 168-hour relaxations on dse.8), and most of the solve is `native`.
- With 1 thread, compare on your own LPs first.
- It is not faster on every LP, so `native` stays the default.

Crossover shortcut (`adaptive` engine; since dse.5, on by default except in
dse.10): when HiPO stops optimal but its infeasibility after dropping to
complementarity is above `start_crossover_tolerance`, IPX iterates (with its
serial basis preconditioner) until its own test passes, or until it makes no
progress, and crossover starts from there. With option
`hipo_crossover_shortcut_tolerance` (default **1e-6**; 0 = off, as in dse.10)
crossover starts from HiPO's point at once when that infeasibility is at most
this value; also when HiPO's infeasibility is below `start_crossover_tolerance`
but IPX, whose check uses other norms, refuses the point. This saves the IPX
iterations, which are few but slow on large LPs. The starting point is less
precise, so crossover and the simplex clean-up can need more iterations. The
shortcut was off in dse.10, because a weekly unit commitment relaxation took
69,905 clean-up iterations with it and 426 without it. The cause was the bound
perturbation of primal simplex, not the shortcut: see below. Since dse.11 the
clean-up takes hundreds of iterations. With 4 threads:

| LP | with (1e-6) | without (0) |
|---|---|---|
| weekly unit commitment relaxation, 0.83M rows | 369 s, 592 iterations | 529 s, 182 |
| the same, integers of a solution fixed | 67 s, 145 | 226 s, 13 |
| energy system LP, 1.15M rows | 610 s, 53 | 1034 s, 29 |
| another energy system LP | 717 s, 58 | 721 s, 58 |
| savsched1 relaxation | 259 s, 0 | 132 s, 0 |

The shortcut is slower in savsched1 (a second run: 215 s and 129 s), where
crossover itself needs more pivots from the less precise point (151,619 against
111,281). If crossover takes most of the time, set
`hipo_crossover_shortcut_tolerance` to 0 to switch the shortcut off. On 66 other LPs the shortcut was used five times, and
was faster each time; in the others nothing changes.

Bound perturbation in the clean-up (since dse.11): when the crossover basis had
a few primal infeasibilities, primal simplex perturbed the bounds. With the
perturbed bounds, thousands of degenerate basic variables are infeasible too, and
their repair takes far longer than the clean-up itself. Option
`ipm_cleanup_primal_bound_perturbation_multiplier` (default **0**: no
perturbation) is an upper limit on
`primal_simplex_bound_perturbation_multiplier` in this clean-up; 1 gives the
behaviour of dse.10.

With the shortcut on, IPX iterates as before if crossover gives no basis; if the
simplex clean-up after it does not end optimal, or uses more than
`hipo_crossover_shortcut_cleanup_max_work` (default **100**) times the work
to factorize the crossover basis (counted in synthetic ticks, so
reproducible), IPX continues from HiPO's final point. The log says whether the
shortcut was used, why not, and how the clean-up ended.

No basis from IPX after HiPO stopped optimal (since dse.10, `adaptive` engine):
the IPX iterations can fail, for example with a singular preconditioner basis, or
make no progress, and then the simplex clean-up started without a basis. Now
crossover is tried from HiPO's point (`ipm_no_progress_crossover`, on by
default). If that crossover and the simplex clean-up do not end optimal, the
result is HiPO's optimal solution without a basis, as before, unless simplex
finds the LP infeasible and HiPO's solution violates the feasibility tolerance.

A failed crossover (since dse.10, IPX and both HiPO engines), for example with a
singular basis, ended the whole solve with "Solve error". The solution of the
interior point method is kept, and simplex finds the basis.

Clean-up after an imprecise IPM crossover: since dse.6 the default of
`ipm_cleanup_simplex_strategy` is **4** (primal simplex); -1 uses
`simplex_strategy`, as before, and -2 chooses dual simplex without cost
perturbation when the crossover basis is dual feasible but not primal
feasible, else primal. Without a crossover basis, `simplex_strategy` is used.
On an LP with about 1M rows the primal clean-up took
the solve from 2420 s to 594 s (`adaptive` engine, 4 threads).

Options `ipm_crossover_start_max_optimal_iterations` (default -1, off) and
`ipm_crossover_start_max_residual_factor` (default 10) limit the IPX
iterations made before crossover at an iterate that is already feasible and
optimal.

Exact initial dual steepest edge weights cost one BTRAN per row, which can
take longer than the solve itself after a MIP adds cuts to an LP with about
1M rows. Option `dual_steepest_edge_initial_weights_max_work` (default
**10**, inf = no limit) limits that work to this multiple of the work to
factorize the basis (synthetic ticks); beyond it the solve uses unit
weights. When the time limit is reached while computing them, unit weights
are used too.

Stalled dual simplex: with an ill-conditioned basis, dual simplex can find
every infeasible row "possibly dual unbounded" without a proof of
infeasibility, reject them one by one, and try them all again after each
basis change. No iteration limit counts these attempts, so such a solve could
take days, usually in a MIP heuristic. The proof failed because its tolerance
did not take into account the scale of the ray: for a ray with very large
values, dual simplex now uses the proof made for HiPO, which holds for values
of any size within the bounds that the rows imply. In addition, a dual simplex
solve that rejects more than `dual_simplex_stall_limit` (default **1000**)
basis changes, plus one for every 10 iterations, stops. Primal simplex then
solves the LP, also when dual simplex has rejected every possible basis
change (upstream: status "Unknown"); it only reports the LP infeasible with a
proof. With `dual_simplex_stall_use_primal` (default **on**) off the status is
"Unknown"; the LPs of the MIP heuristics always stop there.

Infeasible LPs: dual and primal simplex only report "Infeasible" with a proof
that holds when every row and column bound is relaxed by the primal feasibility
tolerance. Before, equality rows that are dependent but for rounding of their
data could make an LP, or a MIP node, infeasible. A proof that is exact but for
the rounding of its multipliers is used only if the solve would end "Unknown".
An LP found infeasible by presolve, or after it, is confirmed on the original
LP: this can take a second solve, without costs, which
`confirm_presolve_infeasible` (default **on**) switches off. An LP that is
infeasible by less than the tolerance ends "Optimal" or "Unknown". MIP presolve
still has no such check.

Basis LU: a build with `-DHIGHS_WITH_GTLU=ON` also has the LU of
[gtopt-lu](https://github.com/gtopt-community/gtopt-lu) (v0.4.0).
`simplex_lu_backend` selects it: "highs" (default), "gtlu" or "gtlu_basis";
crossover follows it unless `crossover_lu_backend` has another value. The
crossover after HiPO always uses the native LU: `crossover_lu_backend` has no
effect there, and the log says so. Without
that build option the gtlu values are refused. Parallel simplex (SIP and PAMI)
falls back to the serial dual simplex with gtlu.

**Known defect of dse.8 and of HiGHS 1.16.1, fixed in dse.9:** a thread that
has used HiGHS can crash the process with a segmentation fault when it ends
without a scheduler reset (seen with glibc 2.39, about 1 of 160 runs of one
test program). The worker threads are now detached before they are told to
leave.

**Known defect of dse.7 (earlier releases not checked), fixed in dse.8:** with
`simplex_lu_backend = gtlu_basis` and scaling on, a MIP can end as optimal
with a wrong objective value. The factor restored between strong-branching
trials was of the unscaled matrix. The default backend, "highs", is not
affected.

MIP that starts from a good solution (since dse.10). All these options are off
by default, that is, HiGHS solves as before; none of them uses time in its
decisions. They are for large models, where one LP of a sub-MIP takes minutes.

- `mip_heuristic_root_improvement` (default **0**): passes that improve a
  feasible solution at the root node before the cuts. 1: 1-opt and one rounding
  of the neighbourhood of the first LP relaxation; k > 1: also up to k - 1
  sub-MIPs with a limit on the LP iterations.
- `mip_submip_max_lp_iterations` (default **0**, no limit): limit on the simplex,
  IPM and crossover iterations of each sub-MIP, with those of its own sub-MIPs.
- `mip_submip_parent_basis` (default **on**): the first LP of a sub-MIP starts
  with simplex from the basis of the MIP that it comes from. Off:
  `mip_lp_solver` solves it from scratch.
- `mip_submip_basis_iteration_factor` (default **inf**, no limit): limit on the
  iterations of that simplex, as a multiple of the number of rows. Beyond it the
  LP is solved from scratch if `mip_lp_solver` is an IPM.
- `mip_ipm_min_lp_rows` (default: never): number of rows from which HiPO or IPX
  solves the LPs that have no useful basis: the first one of a sub-MIP, the one
  that repairs a solution, and the one of a rounded point.
- `mip_submip_stop_at_gap` (default **off**): a sub-MIP of any level stops when
  its solution ends the main MIP by its gap or by `objective_target`.
- `mip_repair_lp_solver` (default **simplex**): solver of the LP with fixed
  integers that repairs a solution outside the tolerances. "ipx" and "hipo" do
  it without crossover, and simplex only if the point is still infeasible.

Other changes of dse.10. These have no option, except where one is named:

- MIP: a solution given in the callback `kCallbackMipUserSolution` is stored as
  it is if it is feasible in the original model. Before, postsolve could move it
  outside the tolerances, and then an LP repaired it.
- Postsolve without a basis (no crossover): the dual of an inequality that
  presolve used to substitute a column could have the wrong sign, and the solve
  ended "Unknown". Now it is moved to the reduced costs.
- `Highs::crossover`: after adding rows, the row-wise matrix was read as
  column-wise, which gave an error or the crossover of another LP.
- Dual simplex with several threads (PAMI) skips the rows that a failed proof of
  infeasibility had excluded, as the serial one does. Before, it could choose the
  same row for ever.
- With the crossover shortcut on, IPX also accepts a point that HiPO has checked
  for crossover but that its own check, with other norms, refuses.
- A failed crossover, and an IPX run that gives no basis: see above.
- The OpenBLAS that the build fetches is linked statically into
  `libhighs_extras`, and its symbols are hidden (HiGHS #3993). Before, a shared
  `libopenblas.so.0` could take the place of the one of the system.
- With `log_dev_level` > 0, the log has the cost and the yield of each round of
  root separation, and a line per sub-MIP.

Changes of dse.12. The defaults of the solvers stay; what changes by default is
how a solve ends:

- "Infeasible" for an LP needs a proof that holds within the feasibility
  tolerance: see "Infeasible LPs" above. An infeasible LP can take a second,
  short solve (`confirm_presolve_infeasible`).
- After simplex has gone on from a numerical failure, "Optimal" needs the
  tolerances themselves, not 100 times them: such a solve can end "Unknown"
  where another result would have been doubtful.

Fixes (the faults marked * are also in HiGHS 1.16.1):

- * HiPO with `hipo_engine` = `v1` and IPX could iterate without end on LPs with
  a very large cost (2^46 or more) next to normal ones. They now stop after 50
  iterations in which neither the complementarity nor an infeasibility above
  its tolerance falls by 10 %. No rule depends on time.
- * A HiPO step could go just past the boundary and end the solve with "Iterate
  has negative component".
- * Feasible LPs, and nodes of a MIP, with equality rows that are dependent but
  for rounding could be reported infeasible.
- * MIP presolve could fix columns that a row with small coefficients lets move:
  a MIP with coefficients of 1e-8 ended "Optimal" with 4 instead of 3.5.
- A singular basis in simplex ended the solve with "Solve error" or "Not Set"
  for a valid LP; simplex now goes on.
- An interrupt set by a callback in one run also stopped all later runs of the
  same `Highs` object.
- IPX and HiPO check for an interrupt more often.
- The dual of a variable that IPX had taken as fixed at a bound could be
  negative by rounding.

New options, all off or `native` by default: `hipo_ldlt_backend` and
`hipo_double_double_retry`, see above. They need gtlu 0.6.0, which the build
fetches.

Changes of dse.11. Two defaults are new:

- The HiPO crossover shortcut is on again (1e-6). It is faster on most of the
  large LPs measured, and slower on one public model, the relaxation of
  savsched1 (215 to 259 s against 129 to 132 s). To switch it off, set
  `hipo_crossover_shortcut_tolerance` to 0.
- The simplex clean-up after crossover does not perturb the bounds
  (`ipm_cleanup_primal_bound_perturbation_multiplier` = 0). Besides the
  iterations, this changes a status: with loose IPM tolerances, dse.10 could end
  with "Infeasible" for a feasible LP that is now "Optimal".

Fixes:

- When the clean-up after the crossover shortcut was given up and IPX continued,
  the second clean-up started from the basis where the first one had stopped,
  not from the new crossover basis. This fault was in dse.8 to dse.10.
- `Highs::getBasicVariables` crashed after IPX with crossover when no simplex
  clean-up was needed (also in HiGHS 1.16.1).
- `hipo_crossover_shortcut_cleanup_max_work` holds for all the simplex solves of
  the clean-up together, and the work of primal simplex includes the loops that
  were not counted. Before, each solve had its own limit.
- With the crossover shortcut on, HiPO's optimal solution was lost if IPX
  accepted its point and crossover then gave no basis: a feasible, badly scaled
  LP could end "Infeasible".
- IPX took starting values far below 1e-30 from HiPO as they were. A scaling
  factor then became zero, the variable was treated as fixed, and the IPX
  iterations could fail. Now 1e-30 is the smallest value, as in the iterations.
- `highs_xover_build_info` of the C API of crossover still said dse.7.

Root diving: `mip_heuristic_root_diving` (default **0**: off) dives in the LP
relaxation at the root node while there is no feasible solution, rounding the
fractional columns up, closest first. It is meant for models with build
decisions or fixed charges, where the relaxation uses small fractions of them,
and both rounding to nearest and fixing the columns at zero (RENS) give
infeasible problems. Not used in sub-MIPs. The log has a line with the
requested and the resolved value, and another one with the LPs and iterations of
the dive. Its limit is the number of simplex iterations so far (without the
iterations of an IPM and the pivots of its crossover), at least 10000.

- -1: auto. Off at present.
- 1: before root separation. On network expansion MIPs of about 10^5 columns it
  found a solution within two minutes where the default had none after more than
  four. A dive that finds nothing changes the path of the solve, like another
  random seed does.
- 2: after the other root heuristics, if none found a solution. Nothing changes
  in the other cases, but on large models this point may never be reached.
- 3: 1 if at least 90 % of the integer columns are in an equality row, as in
  unit commitment or network design with a degree or type equation per build
  decision, otherwise off. Rounding one of them makes others move.

Log: each run lists its options that differ from the defaults
("Non-default options: ..."), and the header of HiPO names its engine.

**ABI WARNING (intentional break):** the patch adds members to
`HighsOptionsStruct`, which changes `sizeof(Highs)`. This fork is NOT a
drop-in `libhighs.so` for binaries/plugins compiled against upstream HiGHS
headers (heap corruption reproduced: `free(): invalid pointer`). Consume by
**rebuilding your project against this fork's headers** (that is the
supported model — e.g. gtopt resolves HiGHS at build time via
`FindHiGHS.cmake` and passes its plugin shadowing check because RUNPATH and
headers coincide).

Maintenance: rebase these commits onto each upstream tag you adopt;
watch `HighsInterface.cpp` / `Highs.cpp` / `HEkk*`.

Slow tests (opt-in, label `slow`): `-DHIGHS_SLOW_TESTS=ON`, then
`ctest -L slow --no-tests=error`.  They solve the LP relaxation of a
1.4M-row unit-commitment week MIP of the Chilean system, fetched on
demand and checked by SHA-256.  See
[check/slow/README.md](check/slow/README.md).

**License.** HiGHS is distributed under the MIT License
([LICENSE.txt](LICENSE.txt), copyright HiGHS).  The DSE carry-over
patches of this fork are contributed under the same MIT License, by the
gtopt authors, so they can be proposed upstream as they are.  This fork
is not an official HiGHS release; it is maintained by the
[gtopt community](https://github.com/gtopt-community) and used by
[gtopt](https://github.com/gtopt-community/gtopt) (CMake option
`GTOPT_HIGHS_DSE`).  Releases: tags `gtopt-<HiGHS version>-dse.<n>`.

---

# HiGHS - Linear optimization software

<!-- ![Build Status](https://github.com/ERGO-Code/HiGHS/actions/workflows/build.yml/badge.svg) -->

[![Build Status][fast_build_svg]][fast_build_link]
[![Build Status][linux_build_svg]][linux_build_link]
[![Build Status][macos_build_svg]][macos_build_link]
[![Build Status][windows_build_svg]][windows_build_link]
\
[![Conan Center](https://img.shields.io/conan/v/highs)](https://conan.io/center/recipes/highs)
\
[![PyPi](https://img.shields.io/pypi/v/highspy.svg)](https://pypi.python.org/pypi/highspy)
[![PyPi](https://img.shields.io/pypi/dm/highspy.svg)](https://pypi.python.org/pypi/highspy)
\
[![NuGet version](https://img.shields.io/nuget/v/Highs.Native.svg)](https://www.nuget.org/packages/Highs.Native)
[![NuGet download](https://img.shields.io/nuget/dt/Highs.Native.svg)](https://www.nuget.org/packages/Highs.Native)

[fast_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-fast.yml/badge.svg
[fast_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-fast.yml
[linux_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-linux.yml/badge.svg
[linux_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-linux.yml
[macos_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-macos.yml/badge.svg
[macos_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-macos.yml
[windows_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-windows.yml/badge.svg
[windows_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-windows.yml

- [About HiGHS](#about-highs)
- [Documentation](#documentation)
- [Installation](#installation)
  - [Build from source using CMake](#build-from-source-using-cmake)
  - [Build with Meson*](#build-with-meson)
  - [Build with Nix*](#build-with-nix)
  - [Precompiled binaries](#precompiled-binaries)
- [Running HiGHS](#running-highs)
- [Interfaces](#interfaces)
  - [Python](#python)
  - [C](#c)
  - [CSharp](#csharp)
  - [Fortran](#fortran)
- [Reference](#reference)

<a id="about-highs"></a>

## About HiGHS

HiGHS is a high performance serial and parallel solver for large scale sparse
linear optimization problems of the form

$$ \min \quad \dfrac{1}{2}x^TQx + c^Tx \qquad \textrm{s.t.}~ \quad L \leq Ax \leq U; \quad l \leq x \leq u $$

where $Q$ must be positive semi-definite and, if $Q$ is zero, there may be a requirement that some of the variables take integer values. Thus HiGHS can solve linear programming (LP) problems, convex quadratic programming (QP) problems, and mixed integer programming (MIP) problems. It is mainly written in C++, but also has some C. It has been developed and tested on various Linux, MacOS and Windows installations. No third-party dependencies are required.

HiGHS has primal and dual revised simplex solvers, originally written by Qi Huangfu and further developed by Julian Hall. It also has an interior point solver for LP written by Lukas Schork, an active set solver for QP written by Michael Feldmeier, and a MIP solver written by Leona Gottwald. Other features have been added by Julian Hall and Ivet Galabova, who manages the software engineering of HiGHS and interfaces to C, C#, FORTRAN, Julia and Python.

Find out more about HiGHS at https://www.highs.dev.

Although HiGHS is freely available under the MIT license, we would be pleased to learn about users' experience and give advice via email sent to highsopt@gmail.com.

<a id="documentation"></a>

## Documentation

Documentation is available at https://ergo-code.github.io/HiGHS/.

<a id="installation"></a>

## Installation

<a id="build-from-source-using-cmake"></a>

### Build from source using CMake

HiGHS uses CMake as build system, and requires at least version 3.15. To generate build files in a new subdirectory called 'build', run:

```shell
    cmake -S . -B build
    cmake --build build
```
This installs the executable `bin/highs` and the library `lib/highs`.

To test whether the compilation was successful, change into the build directory and run

```shell
    ctest
```
More details on building with CMake can be found in `HiGHS/cmake/README.md`.

<a id="build-with-meson"></a>

#### Build with Meson

As an alternative, HiGHS can be installed using the `meson` build interface:
``` sh
meson setup bbdir -Dwith_tests=True
meson test -C bbdir
```
_The meson build files are provided by the community and are not officially supported by the HiGHS development team._ **If you use this method and encounter issues, please consider contributing fixes or updates by checking the [HiGHS Contribution Guide](https://github.com/ERGO-Code/HiGHS/blob/master/CONTRIBUTING.md).**

<a id="build-with-nix"></a>

#### Build with Nix

There is a nix flake that provides the `highs` binary:

```shell
nix run .
```

You can even run [without installing
anything](https://determinate.systems/posts/nix-run/), supposing you have
installed [nix](https://nixos.org/download.html):

```shell
nix run github:ERGO-Code/HiGHS
```

The nix flake also provides the python package:

```shell
nix build .#highspy
tree result/
```

And a devShell for testing it:

```shell
nix develop .#highspy
python
>>> import highspy
>>> highspy.Highs()
```

_The nix build files are provided by the community and are not officially supported by the HiGHS development team._

<a id="precompiled-binaries"></a>

### Precompiled binaries

Precompiled static binaries are available at https://github.com/ERGO-Code/HiGHS/releases.

Additionally, there is one package containing shared libraries for Windows x64.

The `*-mit` binary packages contain HiGHS and are MIT-licenced.
The `*-apache` binary packages contain HiGHS with HiPO and are Apache-licenced, due to the licensing of the dependencies of HiPO. For more information, see [THIRD_PARTY_NOTICES.md](https://github.com/ERGO-Code/HiGHS/blob/master/THIRD_PARTY_NOTICES.md).

If you have any questions or requests for more platforms and binaries, please get in touch with us at hello@highs.dev.

<a id="running-highs"></a>

## Running HiGHS

HiGHS can read MPS files and (CPLEX) LP files, and the following command
solves the model in `ml.mps`

```shell
    highs ml.mps
```
#### Command line options

When HiGHS is run from the command line, some fundamental option values may be
specified directly. Many more may be specified via a file. Formally, the usage
is:

```shell
$ bin/highs --help
usage:
      ./bin/highs [options] [file]

options:
      --model_file file          File of model to solve.
      --options_file file        File containing HiGHS options.
      --read_solution_file file  File of solution to read.
      --read_basis_file text     File of initial basis to read.
      --write_model_file text    File for writing out model.
      --solution_file text       File for writing out solution.
      --write_basis_file text    File for writing out final basis.
      --presolve text            Set presolve option to:
                                   "choose" * default
                                   "on"
                                   "off"
      --solver text              Set solver option to:
                                   "choose" * default
                                   "simplex"
                                   "ipm"
      --parallel text            Set parallel option to:
                                   "choose" * default
                                   "on"
                                   "off"
      --threads int              Set maximum number of threads to use:
                                 0: automatic * default
      --run_crossover text       Set run_crossover option to:
                                   "choose"
                                   "on" * default
                                   "off"
      --time_limit float         Run time limit (seconds - double).
      --random_seed int          Seed to initialize random number
                                 generation.
      --ranging text             Compute cost, bound, RHS and basic
                                 solution ranging:
                                   "on"
                                   "off" * default
  -v, --version                  Print version.
  -h, --help                     Print help.

```
For a full list of options, see the [options page](https://ergo-code.github.io/HiGHS/stable/options/definitions/) of the documentation website.

<a id="interfaces"></a>

## Interfaces

There are HiGHS interfaces for C, C#, FORTRAN, and Python in `HiGHS/highs/interfaces`, with example driver files in `HiGHS/examples/`. More on language and modelling interfaces can be found at https://ergo-code.github.io/HiGHS/stable/interfaces/other/.

We are happy to give a reasonable level of support via email sent to highsopt@gmail.com.

<a id="python"></a>

### Python

The python package `highspy` is a thin wrapper around HiGHS and is available on [PyPi](https://pypi.org/project/highspy/). It can be easily installed via `pip` by running

```shell
$ pip install highspy
```

Alternatively, `highspy` can be built from source.  Download the HiGHS source code and run

```shell
pip install .
```
from the root directory.

The python package `highspy` depends on the `numpy` package and `numpy` will be installed as well, if it is not already present.

The installation can be tested using the small example `HiGHS/examples/call_highs_from_python_highspy.py`.

The [Google Colab Example Notebook](https://colab.research.google.com/drive/1JmHF53OYfU-0Sp9bzLw-D2TQyRABSjHb?usp=sharing) also demonstrates how to call `highspy`.

To use HiPO in Python, the additional `highspy-extras` is required. It contains the HiPO dependencies and is Apache 2.0 licensed. It can be installed with

```shell
$ pip install highspy[extras]
```

For more details, see https://ergo-code.github.io/HiGHS/ at Interfaces -> Python -> HiPO in Python.

<a id="c"></a>

### C
The C API is in `HiGHS/highs/interfaces/highs_c_api.h`. It is included in the default build. For more details, check out the documentation website https://ergo-code.github.io/HiGHS/.

<a id="csharp"></a>

### CSharp

The nuget package Highs.Native is on https://www.nuget.org, at https://www.nuget.org/packages/Highs.Native/.

It can be added to your C# project with `dotnet`

```shell
dotnet add package Highs.Native --version 1.16.1
```

The nuget package contains runtime libraries for

* `win-x64`
* `win-x86`
* `linux-x64`
* `linux-arm64`
* `linux-arm`
* `macos-x64`
* `macos-arm64`

Details for building locally can be found in `nuget/README.md`.

<a id="fortran"></a>

### Fortran

The Fortran API is in `HiGHS/highs/interfaces/highs_fortran_api.f90`. It is *not* included in the default build. For more details, check out the documentation website https://ergo-code.github.io/HiGHS/.


<a id="reference"></a>

## Reference

If you use HiGHS in an academic context, please acknowledge this and cite the following article.

Parallelizing the dual revised simplex method
Q. Huangfu and J. A. J. Hall
Mathematical Programming Computation, 10 (1), 119-142, 2018.
DOI: [10.1007/s12532-017-0130-5](https://link.springer.com/article/10.1007/s12532-017-0130-5)
