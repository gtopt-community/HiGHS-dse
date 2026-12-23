# Slow tests (gtopt fork)

Long regression tests on large real LPs, opt-in:

```bash
cmake -S . -B build -DALL_TESTS=ON -DHIGHS_SLOW_TESTS=ON   # + your usual options
cmake --build build -j
cd build && ctest -L slow --no-tests=error --output-on-failure  # only the slow tests
ctest -LE slow                                    # everything else
```

`HIGHS_SLOW_TESTS` is OFF by default, so a plain configure + `ctest` never
registers or runs them. (`BUILD_OPENBLAS=ON` turns `BUILD_TESTING` off
unless `ALL_TESTS=ON`.)
The tests have the labels `slow` and `pcp_week`, run serially, and use 4
solver threads each.

## Data

The data are not in this repository. They are the assets of the data
release
[`solver-tests-pcp-week-1`](https://github.com/gtopt-community/gtopt-cases/releases/tag/solver-tests-pcp-week-1)
of gtopt-cases, which describes them in `solver_tests/pcp_week/`
(README, manifest, a runner for other solvers). `pcp_week_manifest.json`
here is a pinned copy of that manifest: the URLs, the SHA-256 of each
asset and of its decompressed MPS, and the reference objectives come from
it. Changing the data means a new release tag and a new copy.

[`RunSlowTest.cmake`](RunSlowTest.cmake) fetches each file into a cache
(`$HIGHS_DSE_TESTDATA_DIR`, else `$XDG_CACHE_HOME/highs-dse-testdata`, else
`~/.cache/highs-dse-testdata`), checks both SHA-256, decompresses it
(`zstd --long=31` or `xz`), and runs the driver
[`pcp_week_slow_test`](pcp_week_slow_test.cpp). Without network and
without a cached copy, or without `zstd`/`xz`, the test is reported as
skipped, not failed. `HIGHS_DSE_TESTDATA_URL` replaces the base URL (a
mirror); `HIGHS_SLOW_TEST_ARGS` adds driver arguments, comma separated
(e.g. `--set,hipo_crossover_shortcut_tolerance=0`).

The case: a 168-hour unit-commitment week of the Chilean national system
(CEN PCP-like), built by gtopt from data that the Coordinador Eléctrico
Nacional publishes at <https://www.coordinador.cl>. Details, generation
and sizes: the gtopt-cases README.

## Tests and what they guard

Both run the fork's settings plus `threads = 4` and `solver = hipo`;
`--set` (or `HIGHS_SLOW_TEST_ARGS`) changes any option.

| Test | Model | Checks | Guards |
|---|---|---|---|
| `slow_pcp_week_relaxation` | LP relaxation (1.38M rows, 0.80M cols) | Optimal; objective vs reference, rel. 1e-7; wall time logged | HiPO + crossover + clean-up end at the true optimum on a large real LP; the time is the regression signal of the HiPO and clean-up paths |
| `slow_pcp_week_verify_r1` | fixed-integer verify LP of gtopt's MIP start | Optimal; objective vs reference, rel. 1e-7; wall time logged | the LP gtopt solves to verify a start: a wrong status here rejects a good start, a wrong objective mis-ranks it |

No test asserts a time bound: on a shared host the times vary too much to
fail on them, so each test prints `RESULT ... wall=<s>` and the times are
compared by hand (README of gtopt-cases, `results` of the manifest).
The week MIP (`pcp_week_mip` of the manifest) has no slow test.  Under the
fork defaults its root LP alone takes about as long as the relaxation
(about 2 h), so a time-limited MIP run gives no root bound to check.
The ctest `TIMEOUT` (4 h) is only a hang guard.  The LP tests use
tolerance 1e-7 (`PCP_WEEK_REL_TOL`), tighter than the manifest's 1e-5,
because HiGHS ends at a basic solution.  The 1e-5 of the manifest is
there for solvers without crossover.

## Mutation checks

Each check changes one thing and must turn a passing run into a failure.
All of them ran with HiPO adaptive and crossover off, which is cheap
(4 threads, about 4 min each):

| Run | Change | Result |
|---|---|---|
| control | none: relaxation vs its reference, rel. 1e-7 | PASS (959789.548404, rel. error 1.2e-9) |
| cost | every cost multiplied by 1.000001 (`--scale-cost`) | FAIL: objective 959788.921401 off the reference |
| reference | verify_r1 checked against the relaxation's reference | FAIL: objective off the reference |
| status | verify_r1 expected Infeasible | FAIL: status Optimal, expected Infeasible |

The data checks were run as well:
- an unreachable URL with an empty cache gives the ctest status
  `Skipped`, not `Failed`;
- a correct download passes both SHA-256 checks.
