/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsCrossoverCApi.h
 * @brief Minimal C ABI exposing HiGHS/IPX crossover as a standalone backend.
 *
 * Additive to the HiGHS C API: it does not change the HiGHS extras ABI
 * version or any existing HiGHS symbol. All functions have C linkage and
 * default symbol visibility in libhighs.
 */
#ifndef LP_DATA_HIGHSCROSSOVERCAPI_H_
#define LP_DATA_HIGHSCROSSOVERCAPI_H_

#include <stdint.h>

#if defined(_WIN32) || defined(_WIN64)
#define HIGHS_XOVER_API __declspec(dllexport)
#else
#define HIGHS_XOVER_API __attribute__((visibility("default")))
#endif

#define HIGHS_XOVER_ABI_VERSION 1

/* Additive revisions of ABI version 1 (no struct or symbol of a lower
 * revision changes; a caller probes the new symbols with dlsym):
 *   1: highs_xover_abi_version / highs_xover_build_info /
 *      highs_xover_compute;
 *   2: highs_xover_abi_revision / highs_xover_compute_v2 (simplex clean-up
 *      from the crossover basis, HighsXoverOptions, HighsXoverStats);
 *   3: highs_xover_compute_v3 (HighsXoverShouldStop,
 *      HIGHS_XOVER_STATUS_STOPPED, HIGHS_XOVER_STATUS_TIME_LIMIT). */
#define HIGHS_XOVER_ABI_REVISION 3

/* Outcome status (both the return value of highs_xover_compute and
 * HighsXoverResult::status): */
#define HIGHS_XOVER_STATUS_OPTIMAL 0
#define HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL 1
#define HIGHS_XOVER_STATUS_FAILURE 2
#define HIGHS_XOVER_STATUS_STOPPED 3    /* only from _v3 */
#define HIGHS_XOVER_STATUS_TIME_LIMIT 4 /* only from _v3 */

/* Clean-up after IPX crossover (HighsXoverOptions::cleanup): */
#define HIGHS_XOVER_CLEANUP_NONE 0 /* revision-1 behaviour */
#define HIGHS_XOVER_CLEANUP_SIMPLEX     \
  1 /* HiGHS simplex from the crossover \
       basis when it is not optimal */

/* Basis status codes (HiGHS HighsBasisStatus):
 * 0 = lower (at lower bound, including fixed), 1 = basic,
 * 2 = upper (at upper bound), 3 = zero (nonbasic free at zero). */

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HighsXoverProblem {
  int32_t num_col, num_row;
  const double* col_cost;
  const double* col_lower;
  const double* col_upper;
  const double* row_lower;
  const double* row_upper;
  const int32_t* a_start;
  const int32_t* a_index;
  const double* a_value; /* CSC: a_start has num_col + 1 entries */
  int32_t sense;         /* +1 minimize, -1 maximize */
  double offset;
} HighsXoverProblem;

typedef struct HighsXoverPoint {
  const double* primal;       /* num_col (required) */
  const double* dual;         /* num_row (optional: both dual and
                                 reduced_cost must be given for dual push) */
  const double* reduced_cost; /* num_col (optional) */
  double primal_tol;          /* <= 0 or NaN => HiGHS default (1e-7) */
  double dual_tol;            /* <= 0 or NaN => HiGHS default (1e-7) */
} HighsXoverPoint;

typedef struct HighsXoverResult {
  int32_t status;
  double* primal;       /* caller buffer of num_col doubles (required) */
  double* dual;         /* caller buffer of num_row doubles (optional) */
  double* reduced_cost; /* caller buffer of num_col doubles (optional) */
  int32_t* col_status;  /* caller buffer of num_col int32_t (required) */
  int32_t* row_status;  /* caller buffer of num_row int32_t (optional) */
  double objective;
  double max_primal_violation;
  double max_dual_violation;
  int32_t num_pushes;     /* primal + dual pushes executed */
  int32_t num_iterations; /* basis exchanges (pivots) in crossover */
} HighsXoverResult;

/* Options of highs_xover_compute_v2. Zero-initialised = revision-1
 * behaviour except simplex_strategy (set -1 for automatic). */
typedef struct HighsXoverOptions {
  int32_t cleanup; /* HIGHS_XOVER_CLEANUP_* */
  /* HiGHS simplex_strategy of the clean-up; < 0: automatic = primal
   * simplex (4), the fastest from a crossover basis (near primal feasible,
   * rarely dual feasible). */
  int32_t simplex_strategy;
  double time_limit; /* seconds for crossover + clean-up; <= 0 or
                        non-finite: none */
} HighsXoverOptions;

/* Diagnostics of highs_xover_compute_v2 (optional, may be NULL). */
typedef struct HighsXoverStats {
  int32_t crossover_status;   /* HIGHS_XOVER_STATUS_* right after IPX
                                 crossover, before any clean-up */
  int32_t cleanup_run;        /* 1 when the simplex clean-up ran */
  int32_t cleanup_strategy;   /* simplex_strategy used, -1 if none */
  int32_t cleanup_iterations; /* simplex iterations of the clean-up */
  double crossover_time;      /* seconds in IPX crossover */
  double cleanup_time;        /* seconds in the simplex clean-up */
  double crossover_objective; /* objective of the crossover basis */
  double crossover_max_primal_violation;
  double crossover_max_dual_violation;
} HighsXoverStats;

/* Polled during highs_xover_compute_v3: nonzero = stop */
typedef int32_t (*HighsXoverShouldStop)(void* user_data);

HIGHS_XOVER_API uint32_t highs_xover_abi_version(void);

/* Additive revision of ABI version 1 (HIGHS_XOVER_ABI_REVISION). */
HIGHS_XOVER_API uint32_t highs_xover_abi_revision(void);

HIGHS_XOVER_API const char* highs_xover_build_info(void);

/**
 * Run HiGHS/IPX crossover from the given interior (or approximate) point.
 *
 * Validates all pointers, dimensions, bounds and CSC structure, and catches
 * any C++ exception at the boundary. On return (and as the function return
 * value) status is:
 *   0 (HIGHS_XOVER_STATUS_OPTIMAL): optimal basic vertex found;
 *   1 (HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL): primal-feasible basic vertex
 *     whose dual infeasibility exceeds dual_tol (or LP is unbounded);
 *   2 (HIGHS_XOVER_STATUS_FAILURE): invalid input, no primal-feasible basic
 *     vertex, or numerical/time-limit failure; err_buf holds the reason.
 *
 * HiGHS ignores matrix entries of size at most 1e-9 (small_matrix_value). The
 * reduced costs and the largest violations, hence the status, are those of the
 * LP with all its entries.
 *
 * Output buffers of the caller are only written when non-null; primal and
 * col_status are required. If err_buf != NULL and err_buf_size > 0, it is
 * always NUL-terminated.
 */
HIGHS_XOVER_API int32_t highs_xover_compute(const HighsXoverProblem* prob,
                                            const HighsXoverPoint* pt,
                                            HighsXoverResult* out,
                                            char* err_buf,
                                            int32_t err_buf_size);

/**
 * highs_xover_compute with options (revision 2). With opts == NULL or
 * opts->cleanup == HIGHS_XOVER_CLEANUP_NONE it is exactly
 * highs_xover_compute. With HIGHS_XOVER_CLEANUP_SIMPLEX, a crossover basis
 * that is valid but not optimal (dual infeasible, or primal infeasible beyond
 * primal_tol) is taken as the starting basis of HiGHS simplex on the same LP
 * (presolve off), and the result is the basis / solution of that simplex
 * run: status 0 when it ends optimal, otherwise as highs_xover_compute.
 * stats (optional) reports both phases.
 */
HIGHS_XOVER_API int32_t highs_xover_compute_v2(
    const HighsXoverProblem* prob, const HighsXoverPoint* pt,
    const HighsXoverOptions* opts, HighsXoverResult* out,
    HighsXoverStats* stats, char* err_buf, int32_t err_buf_size);

/**
 * highs_xover_compute_v2 that can be stopped (revision 3). should_stop may be
 * NULL. Otherwise it is called with user_data, from the thread that solves,
 * before crossover, while its starting basis is constructed, before each push,
 * before the clean-up and in each of its simplex iterations. It is not called
 * again once it has returned nonzero. Single factorizations are not
 * interrupted.
 *
 * Two more values of status:
 *   3 (HIGHS_XOVER_STATUS_STOPPED): should_stop returned nonzero;
 *   4 (HIGHS_XOVER_STATUS_TIME_LIMIT): opts->time_limit was reached.
 * There is no solution then: the output buffers are not written, the other
 * members of out are zero, and err_buf says in which phase it ended. If
 * crossover was the phase, stats->crossover_status is that status too.
 */
HIGHS_XOVER_API int32_t highs_xover_compute_v3(
    const HighsXoverProblem* prob, const HighsXoverPoint* pt,
    const HighsXoverOptions* opts, HighsXoverShouldStop should_stop,
    void* user_data, HighsXoverResult* out, HighsXoverStats* stats,
    char* err_buf, int32_t err_buf_size);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* LP_DATA_HIGHSCROSSOVERCAPI_H_ */
