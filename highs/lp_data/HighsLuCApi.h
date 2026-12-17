/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsLuCApi.h
 * @brief Minimal standalone sparse LU C API (native HFactor or gtopt-lu)
 */
#ifndef LP_DATA_HIGHS_LU_C_API_H_
#define LP_DATA_HIGHS_LU_C_API_H_

#include <stdint.h>

#if defined(_WIN32) && defined(HIGHS_LU_CAPI_SHARED)
#define HIGHS_LU_CAPI_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#define HIGHS_LU_CAPI_EXPORT __attribute__((visibility("default")))
#else
#define HIGHS_LU_CAPI_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define HIGHS_LU_ABI_VERSION 1u

#define HIGHS_LU_BACKEND_HIGHS 0
#define HIGHS_LU_BACKEND_GTLU 1
#define HIGHS_LU_BACKEND_GTLU_BASIS 2

#define HIGHS_LU_ORDERING_NATURAL 0
#define HIGHS_LU_ORDERING_BTF 1
#define HIGHS_LU_ORDERING_BTF_MD 2
#define HIGHS_LU_ORDERING_BTF_AMD 3

HIGHS_LU_CAPI_EXPORT uint32_t highs_lu_abi_version(void);

// Creates an LU handle of dimension n. Returns NULL on invalid arguments,
// allocation failure, or if a gtlu backend (HIGHS_LU_BACKEND_GTLU or
// HIGHS_LU_BACKEND_GTLU_BASIS) is requested in a binary built without
// HIGHS_WITH_GTLU.
HIGHS_LU_CAPI_EXPORT void* highs_lu_create(int32_t n, int32_t backend,
                                           double threshold_u,
                                           int32_t ordering);

// Factors the n x n CSC matrix given by (start, index, value). Copies the
// arrays, so the caller may release them on return.
// Returns 0 on success, > 0 if singular/tiny pivots were repaired with unit
// columns (the rank deficiency), or < 0 on invalid input / internal error.
HIGHS_LU_CAPI_EXPORT int32_t highs_lu_factor(void* h, int32_t n,
                                             const int32_t* start,
                                             const int32_t* index,
                                             const double* value);

// In-place solve A x = b (transpose == 0) or A^T x = b (transpose != 0) in
// the original (unpermuted) coordinates of the factored matrix.
// Returns 0 on success, < 0 on error.
HIGHS_LU_CAPI_EXPORT int32_t highs_lu_solve(void* h, int32_t transpose,
                                            double* x);

// Hager-Higham 1-norm condition estimate of A, or -1.0 if unavailable.
HIGHS_LU_CAPI_EXPORT double highs_lu_condest(void* h);

HIGHS_LU_CAPI_EXPORT void highs_lu_destroy(void* h);

#ifdef __cplusplus
}
#endif

#endif  // LP_DATA_HIGHS_LU_C_API_H_
