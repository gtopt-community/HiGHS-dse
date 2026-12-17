/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file lp_data/HighsLuCApi.cpp
 * @brief Minimal standalone sparse LU C API (native HFactor or gtopt-lu)
 */
#include "lp_data/HighsLuCApi.h"

#include <memory>
#include <new>
#include <numeric>
#include <vector>

#include "simplex/HighsGtluBackend.h"
#include "simplex/HighsLuBackend.h"

namespace {
struct HighsLuHandle {
  HighsLuConfig config;
  std::unique_ptr<HighsLuBackend> backend;
  HighsInt n = 0;
  std::vector<HighsInt> start;
  std::vector<HighsInt> index;
  std::vector<double> value;
  std::vector<HighsInt> basic_index;
  bool factored = false;
};
}  // namespace

uint32_t highs_lu_abi_version(void) { return HIGHS_LU_ABI_VERSION; }

void* highs_lu_create(const int32_t n, const int32_t backend,
                      const double threshold_u, const int32_t ordering) {
  if (n < 0 || (backend != HIGHS_LU_BACKEND_HIGHS &&
                backend != HIGHS_LU_BACKEND_GTLU &&
                backend != HIGHS_LU_BACKEND_GTLU_BASIS) ||
      ordering < HIGHS_LU_ORDERING_NATURAL ||
      ordering > HIGHS_LU_ORDERING_BTF_AMD) {
    return nullptr;
  }
  try {
    std::unique_ptr<HighsLuHandle> h(new HighsLuHandle());
    h->n = n;
    h->config.backend = static_cast<HighsLuBackendType>(backend);
    h->config.threshold_u =
        (threshold_u > 0.0 && threshold_u <= 1.0) ? threshold_u : 0.1;
    h->config.ordering = static_cast<HighsGtluOrdering>(ordering);
    h->config.update_mode = h->config.backend == HighsLuBackendType::kGtluBasis
                                ? HighsGtluUpdateMode::kForrestTomlin
                                : HighsGtluUpdateMode::kRefactor;
    if (!isHighsLuBackendCompiled(h->config.backend)) return nullptr;
    if (h->config.backend == HighsLuBackendType::kGtlu) {
      h->backend = createHighsGtluBackend(h->config, nullptr);
    } else if (h->config.backend == HighsLuBackendType::kGtluBasis) {
      h->backend = createHighsGtluBasisBackend(h->config, nullptr);
    } else {
      h->backend.reset(new HighsNativeLuBackend());
    }
    h->basic_index.resize(n);
    std::iota(h->basic_index.begin(), h->basic_index.end(), HighsInt{0});
    return h.release();
  } catch (...) {
    return nullptr;
  }
}

int32_t highs_lu_factor(void* handle, const int32_t n, const int32_t* start,
                        const int32_t* index, const double* value) {
  if (handle == nullptr || start == nullptr || n < 0) return -1;
  HighsLuHandle* h = static_cast<HighsLuHandle*>(handle);
  if (n != h->n || start[0] != 0 || start[n] < 0) return -1;
  const HighsInt nnz = start[n];
  if (nnz > 0 && (index == nullptr || value == nullptr)) return -1;
  try {
    h->factored = false;
    if (n == 0) {
      h->factored = true;
      return 0;
    }
    h->start.assign(start, start + n + 1);
    h->index.clear();
    h->value.clear();
    if (nnz > 0) {
      h->index.assign(index, index + nnz);
      h->value.assign(value, value + nnz);
    }
    std::iota(h->basic_index.begin(), h->basic_index.end(), HighsInt{0});
    h->backend->setup(n, n, n, h->start.data(), h->index.data(),
                      h->value.data(), h->basic_index.data(), 0.1, 1e-10,
                      nullptr);
    const HighsInt deficiency = h->backend->build();
    if (deficiency < 0) return -1;
    h->factored = true;
    return static_cast<int32_t>(deficiency);
  } catch (...) {
    return -1;
  }
}

int32_t highs_lu_solve(void* handle, const int32_t transpose, double* x) {
  if (handle == nullptr || x == nullptr) return -1;
  HighsLuHandle* h = static_cast<HighsLuHandle*>(handle);
  if (!h->factored) return -1;
  try {
    return h->backend->solveOriginal(transpose != 0, x) == 0 ? 0 : -1;
  } catch (...) {
    return -1;
  }
}

double highs_lu_condest(void* handle) {
  if (handle == nullptr) return -1.0;
  HighsLuHandle* h = static_cast<HighsLuHandle*>(handle);
  if (!h->factored) return -1.0;
  try {
    return h->backend->condest();
  } catch (...) {
    return -1.0;
  }
}

void highs_lu_destroy(void* handle) {
  delete static_cast<HighsLuHandle*>(handle);
}
