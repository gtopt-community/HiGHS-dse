/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HighsLuBackend.cpp
 * @brief Pluggable basis LU backend interface and native HFactor wrapper
 */
#include "simplex/HighsLuBackend.h"

#include <chrono>
#include <cstdlib>
#include <stdexcept>

#include "lp_data/HighsOptions.h"

namespace {
using Clock = std::chrono::steady_clock;

double elapsedSeconds(const Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

bool envValue(const char* name, std::string& value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return false;
  value = raw;
  return true;
}

bool parseBackendName(const std::string& value, HighsLuBackendType& backend) {
  if (value == kHighsLuBackendString) {
    backend = HighsLuBackendType::kHighs;
    return true;
  }
  if (value == kGtluLuBackendString) {
    backend = HighsLuBackendType::kGtlu;
    return true;
  }
  return false;
}
}  // namespace

bool isHighsLuBackendCompiled(const HighsLuBackendType backend) {
  if (backend == HighsLuBackendType::kHighs) return true;
#ifdef HIGHS_WITH_GTLU
  if (backend == HighsLuBackendType::kGtlu) return true;
#endif
  return false;
}

const char* highsLuBackendName(const HighsLuBackendType backend) {
  switch (backend) {
    case HighsLuBackendType::kHighs:
      return kHighsLuBackendString.c_str();
    case HighsLuBackendType::kGtlu:
      return kGtluLuBackendString.c_str();
  }
  return "unknown";
}

const char* highsGtluOrderingName(const HighsGtluOrdering ordering) {
  switch (ordering) {
    case HighsGtluOrdering::kNatural:
      return "natural";
    case HighsGtluOrdering::kBtf:
      return "btf";
    case HighsGtluOrdering::kBtfMd:
      return "btf_md";
    case HighsGtluOrdering::kBtfAmd:
      return "btf_amd";
  }
  return "btf_md";
}

bool parseHighsGtluOrdering(const std::string& name,
                            HighsGtluOrdering& ordering) {
  if (name == "natural") {
    ordering = HighsGtluOrdering::kNatural;
    return true;
  }
  if (name == "btf") {
    ordering = HighsGtluOrdering::kBtf;
    return true;
  }
  if (name == "btf_md") {
    ordering = HighsGtluOrdering::kBtfMd;
    return true;
  }
  if (name == "btf_amd") {
    ordering = HighsGtluOrdering::kBtfAmd;
    return true;
  }
  return false;
}

bool resolveHighsLuConfig(const HighsOptions& options,
                          const bool for_crossover, HighsLuConfig& config,
                          std::string& error_message) {
  std::string backend_str = options.simplex_lu_backend;
  if (for_crossover && options.crossover_lu_backend != kHighsChooseString) {
    backend_str = options.crossover_lu_backend;
  }
  std::string env_str;
  if (for_crossover && envValue("HIGHS_CROSSOVER_LU_BACKEND", env_str)) {
    backend_str = env_str;
  } else if (envValue("HIGHS_SIMPLEX_LU_BACKEND", env_str)) {
    backend_str = env_str;
  }
  if (!parseBackendName(backend_str, config.backend)) {
    error_message = "Invalid LU backend \"" + backend_str +
                    "\" (expected \"highs\" or \"gtlu\")";
    return false;
  }

  config.threshold_u = options.gtlu_threshold_u;
  if (envValue("HIGHS_GTLU_THRESHOLD_U", env_str)) {
    char* end = nullptr;
    const double parsed = std::strtod(env_str.c_str(), &end);
    if (end == env_str.c_str() || *end != '\0' || !(parsed > 0.0) ||
        parsed > 1.0) {
      error_message = "Invalid HIGHS_GTLU_THRESHOLD_U=\"" + env_str +
                      "\" (expected a number in (0, 1])";
      return false;
    }
    config.threshold_u = parsed;
  }
  if (!(config.threshold_u > 0.0) || config.threshold_u > 1.0) {
    error_message = "gtlu_threshold_u must be in (0, 1]";
    return false;
  }

  if (!parseHighsGtluOrdering(options.gtlu_ordering, config.ordering)) {
    error_message = "Invalid gtlu_ordering \"" + options.gtlu_ordering + "\"";
    return false;
  }
  if (envValue("HIGHS_GTLU_ORDERING", env_str)) {
    if (!parseHighsGtluOrdering(env_str, config.ordering)) {
      error_message = "Invalid HIGHS_GTLU_ORDERING=\"" + env_str +
                      "\" (expected natural, btf, btf_md or btf_amd)";
      return false;
    }
  }

  std::string update_mode = options.gtlu_update_mode;
  if (envValue("HIGHS_GTLU_UPDATE_MODE", env_str)) update_mode = env_str;
  if (update_mode == "pf" || update_mode == "product_form") {
    config.update_mode = HighsGtluUpdateMode::kProductForm;
  } else if (update_mode == "refactor") {
    config.update_mode = HighsGtluUpdateMode::kRefactor;
  } else {
    error_message = "Invalid gtlu update mode \"" + update_mode +
                    "\" (expected \"pf\" or \"refactor\")";
    return false;
  }

  config.max_updates = options.gtlu_max_updates;
  if (envValue("HIGHS_GTLU_MAX_UPDATES", env_str)) {
    char* end = nullptr;
    const long parsed = std::strtol(env_str.c_str(), &end, 10);
    if (end == env_str.c_str() || *end != '\0' || parsed < 1 ||
        parsed > kHighsIInf) {
      error_message = "Invalid HIGHS_GTLU_MAX_UPDATES=\"" + env_str + "\"";
      return false;
    }
    config.max_updates = static_cast<HighsInt>(parsed);
  }
  if (config.max_updates < 1) {
    error_message = "gtlu_max_updates must be >= 1";
    return false;
  }

  if (!isHighsLuBackendCompiled(config.backend)) {
    error_message =
        "LU backend \"gtlu\" was requested, but this HiGHS binary was built "
        "without HIGHS_WITH_GTLU (rebuild with -DHIGHS_WITH_GTLU=ON)";
    return false;
  }
  return true;
}

std::string describeHighsLuBackend(const HighsLuConfig& config) {
  if (config.backend == HighsLuBackendType::kHighs) {
    return "highs (HFactor)";
  }
  std::string desc = "gtlu 0.2.0 (";
  desc += highsGtluOrderingName(config.ordering);
  desc += ", threshold u=" + std::to_string(config.threshold_u);
  desc += ", scaling=" + std::string(config.scaling_max ? "max" : "none");
  desc += ", update=" +
          std::string(config.update_mode == HighsGtluUpdateMode::kProductForm
                          ? "pf"
                          : "refactor");
  desc += ")";
  return desc;
}

HighsNativeLuBackend::HighsNativeLuBackend(HFactor* external_factor) {
  if (external_factor != nullptr) factor_ = external_factor;
}

void HighsNativeLuBackend::setup(
    const HighsInt num_col, const HighsInt num_row, const HighsInt num_basic,
    const HighsInt* a_start, const HighsInt* a_index, const double* a_value,
    HighsInt* basic_index, const double pivot_threshold,
    const double pivot_tolerance, const HighsLogOptions* log_options,
    const bool use_original_logic, const HighsInt update_method) {
  factor_->setupGeneral(num_col, num_row, num_basic, a_start, a_index, a_value,
                        basic_index, pivot_threshold, pivot_tolerance,
                        kHighsDebugLevelMin, log_options, use_original_logic,
                        update_method);
  diagnostics_ = HighsLuDiagnostics();
}

void HighsNativeLuBackend::setupMatrix(const HighsInt* a_start,
                                       const HighsInt* a_index,
                                       const double* a_value) {
  factor_->setupMatrix(a_start, a_index, a_value);
}

void HighsNativeLuBackend::setBasicIndex(HighsInt* basic_index) {
  factor_->basic_index = basic_index;
}

HighsInt HighsNativeLuBackend::build(
    HighsTimerClock* factor_timer_clock_pointer) {
  const bool was_refactor = factor_->refactor_info_.use;
  const auto t0 = Clock::now();
  const HighsInt deficiency = factor_->build(factor_timer_clock_pointer);
  const double dt = elapsedSeconds(t0);
  if (was_refactor) {
    diagnostics_.refactor_seconds += dt;
    diagnostics_.num_refactorizations++;
  } else {
    diagnostics_.factor_seconds += dt;
    diagnostics_.num_factorizations++;
  }
  diagnostics_.fill_nnz = factor_->invert_num_el;
  diagnostics_.last_pivot_ratio = -1.0;
  return deficiency;
}

void HighsNativeLuBackend::ftran(
    HVector& rhs, const double expected_density,
    HighsTimerClock* factor_timer_clock_pointer) const {
  factor_->ftranCall(rhs, expected_density, factor_timer_clock_pointer);
}

void HighsNativeLuBackend::btran(
    HVector& rhs, const double expected_density,
    HighsTimerClock* factor_timer_clock_pointer) const {
  factor_->btranCall(rhs, expected_density, factor_timer_clock_pointer);
}

void HighsNativeLuBackend::ftran(std::vector<double>& rhs) {
  const auto t0 = Clock::now();
  factor_->ftranCall(rhs);
  diagnostics_.ftran_seconds += elapsedSeconds(t0);
}

void HighsNativeLuBackend::btran(std::vector<double>& rhs) {
  const auto t0 = Clock::now();
  factor_->btranCall(rhs);
  diagnostics_.btran_seconds += elapsedSeconds(t0);
}

void HighsNativeLuBackend::update(HVector* aq, HVector* ep, HighsInt* iRow,
                                  HighsInt* hint) {
  const auto t0 = Clock::now();
  factor_->update(aq, ep, iRow, hint);
  diagnostics_.update_seconds += elapsedSeconds(t0);
  diagnostics_.num_updates++;
}

HighsInt HighsNativeLuBackend::solveOriginal(const bool transpose, double* x) {
  if (factor_->num_row <= 0) return 0;
  const HighsInt n = factor_->num_row;
  std::vector<double> work(x, x + n);
  if (transpose) {
    for (HighsInt i = 0; i < n; i++) {
      const HighsInt v = factor_->basic_index[i];
      if (v < 0 || v >= n) return -1;
      work[i] = x[v];
    }
    btran(work);
    for (HighsInt i = 0; i < n; i++) x[i] = work[i];
  } else {
    ftran(work);
    for (HighsInt i = 0; i < n; i++) {
      const HighsInt v = factor_->basic_index[i];
      if (v < 0 || v >= n) return -1;
      x[v] = work[i];
    }
  }
  return 0;
}

double HighsNativeLuBackend::condest() { return -1.0; }

bool HighsNativeLuBackend::setPivotThreshold(
    const double new_pivot_threshold) {
  return factor_->setPivotThreshold(new_pivot_threshold);
}

void HighsNativeLuBackend::setTimeLimit(const double time_limit) {
  factor_->setTimeLimit(time_limit);
}

void HighsNativeLuBackend::addCols(const HighsInt num_new_col) {
  factor_->addCols(num_new_col);
}

void HighsNativeLuBackend::deleteNonbasicCols(
    const HighsInt num_deleted_col) {
  factor_->deleteNonbasicCols(num_deleted_col);
}

void HighsNativeLuBackend::addRows(const HighsSparseMatrix* ar_matrix) {
  factor_->addRows(ar_matrix);
}

InvertibleRepresentation HighsNativeLuBackend::getInvert() const {
  return factor_->getInvert();
}

void HighsNativeLuBackend::setInvert(
    const InvertibleRepresentation& invert) {
  factor_->setInvert(invert);
}

HighsInt HighsNativeLuBackend::rankDeficiency() const {
  return factor_->rank_deficiency;
}

const std::vector<HighsInt>& HighsNativeLuBackend::rowWithNoPivot() const {
  return factor_->row_with_no_pivot;
}

const std::vector<HighsInt>& HighsNativeLuBackend::varWithNoPivot() const {
  return factor_->var_with_no_pivot;
}

double HighsNativeLuBackend::buildSyntheticTick() const {
  return factor_->build_synthetic_tick;
}

RefactorInfo& HighsNativeLuBackend::refactorInfo() {
  return factor_->refactor_info_;
}

const RefactorInfo& HighsNativeLuBackend::refactorInfo() const {
  return factor_->refactor_info_;
}

HighsInt HighsNativeLuBackend::numRow() const { return factor_->num_row; }

HighsInt HighsNativeLuBackend::invertNumEl() const {
  return factor_->invert_num_el;
}

HighsInt HighsNativeLuBackend::basisMatrixNumEl() const {
  return factor_->basis_matrix_num_el;
}

HighsInt HighsNativeLuBackend::kernelDim() const {
  return factor_->kernel_dim;
}

HighsInt HighsNativeLuBackend::kernelNumEl() const {
  return factor_->kernel_num_el;
}

const HighsInt* HighsNativeLuBackend::getAstart() const {
  return factor_->getAstart();
}

const HighsInt* HighsNativeLuBackend::getAindex() const {
  return factor_->getAindex();
}

const double* HighsNativeLuBackend::getAvalue() const {
  return factor_->getAvalue();
}

const HighsLuDiagnostics& HighsNativeLuBackend::diagnostics() const {
  return diagnostics_;
}

std::unique_ptr<HighsLuBackend> createHighsLuBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options) {
  if (config.backend == HighsLuBackendType::kHighs) {
    return std::unique_ptr<HighsLuBackend>(new HighsNativeLuBackend());
  }
  return createHighsGtluBackend(config, log_options);
}

#ifndef HIGHS_WITH_GTLU
std::unique_ptr<HighsLuBackend> createHighsGtluBackend(
    const HighsLuConfig&, const HighsLogOptions*) {
  throw std::runtime_error(
      "LU backend \"gtlu\" requested, but HiGHS was built without "
      "HIGHS_WITH_GTLU");
}
#endif
