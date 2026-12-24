/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HighsLuBackend.h
 * @brief Pluggable basis LU backend interface for simplex and crossover
 */
#ifndef SIMPLEX_HIGHS_LUBACKEND_H_
#define SIMPLEX_HIGHS_LUBACKEND_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "io/HighsIO.h"
#include "lp_data/HStruct.h"
#include "util/HFactor.h"
#include "util/HFactorConst.h"
#include "util/HVector.h"

enum class HighsLuBackendType : int32_t {
  kHighs = 0,
  kGtlu = 1,
  kGtluBasis = 2,
};

enum class HighsGtluOrdering : int32_t {
  kNatural = 0,
  kBtf = 1,
  kBtfMd = 2,
  kBtfAmd = 3,
};

enum class HighsGtluUpdateMode : int32_t {
  // Product-form (eta) updates applied on top of the gtlu base factors,
  // refactoring when the update limit or a stability check is hit.
  kProductForm = 0,
  // Full refactor (fixed pivots, then re-pivot on failure) on every update.
  kRefactor = 1,
  // Forrest-Tomlin row-eta updates (gtlu::BasisLu only).
  kForrestTomlin = 2,
  // Backend default: Forrest-Tomlin for gtlu_basis, product-form for gtlu.
  kAuto = 3,
};

struct HighsLuConfig {
  HighsLuBackendType backend = HighsLuBackendType::kHighs;
  double threshold_u = 0.1;
  HighsGtluOrdering ordering = HighsGtluOrdering::kBtfMd;
  HighsGtluUpdateMode update_mode = HighsGtluUpdateMode::kAuto;
  bool scaling_max = true;
  bool refine = true;
  HighsInt max_updates = 100;
  // simplex_update_limit: HiGHS enforces it, and a Forrest-Tomlin file
  // follows it instead of ending earlier
  HighsInt simplex_update_limit = 5000;
  double reinvert_tick_scale = 8.0;
  bool reuse_pivots = false;
  HighsInt density_mode = 0;
  // gtlu_basis debug cross-check of the solves (gtlu_verify_solves)
  HighsInt verify = 0;
  // For tests (HIGHS_GTLU_REFUSE_UPDATE): the update to refuse, from 1
  HighsInt refuse_update = 0;
};

struct HighsLuDiagnostics {
  HighsInt num_factorizations = 0;
  HighsInt num_refactorizations = 0;
  HighsInt num_updates = 0;
  HighsInt num_repivots = 0;
  HighsInt fill_nnz = 0;
  double last_growth = -1.0;
  double max_growth = -1.0;
  double last_pivot_ratio = -1.0;
  double last_condest = -1.0;
  double analyze_seconds = 0.0;
  double factor_seconds = 0.0;
  double refactor_seconds = 0.0;
  double ftran_seconds = 0.0;
  double btran_seconds = 0.0;
  double update_seconds = 0.0;
  // HVector solves / updates whose storage was longer than the basis
  // (solved through a copy of the basis dimension), and those refused
  HighsInt num_fitted_solves = 0;
  HighsInt num_refused_solves = 0;
  // gtlu_verify_solves: solves checked, and those that failed the check
  HighsInt num_verified_solves = 0;
  HighsInt num_verify_failures = 0;
};

class HighsOptions;

bool isHighsLuBackendCompiled(HighsLuBackendType backend);
const char* highsLuBackendName(HighsLuBackendType backend);
const char* highsGtluOrderingName(HighsGtluOrdering ordering);
bool parseHighsGtluOrdering(const std::string& name, HighsGtluOrdering& ordering);

// Resolves the simplex/crossover LU configuration from HighsOptions and the
// HIGHS_SIMPLEX_LU_BACKEND / HIGHS_GTLU_* environment overrides. Returns false
// and sets error_message if a requested value is invalid or gtlu is requested
// in a binary built without HIGHS_WITH_GTLU.
bool resolveHighsLuConfig(const HighsOptions& options, bool for_crossover,
                          HighsLuConfig& config, std::string& error_message);

std::string describeHighsLuBackend(const HighsLuConfig& config);

// Version of the gtopt-lu library that is linked in; empty without it
std::string highsGtluVersion();

class HighsLuBackend {
 public:
  virtual ~HighsLuBackend() = default;

  virtual HighsLuBackendType type() const = 0;
  virtual const char* name() const = 0;

  virtual void setup(const HighsInt num_col, const HighsInt num_row,
                     const HighsInt num_basic, const HighsInt* a_start,
                     const HighsInt* a_index, const double* a_value,
                     HighsInt* basic_index, const double pivot_threshold,
                     const double pivot_tolerance,
                     const HighsLogOptions* log_options,
                     const bool use_original_logic = true,
                     const HighsInt update_method = kUpdateMethodFt) = 0;
  virtual void setupMatrix(const HighsInt* a_start, const HighsInt* a_index,
                           const double* a_value) = 0;
  virtual void setBasicIndex(HighsInt* basic_index) = 0;

  virtual HighsInt build(
      HighsTimerClock* factor_timer_clock_pointer = nullptr) = 0;
  virtual void ftran(
      HVector& rhs, const double expected_density,
      HighsTimerClock* factor_timer_clock_pointer = nullptr) const = 0;
  virtual void btran(
      HVector& rhs, const double expected_density,
      HighsTimerClock* factor_timer_clock_pointer = nullptr) const = 0;
  virtual void ftran(std::vector<double>& rhs) = 0;
  virtual void btran(std::vector<double>& rhs) = 0;
  virtual void update(HVector* aq, HVector* ep, HighsInt* iRow,
                      HighsInt* hint) = 0;
  // Update when HSimplexNla solves in the unscaled space of a scaled
  // factor (scale_ set): aq has been through transformForUpdate, so
  // aq->array[*iRow] is the pivot in the factor's space of the entering
  // column, which is entering_scale times the column of the last
  // entering FTRAN.  Default: no update, rebuild.
  virtual void updateScaled(HVector* aq, HVector* ep, HighsInt* iRow,
                            HighsInt* hint, const double entering_scale);

  // Dense in-place solves in the caller's original (unpermuted) coordinates,
  // used by the standalone LU C API on a square CSC matrix.
  virtual HighsInt solveOriginal(bool transpose, double* x) = 0;
  virtual double condest() = 0;

  virtual bool setPivotThreshold(const double new_pivot_threshold) = 0;
  virtual void setTimeLimit(const double time_limit) = 0;
  virtual void addCols(const HighsInt num_new_col) = 0;
  virtual void deleteNonbasicCols(const HighsInt num_deleted_col) = 0;
  virtual void addRows(const HighsSparseMatrix* ar_matrix) = 0;

  virtual InvertibleRepresentation getInvert() const = 0;
  // Restores a factor saved by getInvert() for the basis that HEkk has
  // already restored in basic_index (HEkk::getIterate).  The backend
  // must not change basic_index.  Returns false when it holds no factor
  // of that basis afterwards (stale or inconsistent representation,
  // singular B): HEkk then refactors from the basis.
  virtual bool setInvert(const InvertibleRepresentation& invert) = 0;

  virtual HighsInt rankDeficiency() const = 0;
  virtual const std::vector<HighsInt>& rowWithNoPivot() const = 0;
  virtual const std::vector<HighsInt>& varWithNoPivot() const = 0;
  virtual double buildSyntheticTick() const = 0;
  virtual RefactorInfo& refactorInfo() = 0;
  virtual const RefactorInfo& refactorInfo() const = 0;
  virtual HighsInt numRow() const = 0;
  virtual HighsInt invertNumEl() const = 0;
  virtual HighsInt basisMatrixNumEl() const = 0;
  virtual HighsInt kernelDim() const = 0;
  virtual HighsInt kernelNumEl() const = 0;
  virtual const HighsInt* getAstart() const = 0;
  virtual const HighsInt* getAindex() const = 0;
  virtual const double* getAvalue() const = 0;
  virtual const HighsLuDiagnostics& diagnostics() const = 0;
  // Debug cross-checks only: the scaling HSimplexNla applies around the
  // next solves (null when the matrix is in the factor's space)
  virtual void setSolveScale(const HighsScale* /*scale*/) const {}
};

// Wraps HiGHS's native HFactor without altering its behaviour.
class HighsNativeLuBackend : public HighsLuBackend {
 public:
  HighsNativeLuBackend() = default;
  explicit HighsNativeLuBackend(HFactor* external_factor);

  HighsLuBackendType type() const override {
    return HighsLuBackendType::kHighs;
  }
  const char* name() const override { return "highs (HFactor)"; }

  void setup(const HighsInt num_col, const HighsInt num_row,
             const HighsInt num_basic, const HighsInt* a_start,
             const HighsInt* a_index, const double* a_value,
             HighsInt* basic_index, const double pivot_threshold,
             const double pivot_tolerance, const HighsLogOptions* log_options,
             const bool use_original_logic = true,
             const HighsInt update_method = kUpdateMethodFt) override;
  void setupMatrix(const HighsInt* a_start, const HighsInt* a_index,
                   const double* a_value) override;
  void setBasicIndex(HighsInt* basic_index) override;

  HighsInt build(
      HighsTimerClock* factor_timer_clock_pointer = nullptr) override;
  void ftran(HVector& rhs, const double expected_density,
             HighsTimerClock* factor_timer_clock_pointer = nullptr)
      const override;
  void btran(HVector& rhs, const double expected_density,
             HighsTimerClock* factor_timer_clock_pointer = nullptr)
      const override;
  void ftran(std::vector<double>& rhs) override;
  void btran(std::vector<double>& rhs) override;
  void update(HVector* aq, HVector* ep, HighsInt* iRow, HighsInt* hint) override;

  HighsInt solveOriginal(bool transpose, double* x) override;
  double condest() override;

  bool setPivotThreshold(const double new_pivot_threshold) override;
  void setTimeLimit(const double time_limit) override;
  void addCols(const HighsInt num_new_col) override;
  void deleteNonbasicCols(const HighsInt num_deleted_col) override;
  void addRows(const HighsSparseMatrix* ar_matrix) override;

  InvertibleRepresentation getInvert() const override;
  bool setInvert(const InvertibleRepresentation& invert) override;

  HighsInt rankDeficiency() const override;
  const std::vector<HighsInt>& rowWithNoPivot() const override;
  const std::vector<HighsInt>& varWithNoPivot() const override;
  double buildSyntheticTick() const override;
  RefactorInfo& refactorInfo() override;
  const RefactorInfo& refactorInfo() const override;
  HighsInt numRow() const override;
  HighsInt invertNumEl() const override;
  HighsInt basisMatrixNumEl() const override;
  HighsInt kernelDim() const override;
  HighsInt kernelNumEl() const override;
  const HighsInt* getAstart() const override;
  const HighsInt* getAindex() const override;
  const double* getAvalue() const override;
  const HighsLuDiagnostics& diagnostics() const override;

  HFactor& factor() { return *factor_; }
  const HFactor& factor() const { return *factor_; }

 private:
  HFactor owned_factor_;
  HFactor* factor_ = &owned_factor_;
  HighsLuDiagnostics diagnostics_;
};

// Implemented in HighsGtluBackend.cpp / HighsGtluBasisBackend.cpp. Throws
// std::runtime_error if HiGHS was not built with HIGHS_WITH_GTLU.
std::unique_ptr<HighsLuBackend> createHighsGtluBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options = nullptr);

std::unique_ptr<HighsLuBackend> createHighsGtluBasisBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options = nullptr);

std::unique_ptr<HighsLuBackend> createHighsLuBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options = nullptr);

#endif  // SIMPLEX_HIGHS_LUBACKEND_H_
