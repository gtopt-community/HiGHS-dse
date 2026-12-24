/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HSimplexNla.h
 *
 * @brief Interface to HFactor allowing non-HFactor updates, NLA-only
 * scaling and shifting of NLA analysis below simplex level.
 */
#ifndef HSIMPLEXNLA_H_
#define HSIMPLEXNLA_H_

#include "lp_data/HighsDebug.h"
#include "simplex/HighsLuBackend.h"
#include "simplex/HighsSimplexAnalysis.h"
#include "simplex/SimplexStruct.h"
#include "util/HFactor.h"

const HighsInt kReportItemLimit = 25;
const double kDensityForIndexing = 0.4;

struct ProductFormUpdate {
  bool valid_ = false;
  HighsInt num_row_;
  HighsInt update_count_;
  vector<HighsInt> pivot_index_;
  vector<double> pivot_value_;
  vector<HighsInt> start_;
  vector<HighsInt> index_;
  vector<double> value_;
  void clear();
  void setup(const HighsInt num_row, const double expected_density);
  HighsInt update(HVector* aq, HighsInt* iRow);
  void btran(HVector& rhs) const;
  void ftran(HVector& rhs) const;
};

struct SimplexIterate {
  bool valid_ = false;
  // Whether invert_ is of HFactor, rather than of another LU backend
  bool native_invert_ = true;
  SimplexBasis basis_;
  InvertibleRepresentation invert_;
  std::vector<double> dual_edge_weight_;
  void clear();
};

class HSimplexNla {
 private:
  void setup(const HighsLp* lp, HighsInt* basic_index,
             const HighsOptions* options, HighsTimer* timer,
             HighsSimplexAnalysis* analysis,
             const HighsSparseMatrix* factor_a_matrix,
             const double factor_pivot_threshold);

  void setLpAndScalePointers(const HighsLp* lp);
  void setupLuBackend();
  void setBasicIndexPointers(HighsInt* basic_index);
  bool usingExternalBackend() const { return lu_backend_ != nullptr; }
  void setupNativeLu(const HighsSparseMatrix* factor_a_matrix,
                     const double factor_pivot_threshold);
  // Continue with HFactor, whatever the options say, until allowLuBackend()
  void useNativeLu(const HighsSparseMatrix* factor_a_matrix,
                   const double factor_pivot_threshold);
  // The next setPointers() or setup() uses the LU backend of the options again
  void allowLuBackend(const bool allow = true) { native_lu_only_ = !allow; }
  bool nativeLuOnly() const { return native_lu_only_; }
  // The LU backend refused an update, or asked for a new factorization, and
  // there hasn't been one since. The factor may be of an earlier basis
  bool luNeedsFactorization() const {
    return lu_backend_ && lu_factorization_reason_ != kRebuildReasonNo;
  }
  // kRebuildReasonPossiblySingularBasis if the update was refused
  HighsInt luFactorizationReason() const { return lu_factorization_reason_; }
  const HighsLuDiagnostics& luDiagnostics() const {
    return lu_backend_->diagnostics();
  }
  const char* luBackendName() const {
    return lu_backend_ ? lu_backend_->name() : "highs (HFactor)";
  }
  bool consumeBackendChanged() {
    const bool changed = backend_changed_;
    backend_changed_ = false;
    return changed;
  }
  HighsInt factorNumRow() const {
    return lu_backend_ ? lu_backend_->numRow() : factor_.num_row;
  }
  HighsInt factorRankDeficiency() const {
    return lu_backend_ ? lu_backend_->rankDeficiency() : factor_.rank_deficiency;
  }
  const std::vector<HighsInt>& factorRowWithNoPivot() const {
    return lu_backend_ ? lu_backend_->rowWithNoPivot()
                       : factor_.row_with_no_pivot;
  }
  const std::vector<HighsInt>& factorVarWithNoPivot() const {
    return lu_backend_ ? lu_backend_->varWithNoPivot()
                       : factor_.var_with_no_pivot;
  }
  HighsInt factorInvertNumEl() const {
    return lu_backend_ ? lu_backend_->invertNumEl() : factor_.invert_num_el;
  }
  HighsInt factorBasisMatrixNumEl() const {
    return lu_backend_ ? lu_backend_->basisMatrixNumEl()
                       : factor_.basis_matrix_num_el;
  }
  HighsInt factorKernelDim() const {
    return lu_backend_ ? lu_backend_->kernelDim() : factor_.kernel_dim;
  }
  HighsInt factorKernelNumEl() const {
    return lu_backend_ ? lu_backend_->kernelNumEl() : factor_.kernel_num_el;
  }
  void setFactorRefactorInfo(const RefactorInfo& info) {
    if (lu_backend_) {
      lu_backend_->refactorInfo() = info;
      lu_backend_->refactorInfo().use = true;
    } else {
      factor_.refactor_info_ = info;
      factor_.refactor_info_.use = true;
    }
  }
  void setPointers(const HighsLp* for_lp,
                   const HighsSparseMatrix* factor_a_matrix = NULL,
                   HighsInt* basic_index = NULL,
                   const HighsOptions* options = NULL, HighsTimer* timer = NULL,
                   HighsSimplexAnalysis* analysis = NULL);
  void clear();
  HighsInt invert();
  void btran(HVector& rhs, const double expected_density,
             HighsTimerClock* factor_timer_clock_pointer = NULL) const;
  void ftran(HVector& rhs, const double expected_density,
             HighsTimerClock* factor_timer_clock_pointer = NULL) const;
  const HighsScale* solveScaleOfBackend() const;
  void btranInScaledSpace(
      HVector& rhs, const double expected_density,
      HighsTimerClock* factor_timer_clock_pointer = NULL) const;
  void ftranInScaledSpace(
      HVector& rhs, const double expected_density,
      HighsTimerClock* factor_timer_clock_pointer = NULL) const;
  void update(HVector* aq, HVector* ep, HighsInt* iRow, HighsInt* hint);

  void putInvert();
  bool getInvert();

  void transformForUpdate(HVector* column, HVector* row_ep,
                          const HighsInt variable_in, const HighsInt row_out);
  double variableScaleFactor(const HighsInt iVar) const;
  double basicColScaleFactor(const HighsInt iCol) const;
  double pivotInScaledSpace(const HVector* aq, const HighsInt variable_in,
                            const HighsInt row_out) const;
  void setPivotThreshold(const double new_pivot_threshold);

  void passLpPointer(const HighsLp* lp);
  void passScalePointer(const HighsScale* scale);
  void applyBasisMatrixColScale(HVector& rhs) const;
  void applyBasisMatrixRowScale(HVector& rhs) const;
  void unapplyBasisMatrixRowScale(HVector& rhs) const;
  double rowEp2NormInScaledSpace(const HighsInt iRow,
                                 const HVector& row_ep) const;
  void addCols(const HighsLp* updated_lp);
  void addRows(const HighsLp* updated_lp, HighsInt* basic_index,
               const HighsSparseMatrix* scaled_ar_matrix);
  bool sparseLoopStyle(const HighsInt count, const HighsInt dim,
                       HighsInt& to_entry) const;
  void reportVector(const std::string& message, const HighsInt num_index,
                    const vector<double>& vector_value,
                    const vector<HighsInt>& vector_index,
                    const bool force) const;
  void reportArray(const std::string& message, const HVector* vector,
                   const bool force = false) const;
  void reportArray(const std::string& message, const HighsInt offset,
                   const HVector* vector, const bool force = false) const;
  void reportArraySparse(const std::string& message, const HVector* vector,
                         const bool force = false) const;
  void reportArraySparse(const std::string& message, const HighsInt offset,
                         const HVector* vector, const bool force = false) const;
  void reportPackValue(const std::string& message, const HVector* vector,
                       const bool force = false) const;
  // Debug methods
  HighsDebugStatus debugCheckData(const std::string& message = "") const;
  HighsDebugStatus debugCheckInvert(const std::string& message,
                                    const HighsInt alt_debug_level = -1) const;
  double debugInvertResidualError(const bool transposed,
                                  const HVector& solution,
                                  HVector& residual) const;
  HighsDebugStatus debugReportInvertSolutionError(const bool transposed,
                                                  const HVector& true_solution,
                                                  const HVector& solution,
                                                  HVector& residual,
                                                  const bool force) const;
  HighsDebugStatus debugReportInvertSolutionError(
      const std::string& source, const bool transposed,
      const double solve_error_norm, const double residual_error_norm,
      const bool force) const;

  // References:
  //
  // Pointers:

  // Class data members
  const HighsLp* lp_;
  const HighsScale* scale_;
  HighsInt* basic_index_;
  const HighsOptions* options_;
  HighsTimer* timer_;
  HighsSimplexAnalysis* analysis_;

  HFactor factor_;
  std::unique_ptr<HighsLuBackend> lu_backend_;
  bool backend_changed_ = false;
  bool native_lu_only_ = false;
  HighsInt lu_factorization_reason_ = kRebuildReasonNo;
  // For tests: refuse this update of the LU backend, counted from 1
  HighsInt lu_refuse_update_ = 0;
  HighsInt lu_num_update_ = 0;

  bool report_;
  double build_synthetic_tick_;
  // Scale factor of the entering variable of the last transformForUpdate
  double update_entering_scale_ = 1.0;

  ProductFormUpdate update_;

  // Simplex iterate data
  SimplexIterate simplex_iterate_;

  friend class HEkk;
  friend class HEkkPrimal;
  friend class HEkkDual;
};

#endif /* HSIMPLEXNLA_H_ */
