/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HighsGtluBasisBackend.h
 * @brief gtopt-lu (gtlu::BasisLu) hypersparse basis LU backend for HiGHS
 */
#ifndef SIMPLEX_HIGHS_GTLUBASISBACKEND_H_
#define SIMPLEX_HIGHS_GTLUBASISBACKEND_H_

#include <memory>

#include "simplex/HighsLuBackend.h"

class HighsGtluBasisBackend : public HighsLuBackend {
 public:
  explicit HighsGtluBasisBackend(const HighsLuConfig& config,
                                 const HighsLogOptions* log_options = nullptr);
  ~HighsGtluBasisBackend() override;

  HighsGtluBasisBackend(const HighsGtluBasisBackend&) = delete;
  HighsGtluBasisBackend& operator=(const HighsGtluBasisBackend&) = delete;

  HighsLuBackendType type() const override {
    return HighsLuBackendType::kGtluBasis;
  }
  const char* name() const override { return "gtlu_basis 0.2.0"; }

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
  void update(HVector* aq, HVector* ep, HighsInt* iRow,
              HighsInt* hint) override;
  void updateScaled(HVector* aq, HVector* ep, HighsInt* iRow, HighsInt* hint,
                    double entering_scale) override;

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
  void setSolveScale(const HighsScale* scale) const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // SIMPLEX_HIGHS_GTLUBASISBACKEND_H_
