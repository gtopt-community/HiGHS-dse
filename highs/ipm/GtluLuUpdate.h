/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/GtluLuUpdate.h
 * @brief IPX LuUpdate adapter over HighsGtluBackend for crossover
 */
#ifndef IPM_GTLU_LU_UPDATE_H_
#define IPM_GTLU_LU_UPDATE_H_

#include <memory>
#include <vector>

#include "ipm/ipx/control.h"
#include "ipm/ipx/lu_update.h"
#include "simplex/HighsLuBackend.h"

namespace ipx {

class GtluLuUpdate : public LuUpdate {
 public:
  GtluLuUpdate(const Control& control, Int dim);
  ~GtluLuUpdate() override = default;

  const HighsLuDiagnostics& diagnostics() const {
    return backend_->diagnostics();
  }

 private:
  Int _Factorize(const Int* Bbegin, const Int* Bend, const Int* Bi,
                 const double* Bx, bool strict_abs_pivottol) override;
  void _GetFactors(SparseMatrix* L, SparseMatrix* U, Int* rowperm,
                   Int* colperm, std::vector<Int>* dependent_cols) override;
  void _SolveDense(const Vector& rhs, Vector& lhs, char trans) override;
  void _FtranForUpdate(Int nz, const Int* bi, const double* bx) override;
  void _FtranForUpdate(Int nz, const Int* bi, const double* bx,
                       IndexedVector& lhs) override;
  void _BtranForUpdate(Int p) override;
  void _BtranForUpdate(Int p, IndexedVector& lhs) override;
  Int _Update(double pivot) override;
  bool _NeedFreshFactorization() override;
  double _fill_factor() const override;
  double _pivottol() const override;
  void _pivottol(double new_pivottol) override;
  void _timeStart(double new_time_start) override;
  void _timeLimit(double new_time_limit) override;

  const Control& control_;
  const Int dim_;
  HighsLuConfig config_;
  // gtlu (gtlu::Numeric) or gtlu_basis (gtlu::BasisLu), as configured
  std::unique_ptr<HighsLuBackend> backend_;
  std::vector<HighsInt> begin_;
  std::vector<HighsInt> rowidx_;
  std::vector<double> values_;
  std::vector<HighsInt> basic_index_;
  std::vector<double> work_;
  HVector ftran_vec_;
  HVector btran_vec_;
  double pivottol_ = 0.1;
  double fill_factor_ = 0.0;
  double time_start_ = 0.0;
  double time_limit_ = 0.0;
  bool need_fresh_ = false;
  bool have_ftran_ = false;
  Int pending_pivot_row_ = -1;
};

}  // namespace ipx

#endif  // IPM_GTLU_LU_UPDATE_H_
