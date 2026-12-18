/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/GtluLuUpdate.cpp
 * @brief IPX LuUpdate adapter over HighsGtluBackend for crossover
 */
#include "ipm/GtluLuUpdate.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "ipm/ipx/ipx_status.h"
#include "simplex/SimplexConst.h"

namespace ipx {

namespace {
// Hands a solve result to IPX with its sparsity pattern, so crossover's
// pushes iterate over the nonzeros only (an invalidated pattern makes
// every push O(dim)).
void copyToIndexed(const HVector& v, IndexedVector& lhs) {
  lhs.set_to_zero();
  if (v.count < 0) {
    for (Int i = 0; i < v.size; i++) lhs[i] = v.array[i];
    lhs.InvalidatePattern();
    return;
  }
  Int* pattern = lhs.pattern();
  for (HighsInt k = 0; k < v.count; k++) {
    const HighsInt i = v.index[k];
    lhs[i] = v.array[i];
    pattern[k] = i;
  }
  lhs.set_nnz(v.count);
}
}  // namespace

GtluLuUpdate::GtluLuUpdate(const Control& control, const Int dim)
    : control_(control),
      dim_(dim),
      config_(control.lu_config()),
      backend_(createHighsLuBackend(
          config_.backend == HighsLuBackendType::kHighs
              ? [&] {
                  HighsLuConfig c = config_;
                  c.backend = HighsLuBackendType::kGtlu;
                  return c;
                }()
              : config_,
          control.parameters().log_options)) {
  basic_index_.resize(dim_);
  std::iota(basic_index_.begin(), basic_index_.end(), HighsInt{0});
  work_.resize(dim_);
  ftran_vec_.setup(dim_);
  btran_vec_.setup(dim_);
}

Int GtluLuUpdate::_Factorize(const Int* Bbegin, const Int* Bend, const Int* Bi,
                             const double* Bx, const bool strict_abs_pivottol) {
  (void)strict_abs_pivottol;
  need_fresh_ = false;
  have_ftran_ = false;
  // IPX passes 4-array notation (Bbegin[j], Bend[j]) indexing into the full
  // model matrix [A | I], so gather the basis columns into a compact CSC.
  begin_.assign(dim_ + 1, 0);
  rowidx_.clear();
  values_.clear();
  for (Int j = 0; j < dim_; j++) {
    for (Int k = Bbegin[j]; k < Bend[j]; k++) {
      rowidx_.push_back(Bi[k]);
      values_.push_back(Bx[k]);
    }
    begin_[j + 1] = static_cast<HighsInt>(rowidx_.size());
  }
  const Int nnz = static_cast<Int>(rowidx_.size());
  std::iota(basic_index_.begin(), basic_index_.end(), HighsInt{0});

  HighsLuConfig cfg = config_;
  if (pivottol_ > cfg.threshold_u) cfg.threshold_u = pivottol_;
  backend_->setup(dim_, dim_, dim_, begin_.data(), rowidx_.data(),
                  values_.data(), basic_index_.data(), cfg.threshold_u, 1e-10,
                  control_.parameters().log_options);
  const HighsInt deficiency = backend_->build();
  if (deficiency < 0)
    throw std::runtime_error("gtlu crossover factorization failed");
  fill_factor_ =
      nnz > 0 ? static_cast<double>(backend_->invertNumEl()) / nnz : 1.0;
  return deficiency > 0 ? 2 : 0;
}

void GtluLuUpdate::_GetFactors(SparseMatrix*, SparseMatrix*, Int*, Int*,
                               std::vector<Int>*) {
  throw std::logic_error(
      "gtlu crossover LU does not export L/U factors (IPM KKT uses BasicLu)");
}

void GtluLuUpdate::_SolveDense(const Vector& rhs, Vector& lhs, const char trans) {
  for (Int i = 0; i < dim_; i++) work_[i] = rhs[i];
  const bool transpose = (trans == 't' || trans == 'T');
  if (transpose) {
    backend_->btran(work_);
  } else {
    backend_->ftran(work_);
  }
  for (Int i = 0; i < dim_; i++) lhs[i] = work_[i];
}

void GtluLuUpdate::_FtranForUpdate(const Int nz, const Int* bi,
                                   const double* bx) {
  ftran_vec_.clear();
  for (Int k = 0; k < nz; k++) {
    ftran_vec_.array[bi[k]] = bx[k];
    ftran_vec_.index[ftran_vec_.count++] = bi[k];
  }
  // the entering column: gtlu_basis keeps its Forrest-Tomlin spike
  ftran_vec_.packFlag = true;
  backend_->ftran(ftran_vec_, 0.0, nullptr);
  have_ftran_ = true;
}

void GtluLuUpdate::_FtranForUpdate(const Int nz, const Int* bi,
                                   const double* bx, IndexedVector& lhs) {
  _FtranForUpdate(nz, bi, bx);
  copyToIndexed(ftran_vec_, lhs);
}

void GtluLuUpdate::_BtranForUpdate(const Int p) {
  pending_pivot_row_ = p;
  btran_vec_.clear();
  btran_vec_.array[p] = 1.0;
  btran_vec_.index[btran_vec_.count++] = p;
  backend_->btran(btran_vec_, 0.0, nullptr);
}

void GtluLuUpdate::_BtranForUpdate(const Int p, IndexedVector& lhs) {
  _BtranForUpdate(p);
  copyToIndexed(btran_vec_, lhs);
}

Int GtluLuUpdate::_Update(const double pivot) {
  if (!have_ftran_ || pending_pivot_row_ < 0 || !std::isfinite(pivot) ||
      pivot == 0.0) {
    return -1;
  }
  HighsInt hint = kRebuildReasonNo;
  HighsInt irow = pending_pivot_row_;
  backend_->update(&ftran_vec_, &btran_vec_, &irow, &hint);
  have_ftran_ = false;
  pending_pivot_row_ = -1;
  if (hint == kRebuildReasonPossiblySingularBasis) return -1;
  if (hint != kRebuildReasonNo) need_fresh_ = true;
  return 0;
}

bool GtluLuUpdate::_NeedFreshFactorization() { return need_fresh_; }

double GtluLuUpdate::_fill_factor() const { return fill_factor_; }

double GtluLuUpdate::_pivottol() const { return pivottol_; }

void GtluLuUpdate::_pivottol(const double new_pivottol) {
  pivottol_ = new_pivottol;
}

void GtluLuUpdate::_timeStart(const double new_time_start) {
  time_start_ = new_time_start;
}

void GtluLuUpdate::_timeLimit(const double new_time_limit) {
  time_limit_ = new_time_limit;
  backend_->setTimeLimit(new_time_limit);
}

}  // namespace ipx
