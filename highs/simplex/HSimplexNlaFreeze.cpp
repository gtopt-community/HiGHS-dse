/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HSimplexNlaFreeze.cpp
 *
 * @brief Interface to HFactor allowing non-HFactor updates, NLA-only
 * scaling and shifting of NLA analysis below simplex level.
 */
#include <stdio.h>

#include "simplex/HSimplexNla.h"

void SimplexIterate::clear() {
  this->valid_ = false;
  this->basis_.clear();
  this->invert_.clear();
  this->dual_edge_weight_.clear();
}

void HSimplexNla::putInvert() {
  simplex_iterate_.valid_ = true;
  simplex_iterate_.native_invert_ = !lu_backend_;
  if (luNeedsFactorization()) {
    // The factor may not be of the current basis, so don't save it
    simplex_iterate_.invert_.clear();
    return;
  }
  simplex_iterate_.invert_ =
      lu_backend_ ? lu_backend_->getInvert() : factor_.getInvert();
}
bool HSimplexNla::getInvert() {
  // The LU in use may have changed since putInvert()
  if (simplex_iterate_.native_invert_ != !lu_backend_) return false;
  if (lu_backend_) {
    if (!lu_backend_->setInvert(simplex_iterate_.invert_)) return false;
    lu_factorization_reason_ = kRebuildReasonNo;
    return true;
  }
  factor_.setInvert(simplex_iterate_.invert_);
  return true;
}
