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
#ifdef HIGHS_GTLU_FACTOR
#include "simplex/HSimplexNlaGtlu.h"
#endif

void SimplexIterate::clear() {
  this->valid_ = false;
  this->basis_.clear();
  this->invert_.clear();
  this->dual_edge_weight_.clear();
}

void HSimplexNla::putInvert() {
  simplex_iterate_.valid_ = true;
#ifdef HIGHS_GTLU_FACTOR
  if (gtlu_) {
    gtlu_->putInvert();
    return;
  }
#endif
  simplex_iterate_.invert_ = factor_.getInvert();
}
void HSimplexNla::getInvert() {
#ifdef HIGHS_GTLU_FACTOR
  if (gtlu_ && gtlu_->getInvert()) return;
#endif
  factor_.setInvert(simplex_iterate_.invert_);
}
