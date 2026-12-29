/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file PerturbedLp.h
 * @brief Relative perturbation of the matrix and row bounds of an LP
 */
#ifndef CHECK_PERTURBED_LP_H_
#define CHECK_PERTURBED_LP_H_

#include <cmath>
#include <random>

#include "Highs.h"

// The values of std::mt19937 are the same on every platform
inline HighsLp perturbedLp(HighsLp lp, const unsigned seed,
                           const double relative) {
  std::mt19937 generator(seed);
  auto perturb = [&](double& value) {
    value *= 1 + relative * (generator() / 2147483648.0 - 1);
  };
  for (double& value : lp.a_matrix_.value_) perturb(value);
  for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++) {
    const bool equation = lp.row_lower_[iRow] == lp.row_upper_[iRow];
    if (lp.row_lower_[iRow] > -kHighsInf) perturb(lp.row_lower_[iRow]);
    if (equation)
      lp.row_upper_[iRow] = lp.row_lower_[iRow];
    else if (lp.row_upper_[iRow] < kHighsInf)
      perturb(lp.row_upper_[iRow]);
  }
  return lp;
}

#endif
