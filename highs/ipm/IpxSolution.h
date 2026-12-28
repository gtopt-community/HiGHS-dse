/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/IpxSolution.h
 * @brief
 */
#ifndef IPM_IPX_SOLUTION_H_
#define IPM_IPX_SOLUTION_H_

#include <stdint.h>

#include <vector>

#include "lp_data/HStruct.h"
#include "util/HighsType.h"
typedef HighsInt ipxint;

struct IpxSolution {
  ipxint num_col;
  ipxint num_row;
  std::vector<double> ipx_col_value;
  std::vector<double> ipx_row_value;
  std::vector<double> ipx_col_dual;
  std::vector<double> ipx_row_dual;
  std::vector<ipxint> ipx_col_status;
  std::vector<ipxint> ipx_row_status;
};

// Crossover from HiPO's final point without IPX iterations: whether HiPO did
// it, and then the point, in the form of ipx::LpSolver::LoadIPMStartingPoint.
// If the simplex clean-up fails, IPX continues from the point, so HiPO doesn't
// run again
struct HipoCrossoverShortcut {
  bool used = false;
  std::vector<double> x, xl, xu, slack, y, zl, zu;
  // HiPO's optimal solution, without a basis, if IPX gave no basis and
  // crossover was tried again: the result if there is no better one
  HighsSolution optimal_solution;
  // HiPO's optimal solution if the shortcut was used: it becomes
  // optimal_solution if the clean-up fails and IPX continues from the point
  HighsSolution point_solution;
  void clear() { *this = HipoCrossoverShortcut(); }
};

#endif
