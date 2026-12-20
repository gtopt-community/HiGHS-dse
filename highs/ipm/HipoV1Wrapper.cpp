/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/HipoV1Wrapper.cpp
 * @brief
 */
#include "ipm/hipo_v1/ipm/Solver.h"

namespace hipo_engine = hipo_v1;

#include "ipm/HipoWrapper.inc.h"

HighsStatus solveHipoV1(const HighsOptions& options, HighsTimer& timer,
                        const HighsLp& lp, const HighsHessian& Q,
                        HighsBasis& highs_basis, HighsSolution& highs_solution,
                        HighsModelStatus& model_status, HighsInfo& highs_info,
                        HighsCallback& callback) {
  return solveHipoWithEngine(options, timer, lp, Q, highs_basis, highs_solution,
                             model_status, highs_info, callback);
}
