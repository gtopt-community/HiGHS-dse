/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/HipoWrapper.cpp
 * @brief
 */
#include "ipm/hipo/ipm/Solver.h"

namespace hipo_engine = hipo;

// Whether crossover started from HiPO's final point without IPX iterations
static bool hipoCrossoverShortcut(const hipo_engine::Solver& hipo) {
  return hipo.getInfo().crossover_shortcut;
}

#include "ipm/HipoWrapper.inc.h"

HighsStatus solveHipoAdaptive(const HighsOptions& options, HighsTimer& timer,
                              const HighsLp& lp, const HighsHessian& Q,
                              HighsBasis& highs_basis,
                              HighsSolution& highs_solution,
                              HighsModelStatus& model_status,
                              HighsInfo& highs_info, HighsCallback& callback,
                              bool* crossover_shortcut) {
  return solveHipoWithEngine(options, timer, lp, Q, highs_basis, highs_solution,
                             model_status, highs_info, callback,
                             crossover_shortcut);
}
