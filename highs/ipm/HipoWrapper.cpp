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
#include "ipm/IpxSolution.h"
#include "ipm/hipo/ipm/Solver.h"

namespace hipo_engine = hipo;

// Whether crossover started from HiPO's final point without IPX iterations,
// and that point
static void getHipoCrossoverShortcut(const hipo_engine::Solver& hipo,
                                     HipoCrossoverShortcut& shortcut) {
  shortcut.optimal_solution = hipo.solutionBeforeRetry();
  shortcut.used = hipo.getInfo().crossover_shortcut;
  if (shortcut.used) {
    std::swap(shortcut.optimal_solution, shortcut.point_solution);
    hipo.getHipoPoint(shortcut.x, shortcut.xl, shortcut.xu, shortcut.slack,
                      shortcut.y, shortcut.zl, shortcut.zu);
  }
}

#include "ipm/HipoWrapper.inc.h"

HighsStatus solveHipoAdaptive(const HighsOptions& options, HighsTimer& timer,
                              const HighsLp& lp, const HighsHessian& Q,
                              HighsBasis& highs_basis,
                              HighsSolution& highs_solution,
                              HighsModelStatus& model_status,
                              HighsInfo& highs_info, HighsCallback& callback,
                              HipoCrossoverShortcut* crossover_shortcut) {
  return solveHipoWithEngine(options, timer, lp, Q, highs_basis, highs_solution,
                             model_status, highs_info, callback,
                             crossover_shortcut);
}
