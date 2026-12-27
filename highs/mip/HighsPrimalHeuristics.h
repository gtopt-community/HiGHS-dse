/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_PRIMAL_HEURISTICS_H_
#define HIGHS_PRIMAL_HEURISTICS_H_

#include <vector>

#include "lp_data/HStruct.h"
#include "lp_data/HighsLp.h"
#include "util/HighsRandom.h"

class HighsDomain;
class HighsMipSolver;
class HighsMipWorker;
class HighsLpRelaxation;
class HighsSearch;

class HighsPrimalHeuristics {
 private:
  const HighsMipSolver& mipsolver;
  std::vector<HighsInt> intcols;
  double successObservations;
  HighsInt numSuccessObservations;
  double infeasObservations;
  HighsInt numInfeasObservations;

  HighsRandom randgen;

  bool subMipShouldRetry(HighsMipWorker& worker, const HighsSearch& heur,
                         double fixingrate, double& maxfixingrate,
                         HighsInt& targetdepth);

 public:
  HighsPrimalHeuristics(HighsMipSolver& mipsolver);

  void setupIntCols();

  bool solveSubMip(HighsMipWorker& worker, const HighsLp& lp,
                   const HighsBasis& basis, double fixingRate,
                   std::vector<double> colLower, std::vector<double> colUpper,
                   HighsInt maxleaves, HighsInt maxnodes, HighsInt stallnodes,
                   int64_t max_lp_iterations = 0,
                   const std::vector<double>* start = nullptr);

  double determineTargetFixingRate(HighsMipWorker& worker);

  void rootReducedCost(HighsMipWorker& worker);

  void RENS(HighsMipWorker& worker, const std::vector<double>& relaxationsol);

  void RINS(HighsMipWorker& worker, const std::vector<double>& relaxationsol);

  // LP diving at the root node, rounding fractional columns up, until the
  // relaxation is integral. Unlike RENS, never fixes the columns that the
  // relaxation has at an integral value, and has no sub-MIP
  void rootDiving(HighsMipWorker& worker);

  // Improve the incumbent at the root node, before the cuts: 1-opt, then
  // sub-MIPs in which the integer columns with the same value in the first LP
  // relaxation and in the incumbent are fixed. All limits are deterministic
  void rootImprovement(HighsMipWorker& worker,
                       const std::vector<double>& relaxationsol);

  // Solve the worker's LP relaxation with the integer columns fixed as in
  // localdom, fix the remaining integer columns in one propagation sweep, to
  // the incumbent value where that LP is fractional, and solve the LP that is
  // left with presolve and the interior point method. Returns whether the
  // incumbent improved
  bool roundAndComplete(HighsMipWorker& worker, HighsDomain& localdom,
                        const int64_t max_lp_iterations);

  // Solve the LP that is left when domain fixes all the integer columns, and
  // return whether it is feasible
  bool solveFixedLp(HighsMipWorker& worker, const HighsDomain& domain,
                    const int solution_source);

  // Move single integer columns of the incumbent as far as its rows allow, in
  // the direction that improves the objective
  bool oneOpt(HighsMipWorker& worker);

  void feasibilityPump(HighsMipWorker& worker);

  void centralRounding(HighsMipWorker& worker);

  void flushStatistics(HighsMipSolver& mipsolver, HighsMipWorker& worker);

  bool tryRoundedPoint(HighsMipWorker& worker, const std::vector<double>& point,
                       const int solution_source);

  bool linesearchRounding(HighsMipWorker& worker,
                          const std::vector<double>& point1,
                          const std::vector<double>& point2,
                          const int solution_source);

  void randomizedRounding(HighsMipWorker& worker,
                          const std::vector<double>& relaxationsol);

  void shifting(HighsMipWorker& worker,
                const std::vector<double>& relaxationsol);

  void ziRound(HighsMipWorker& worker,
               const std::vector<double>& relaxationsol);

  bool addIncumbent(const std::vector<double>& sol, double solobj,
                    const int solution_source, HighsMipWorker& worker);

  bool trySolution(const std::vector<double>& solution,
                   const int solution_source, HighsMipWorker& worker);

  HighsInt getNumSuccessObservations(HighsMipWorker& worker) const;

  HighsInt getNumInfeasObservations(HighsMipWorker& worker) const;

  double getSuccessObservations(HighsMipWorker& worker) const;

  double getInfeasObservations(HighsMipWorker& worker) const;

  HighsInt getHeuristicRandom(const HighsInt sup) {
    return randgen.integer(sup);
  }
};

#endif
