/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#ifndef HIGHS_PRIMAL_HEURISTICS_H_
#define HIGHS_PRIMAL_HEURISTICS_H_

#include <set>
#include <vector>

#include "lp_data/HConst.h"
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

  // State of groupSearch, for one presolved model
  struct GroupSearch {
    // Groups of integer columns: the columns of group g are
    // cols[start[g]], ..., cols[start[g + 1] - 1]
    std::vector<HighsInt> start, cols;
    // Number of sub-MIPs, for this incumbent, in which a group was free
    std::vector<HighsInt> tried;
    // Per rule: the score of each group, the sub-MIPs and their reward
    static constexpr HighsInt kNumRule = 2;
    std::vector<double> score[kNumRule];
    HighsInt num_submip[kNumRule] = {};
    double reward[kNumRule] = {};
    // Hashes of the sets of groups already solved for this incumbent
    std::set<uint64_t> done;
    // Number of free integer columns in the next sub-MIP
    double size = 0;
    // Objective of the incumbent of the scores
    double scored_objective = kHighsInf;
    int64_t lp_iterations = 0;
  };
  GroupSearch group_search;

  bool subMipShouldRetry(HighsMipWorker& worker, const HighsSearch& heur,
                         double fixingrate, double& maxfixingrate,
                         HighsInt& targetdepth);

  // Groups of integer columns connected by rows with few nonzeros
  void setupGroups();

  // Reduced costs of the LP with the integer columns fixed to the incumbent,
  // and the scores of the groups. Returns false if that LP is not solved
  bool scoreGroups(HighsMipWorker& worker);

 public:
  // How a sub-MIP of groupSearch ended
  struct SubMipResult {
    HighsModelStatus status = HighsModelStatus::kNotset;
    int64_t lp_iterations = 0;
  };

  HighsPrimalHeuristics(HighsMipSolver& mipsolver);

  void setupIntCols();

  bool solveSubMip(HighsMipWorker& worker, const HighsLp& lp,
                   const HighsBasis& basis, double fixingRate,
                   std::vector<double> colLower, std::vector<double> colUpper,
                   HighsInt maxleaves, HighsInt maxnodes, HighsInt stallnodes,
                   int64_t max_lp_iterations = 0,
                   const std::vector<double>* start = nullptr,
                   SubMipResult* group_result = nullptr);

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
  // return whether it is feasible. The reduced costs, if asked for, are those
  // of an optimal solution, or empty
  bool solveFixedLp(HighsMipWorker& worker, const HighsDomain& domain,
                    const int solution_source,
                    std::vector<double>* reduced_costs = nullptr);

  // Large neighbourhood search around an incumbent with a small gap. The
  // integer columns connected by short rows form groups, and whole groups are
  // freed. The reduced costs of the LP with the integer columns fixed choose
  // the groups. The size adapts to the last sub-MIP, and the choice between
  // the scores to their gains. All limits are deterministic
  void groupSearch(HighsMipWorker& worker);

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
