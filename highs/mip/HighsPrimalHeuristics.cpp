/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "mip/HighsPrimalHeuristics.h"

#include <numeric>
#include <unordered_set>

#include "../extern/pdqsort/pdqsort.h"
#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsLpSolverObject.h"
#include "lp_data/HighsLpUtils.h"
#include "lp_data/HighsModelUtils.h"
#include "lp_data/HighsSolve.h"
#include "mip/HighsCutGeneration.h"
#include "mip/HighsDomainChange.h"
#include "mip/HighsLpRelaxation.h"
#include "mip/HighsMipSolverData.h"
#include "mip/MipTimer.h"
#include "util/HighsHash.h"
#include "util/HighsIntegers.h"

// GCC floating point errors are well-known for 32-bit architectures;
// see https://gcc.gnu.org/bugzilla/show_bug.cgi?id=323.
// An easy workaround is to add the "volatile" keyword to avoid
// problematic GCC optimizations that impact precision.
#ifdef __i386__
#define FP_32BIT_VOLATILE volatile
#else
#define FP_32BIT_VOLATILE
#endif

HighsPrimalHeuristics::HighsPrimalHeuristics(HighsMipSolver& mipsolver)
    : mipsolver(mipsolver),
      successObservations(0.0),
      numSuccessObservations(0),
      infeasObservations(0.0),
      numInfeasObservations(0),
      randgen(mipsolver.options_mip_->random_seed) {}

bool HighsPrimalHeuristics::subMipShouldRetry(HighsMipWorker& worker,
                                              const HighsSearch& heur,
                                              double fixingrate,
                                              double& maxfixingrate,
                                              HighsInt& targetdepth) {
  int64_t new_lp_iterations =
      worker.getHeurLpIterations() + heur.getLocalLpIterations();
  if (new_lp_iterations + mipsolver.mipdata_->heuristic_lp_iterations >
      100000 + ((mipsolver.mipdata_->total_lp_iterations -
                 mipsolver.mipdata_->heuristic_lp_iterations -
                 mipsolver.mipdata_->sb_lp_iterations) >>
                1)) {
    worker.getHeurLpIterations() = new_lp_iterations;
    return false;
  }

  targetdepth = heur.getCurrentDepth() / 2;
  if (targetdepth <= 1 || worker.search_ptr_->checkLimits()) {
    worker.getHeurLpIterations() = new_lp_iterations;
    return false;
  }
  maxfixingrate = fixingrate * 0.5;
  return true;
}

void HighsPrimalHeuristics::setupIntCols() {
  // New presolved model
  group_search = GroupSearch();
  intcols = mipsolver.mipdata_->integer_cols;

  pdqsort(intcols.begin(), intcols.end(), [&](HighsInt c1, HighsInt c2) {
    const FP_32BIT_VOLATILE double lockScore1 =
        (mipsolver.mipdata_->feastol + mipsolver.mipdata_->uplocks[c1]) *
        (mipsolver.mipdata_->feastol + mipsolver.mipdata_->downlocks[c1]);

    const FP_32BIT_VOLATILE double lockScore2 =
        (mipsolver.mipdata_->feastol + mipsolver.mipdata_->uplocks[c2]) *
        (mipsolver.mipdata_->feastol + mipsolver.mipdata_->downlocks[c2]);

    if (lockScore1 > lockScore2) return true;
    if (lockScore2 > lockScore1) return false;

    const FP_32BIT_VOLATILE double cliqueScore1 =
        (mipsolver.mipdata_->feastol +
         mipsolver.mipdata_->cliquetable.getNumImplications(c1, 1)) *
        (mipsolver.mipdata_->feastol +
         mipsolver.mipdata_->cliquetable.getNumImplications(c1, 0));

    const FP_32BIT_VOLATILE double cliqueScore2 =
        (mipsolver.mipdata_->feastol +
         mipsolver.mipdata_->cliquetable.getNumImplications(c2, 1)) *
        (mipsolver.mipdata_->feastol +
         mipsolver.mipdata_->cliquetable.getNumImplications(c2, 0));

    return std::make_tuple(cliqueScore1, HighsHashHelpers::hash(uint64_t(c1)),
                           c1) >
           std::make_tuple(cliqueScore2, HighsHashHelpers::hash(uint64_t(c2)),
                           c2);
  });
}

bool HighsPrimalHeuristics::solveSubMip(
    HighsMipWorker& worker, const HighsLp& lp, const HighsBasis& basis,
    double fixingRate, std::vector<double> colLower,
    std::vector<double> colUpper, HighsInt maxleaves, HighsInt maxnodes,
    HighsInt stallnodes, int64_t max_lp_iterations,
    const std::vector<double>* start, SubMipResult* group_result) {
  HighsOptions submipoptions = *mipsolver.options_mip_;
  HighsLp submip = lp;

  // set bounds and restore integrality of the lp relaxation copy
  submip.col_lower_ = std::move(colLower);
  submip.col_upper_ = std::move(colUpper);
  submip.integrality_ = mipsolver.model_->integrality_;
  submip.offset_ = 0;

  // set limits
  submipoptions.mip_max_leaves = maxleaves;
  // Developer log of the sub-MIPs of the main MIP
  submipoptions.output_flag =
      !mipsolver.submip && submipoptions.log_dev_level > 2;

  const bool allow_submip_log = true;
  if (allow_submip_log && lp.num_col_ == -54 && lp.num_row_ == -172) {
    submipoptions.output_flag = true;
    if (mipsolver.profiling_->sub_solver_)
      printf(
          "HighsPrimalHeuristics::solveSubMip (%d, %d) with output_flag = %s\n",
          int(lp.num_col_), int(lp.num_row_),
          highsBoolToString(submipoptions.output_flag).c_str());
  }

  // Simplex from the basis of this MIP can be slow for a large LP after fixing
  // many columns
  const bool large_lp =
      submip.num_row_ >= mipsolver.options_mip_->mip_ipm_min_lp_rows;
  if (large_lp && !useIpm(submipoptions.mip_lp_solver))
    submipoptions.mip_lp_solver =
        useHipo(submipoptions, kMipIpmSolverString, submip) ? kHipoString
                                                            : kIpxString;

  submipoptions.mip_max_nodes = maxnodes;
  submipoptions.mip_max_stall_nodes = stallnodes;
  submipoptions.mip_pscost_minreliable = 0;
  submipoptions.time_limit -= mipsolver.timer_.read();
  submipoptions.objective_bound = worker.upper_limit;

  if (!mipsolver.submip) {
    double curr_abs_gap = worker.upper_limit - mipsolver.mipdata_->lower_bound;

    if (curr_abs_gap == kHighsInf) {
      curr_abs_gap = fabs(mipsolver.mipdata_->lower_bound);
      if (curr_abs_gap == kHighsInf) curr_abs_gap = 0.0;
    }

    submipoptions.mip_rel_gap = 0.0;
    submipoptions.mip_abs_gap =
        mipsolver.mipdata_->feastol * std::max(curr_abs_gap, 1000.0);
  }

  const double submip_min_abs_gap = submipoptions.mip_abs_gap;

  // A sub-MIP of rootImprovement or groupSearch has its own limit
  const bool own_limit = max_lp_iterations > 0;
  const bool tree_only = own_limit && !group_result;
  if (!own_limit)
    max_lp_iterations = mipsolver.options_mip_->mip_submip_max_lp_iterations;
  if (mipsolver.max_lp_iterations_ > 0) {
    const int64_t remaining = mipsolver.max_lp_iterations_ -
                              mipsolver.mipdata_->limited_lp_iterations;
    if (remaining <= 0) return false;
    max_lp_iterations = max_lp_iterations > 0
                            ? std::min(max_lp_iterations, remaining)
                            : remaining;
  }
  if (tree_only) {
    // The LP iterations are for the root and the tree, not for heuristics that
    // solve further LPs from scratch
    submipoptions.mip_find_analytic_centre = false;
    submipoptions.mip_heuristic_run_feasibility_jump = false;
    submipoptions.mip_heuristic_run_rins = false;
    submipoptions.mip_heuristic_run_rens = false;
    submipoptions.mip_heuristic_run_root_reduced_cost = false;
    submipoptions.mip_heuristic_run_shifting = false;
    submipoptions.mip_heuristic_run_zi_round = false;
    submipoptions.mip_heuristic_root_improvement = 0;
    submipoptions.mip_abs_gap =
        std::max(submipoptions.mip_abs_gap,
                 0.01 * (worker.upper_limit - mipsolver.mipdata_->lower_bound));
    // Developer log
    submipoptions.output_flag = submipoptions.log_dev_level > 1;
    submipoptions.log_dev_level = 0;
  }
  if (group_result) {
    // Gains below this are not worth the work
    submipoptions.mip_abs_gap =
        std::max(submipoptions.mip_abs_gap,
                 0.01 * (worker.upper_limit - mipsolver.mipdata_->lower_bound));
    submipoptions.mip_root_max_separation_rounds = 2;
    submipoptions.mip_heuristic_root_improvement = 0;
    submipoptions.mip_find_analytic_centre = false;
  }
  submipoptions.mip_heuristic_group_search_effort = 0;

  // check if only root presolve is allowed
  if (submipoptions.mip_root_presolve_only)
    submipoptions.presolve = kHighsOffString;
  else
    submipoptions.presolve = kHighsOnString;
  submipoptions.mip_detect_symmetry = false;
  // The default for a sub-MIP of groupSearch, solved as a MIP of its own
  submipoptions.mip_heuristic_effort = tree_only      ? 0.0
                                       : group_result ? 0.05
                                                      : 0.8;
  // setup solver and run it

  HighsSolution solution;
  solution.value_valid = false;
  solution.dual_valid = false;
  if (start) {
    solution.col_value = *start;
    submip.a_matrix_.product(solution.row_value, solution.col_value);
    solution.value_valid = true;
  }
  if (!mipsolver.submip && !mipsolver.mipdata_->parallelLockActive()) {
    mipsolver.profiling_->start(kMipClockSubMipSolve);
  }
  mipsolver.profiling_->solveCall("MIP", mipsolver.submip);
  // Create HighsMipSolver instance for sub-MIP
  HighsMipSolver submipsolver(*mipsolver.callback_, submipoptions, submip,
                              solution, true, mipsolver.submip_level + 1);
  // Initialise termination_status_ and propagate any terminator to
  // the sub-MIP
  submipsolver.initialiseTerminator(mipsolver);
  submipsolver.parent_mipdata_ = mipsolver.mipdata_.get();
  submipsolver.max_lp_iterations_ = max_lp_iterations;
  submipsolver.submip_target_ =
      mipsolver.submip
          // The objective of a sub-MIP has no offset
          ? mipsolver.submip_target_ - mipsolver.model_->offset_
          : mipsolver.mipdata_->terminationObjective(submip_min_abs_gap);
  submipsolver.stop_at_target_ =
      submipoptions.mip_submip_stop_at_gap && !worker.submip_stop_rejected;
  submipsolver.tree_only_ = tree_only;
  if (basis.valid && submipoptions.mip_submip_parent_basis && !large_lp)
    submipsolver.rootbasis = &basis;
  HighsPseudocostInitialization pscostinit(worker.getPseudocost(), 1);
  submipsolver.pscostinit = &pscostinit;
  submipsolver.clqtableinit = &mipsolver.mipdata_->cliquetable;
  submipsolver.implicinit = &mipsolver.mipdata_->implications;
  // Solve the sub-MIP
  //
  // Copy the pointer to global sub-solver data into the sub-MIP
  // solver
  submipsolver.setProfiling(mipsolver.profiling_);
  // Stop the solve timer so that presolve/solve/postsolve for the
  // sub-MIP are timed independently
  const bool was_running_solve = mipsolver.profiling_->running(kSolveTime);
  if (was_running_solve) mipsolver.profiling_->stop(kSolveTime);
  // Only start timing the submip if the calling MIP isn't a sub-MIP
  if (mipsolver.profiling_->sub_solver_)
    printf(
        "\nHighsPrimalHeuristics::solveSubMip Before run() for %sMIP at depth "
        "%2d on thread %2d\n",
        mipsolver.submip ? "sub-" : "    ", int(mipsolver.submip_level),
        int(mipsolver.profiling_->myThread()));
  if (!mipsolver.submip) mipsolver.profiling_->start(kSubSolverSubMip);
  // Ensure that sub-solver call time data accumulate in the sub-MIP record
  mipsolver.profiling_->setSubMip(true);
  const HighsMipSolver& main_mip = mipsolver.mainMip();
  const double submip_start_time = main_mip.timer_.read();
  submipsolver.run();
  if (mipsolver.profiling_->sub_solver_)
    printf(
        "HighsPrimalHeuristics::solveSubMip After  run() for %sMIP at depth "
        "%2d "
        "on thread %2d\n\n",
        mipsolver.submip ? "sub-" : "    ", int(mipsolver.submip_level),
        int(mipsolver.profiling_->myThread()));
  // Ensure that further sub-solver call time data accumulate in the
  // MIP or sub-MIP record, according to whether the calling MIP is a
  // sub-MIP
  mipsolver.profiling_->setSubMip(mipsolver.submip);
  if (!mipsolver.submip) mipsolver.profiling_->stop(kSubSolverSubMip);
  worker.updateHeurStatsMaxSubMipLevel(submipsolver.max_submip_level + 1);
  if (!mipsolver.submip && !mipsolver.mipdata_->parallelLockActive()) {
    // Only stop timing the submip if the calling MIP isn't a sub-MIP
    mipsolver.profiling_->stop(kMipClockSubMipSolve);
  }
  if (was_running_solve) {
    // Re-start the solve timer now that presolve/solve/postsolve for the
    // sub-MIP have been timed independently
    const bool restart = true;
    mipsolver.profiling_->start(kSolveTime, restart);
  }
  // 22/07/25: Seems impossible for submipsolver.mipdata_ to be a null
  // pointer after calling HighsMipSolver::run(), and assert isn't
  // triggered for anything in ctest, but use direct test of
  // submipsolver.termination_status_, rather than
  // submipsolver.mipdata_.terminatorTerminated()
  if (!submipsolver.mipdata_) {
    printf(
        "HighsPrimalHeuristics::solveSubMip: submipsolver.mipdata_ is "
        "nullptr\n");
    assert(submipsolver.mipdata_);
  }
  mipsolver.mipdata_->addLimitedLpIterations(
      submipsolver.mipdata_->limited_lp_iterations);
  if (group_result) {
    group_result->status = submipsolver.modelstatus_;
    group_result->lp_iterations = submipsolver.mipdata_->limited_lp_iterations;
  }
  // Developer log of all levels, with the time of the main MIP
  std::string target_time;
  if (submipsolver.target_time_ >= 0)
    target_time = highsFormatToString(", solution for the main MIP at %.1fs",
                                      submipsolver.target_time_);
  highsLogDev(main_mip.options_mip_->log_options, HighsLogType::kInfo,
              "Sub-MIP level %d: %.1fs to %.1fs%s, %.1f%% fixed, %s, "
              "%lld LP iterations (first LP %lld), %lld nodes\n",
              int(submipsolver.submip_level), submip_start_time,
              main_mip.timer_.read(), target_time.c_str(), 100 * fixingRate,
              utilModelStatusToString(submipsolver.modelstatus_).c_str(),
              (long long)submipsolver.mipdata_->limited_lp_iterations,
              (long long)submipsolver.mipdata_->firstrootlpiters,
              (long long)submipsolver.node_count_);
  if (submipsolver.termination_status_ != HighsModelStatus::kNotset) {
    worker.setHeurTerminationStatus(submipsolver.termination_status_);
    return false;
  }
  if (submipsolver.mipdata_) {
    double numUnfixed = mipsolver.mipdata_->integral_cols.size() +
                        mipsolver.mipdata_->continuous_cols.size();
    double adjustmentfactor =
        ((1 - fixingRate) * mipsolver.mipdata_->integral_cols.size() +
         mipsolver.mipdata_->continuous_cols.size()) /
        std::max(1.0, numUnfixed);
    // (double)mipsolver.orig_model_->a_matrix_.value_.size();
    int64_t adjusted_lp_iterations =
        (size_t)(adjustmentfactor * submipsolver.mipdata_->total_lp_iterations);
    worker.updateHeurStatsLpIters(
        adjusted_lp_iterations, submipsolver.mipdata_->total_repair_lp,
        submipsolver.mipdata_->total_repair_lp_feasible,
        submipsolver.mipdata_->total_repair_lp_iterations);
    // Warning: This will not be deterministic if sub-mips are run in parallel
    if (mipsolver.submip)
      mipsolver.mipdata_->num_nodes += std::max(
          int64_t{1}, int64_t(adjustmentfactor * submipsolver.node_count_));
  }

  if (submipsolver.modelstatus_ == HighsModelStatus::kInfeasible) {
    worker.updateHeurStatsInfeasObservations(fixingRate);
  }
  if (submipsolver.node_count_ <= 1 &&
      submipsolver.modelstatus_ == HighsModelStatus::kInfeasible)
    return false;
  double oldUpperLimit = worker.upper_limit;
  if (submipsolver.modelstatus_ != HighsModelStatus::kInfeasible &&
      !submipsolver.solution_.empty()) {
    trySolution(submipsolver.solution_, kSolutionSourceSubMip, worker);
    // This MIP did not accept the solution that ended the sub-MIP: do not end
    // further sub-MIPs early
    if (submipsolver.stopped_at_target_ &&
        worker.upper_bound >
            submipsolver.submip_target_ + mipsolver.mipdata_->feastol)
      worker.submip_stop_rejected = true;
  }

  if (worker.upper_limit < oldUpperLimit) {
    // remember fixing rate as good
    worker.updateHeurStatsSuccessObservations(fixingRate);
  }

  return true;
}

double HighsPrimalHeuristics::determineTargetFixingRate(
    HighsMipWorker& worker) {
  double lowFixingRate = 0.6;
  double highFixingRate = 0.6;

  HighsRandom& randgen =
      mipsolver.mipdata_->parallelLockActive() ? worker.randgen : this->randgen;

  if (getNumInfeasObservations(worker) != 0) {
    double infeasRate =
        getInfeasObservations(worker) / getNumInfeasObservations(worker);
    highFixingRate = 0.9 * infeasRate;
    lowFixingRate = std::min(lowFixingRate, highFixingRate);
  }

  if (getNumSuccessObservations(worker) != 0) {
    double successFixingRate =
        getSuccessObservations(worker) / getNumSuccessObservations(worker);
    lowFixingRate = std::min(lowFixingRate, 0.9 * successFixingRate);
    highFixingRate = std::max(successFixingRate * 1.1, highFixingRate);
  }

  double fixingRate = randgen.real(lowFixingRate, highFixingRate);
  // if (!mipsolver.submip) printf("fixing rate: %.2f\n", 100.0 * fixingRate);
  return fixingRate;
}

class HeuristicNeighbourhood {
  HighsDomain& localdom;
  HighsInt numFixed;
  HighsHashTable<HighsInt> fixedCols;
  size_t startCheckedChanges;
  size_t nCheckedChanges;
  HighsInt numTotal;

 public:
  HeuristicNeighbourhood(const HighsMipSolver& mipsolver, HighsDomain& localdom)
      : localdom(localdom),
        numFixed(0),
        startCheckedChanges(localdom.getDomainChangeStack().size()),
        nCheckedChanges(startCheckedChanges) {
    for (HighsInt i : mipsolver.mipdata_->integral_cols)
      if (localdom.col_lower_[i] == localdom.col_upper_[i]) ++numFixed;

    numTotal = mipsolver.mipdata_->integral_cols.size() - numFixed;
  }

  double getFixingRate() {
    while (nCheckedChanges < localdom.getDomainChangeStack().size()) {
      HighsInt col = localdom.getDomainChangeStack()[nCheckedChanges++].column;
      if (localdom.variableType(col) == HighsVarType::kContinuous) continue;
      if (localdom.isFixed(col)) fixedCols.insert(col);
    }

    return numTotal ? static_cast<double>(fixedCols.size()) /
                          static_cast<double>(numTotal)
                    : 0.0;
  }

  void backtracked() {
    nCheckedChanges = startCheckedChanges;
    if (fixedCols.size()) fixedCols.clear();
  }
};

void HighsPrimalHeuristics::rootReducedCost(HighsMipWorker& worker) {
  std::vector<std::pair<double, HighsDomainChange>> lurkingBounds =
      mipsolver.mipdata_->redcostfixing.getLurkingBounds(
          mipsolver, worker.getGlobalDomain());
  if (10 * lurkingBounds.size() < mipsolver.mipdata_->integral_cols.size())
    return;
  pdqsort(lurkingBounds.begin(), lurkingBounds.end(),
          [](const std::pair<double, HighsDomainChange>& a,
             const std::pair<double, HighsDomainChange>& b) {
            return a.first > b.first;
          });

  HighsDomain localdom = worker.getGlobalDomain();

  HeuristicNeighbourhood neighbourhood(mipsolver, localdom);

  double currCutoff = kHighsInf;
  double lower_bound =
      mipsolver.mipdata_->lower_bound + mipsolver.mipdata_->feastol;

  for (const std::pair<double, HighsDomainChange>& domchg : lurkingBounds) {
    currCutoff = domchg.first;

    if (currCutoff <= lower_bound) break;

    if (localdom.isActive(domchg.second)) continue;
    localdom.changeBound(domchg.second);

    while (true) {
      localdom.propagate();
      if (localdom.infeasible()) {
        localdom.conflictAnalysis(worker.getConflictPool(),
                                  worker.getGlobalDomain(),
                                  worker.getPseudocost());

        mipsolver.mipdata_->updateLowerBound(
            std::max(mipsolver.mipdata_->lower_bound, currCutoff));

        localdom.backtrack();
        if (localdom.getBranchDepth() == 0) break;
        neighbourhood.backtracked();
        continue;
      }
      break;
    }
    double fixingRate = neighbourhood.getFixingRate();
    if (fixingRate >= 0.5) break;
    // double gap = (currCutoff - mipsolver.mipdata_->lower_bound) /
    //             std::max(std::abs(mipsolver.mipdata_->lower_bound), 1.0);
    // if (gap < 0.001) break;
  }

  double fixingRate = neighbourhood.getFixingRate();
  if (fixingRate < 0.3) return;

  solveSubMip(worker, *mipsolver.model_, mipsolver.mipdata_->firstrootbasis,
              fixingRate, localdom.col_lower_, localdom.col_upper_,
              500,  // std::max(50, int(0.05 *
                    // (mipsolver.mipdata_->num_leaves))),
              200 + static_cast<HighsInt>(mipsolver.mipdata_->num_nodes / 20),
              12);
}

static double calcFixVal(double rootchange, double fracval, double cost) {
  // reinforce direction of this solution away from root
  // solution if the change is at least 0.4
  // otherwise take the direction where the objective gets worse
  // if objective is zero round to nearest integer
  if (rootchange >= 0.4)
    return std::ceil(fracval);
  else if (rootchange <= -0.4)
    return std::floor(fracval);
  else if (cost > 0.0)
    return std::ceil(fracval);
  else if (cost < 0.0)
    return std::floor(fracval);
  else
    return std::floor(fracval + 0.5);
}

static constexpr int64_t kDepthFirstNodeLimit = 1000;

void HighsPrimalHeuristics::RENS(HighsMipWorker& worker,
                                 const std::vector<double>& tmp) {
  // return if domain is infeasible
  if (worker.getGlobalDomain().infeasible()) return;

  HighsPseudocost pscost(worker.getPseudocost());
  HighsSearch heur(worker, pscost);

  HighsDomain& localdom = heur.getLocalDomain();
  heur.setHeuristic(true);

  std::vector<HighsInt> intcols_;
  if (mipsolver.mipdata_->parallelLockActive()) {
    intcols_ = intcols;
  }
  std::vector<HighsInt>& intcols =
      mipsolver.mipdata_->parallelLockActive() ? intcols_ : this->intcols;
  intcols.erase(std::remove_if(intcols.begin(), intcols.end(),
                               [&](HighsInt i) {
                                 return worker.getGlobalDomain().isFixed(i);
                               }),
                intcols.end());

  // LP relaxation instantiation
  HighsLpRelaxation heurlp(worker.getLpRelaxation());
  heurlp.setStopIfStalled();
  heurlp.setMipWorker(worker);
  heurlp.setProfiling(mipsolver.profiling_);
  // only use the global upper limit as LP limit so that dual proofs are valid
  heurlp.setObjectiveLimit(worker.upper_limit);
  heurlp.setAdjustSymmetricBranchingCol(false);
  heur.setLpRelaxation(&heurlp);

  heurlp.getLpSolver().changeColsBounds(0, mipsolver.numCol() - 1,
                                        localdom.col_lower_.data(),
                                        localdom.col_upper_.data());
  localdom.clearChangedCols();
  heur.createNewNode();

  // determine the initial number of unfixed variables fixing rate to decide if
  // the problem is restricted enough to be considered for solving a submip
  double maxfixingrate = determineTargetFixingRate(worker);
  double fixingrate = 0.0;
  bool stop = false;
  // heurlp.setIterationLimit(2 * mipsolver.mipdata_->maxrootlpiters);
  // printf("iterlimit: %" HIGHSINT_FORMAT "\n",
  //       heurlp.getLpSolver().getOptions().simplex_iteration_limit);
  HighsInt targetdepth = 1;
  HighsInt nbacktracks = -1;
  HeuristicNeighbourhood neighbourhood(mipsolver, localdom);
retry:
  ++nbacktracks;
  neighbourhood.backtracked();
  // printf("current depth : %" HIGHSINT_FORMAT
  //        "   target depth : %" HIGHSINT_FORMAT "\n",
  //        heur.getCurrentDepth(), targetdepth);
  if (heur.getCurrentDepth() > targetdepth) {
    if (!heur.backtrackUntilDepth(targetdepth)) {
      worker.getHeurLpIterations() += heur.getLocalLpIterations();
      return;
    }
  }

  // printf("fixingrate before loop is %g\n", fixingrate);
  assert(heur.hasNode());
  while (true) {
    // printf("evaluating node\n");
    heur.evaluateNode();
    // printf("done evaluating node\n");
    if (heur.currentNodePruned()) {
      ++nbacktracks;
      if (worker.getGlobalDomain().infeasible()) {
        worker.getHeurLpIterations() += heur.getLocalLpIterations();
        return;
      }

      if (!heur.backtrack()) break;
      neighbourhood.backtracked();
      continue;
    }

    fixingrate = neighbourhood.getFixingRate();
    // printf("after evaluating node current fixingrate is %g\n", fixingrate);
    if (fixingrate >= maxfixingrate) break;
    if (stop) break;
    if (nbacktracks >= 10) break;

    HighsInt numBranched = 0;
    double stopFixingRate = std::min(
        1.0 - (1.0 - neighbourhood.getFixingRate()) * 0.9, maxfixingrate);
    const auto& relaxationsol = heurlp.getSolution().col_value;
    for (HighsInt i : intcols) {
      if (localdom.col_lower_[i] == localdom.col_upper_[i]) continue;

      double downval =
          std::floor(relaxationsol[i] + mipsolver.mipdata_->feastol);
      double upval = std::ceil(relaxationsol[i] - mipsolver.mipdata_->feastol);

      downval = std::min(downval, localdom.col_upper_[i]);
      upval = std::max(upval, localdom.col_lower_[i]);
      if (localdom.col_lower_[i] < downval) {
        ++numBranched;
        heur.branchUpwards(i, downval, downval - 0.5);
        localdom.propagate();
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(worker.getConflictPool(),
                                    worker.getGlobalDomain(),
                                    worker.getPseudocost());
          break;
        }
      }
      if (localdom.col_upper_[i] > upval) {
        ++numBranched;
        heur.branchDownwards(i, upval, upval + 0.5);
        localdom.propagate();
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(worker.getConflictPool(),
                                    worker.getGlobalDomain(),
                                    worker.getPseudocost());
          break;
        }
      }

      if (neighbourhood.getFixingRate() >= stopFixingRate) break;
    }

    if (numBranched == 0) {
      auto getFixVal = [&](HighsInt col, double fracval) {
        // reinforce direction of this solution away from root
        // solution if the change is at least 0.4
        // otherwise take the direction where the objective gets worse
        // if objective is zero round to nearest integer
        double fixval =
            calcFixVal(mipsolver.mipdata_->rootlpsol.empty()
                           ? 0.0
                           : fracval - mipsolver.mipdata_->rootlpsol[col],
                       fracval, mipsolver.model_->col_cost_[col]);
        // make sure we do not set an infeasible domain
        fixval = std::min(localdom.col_upper_[col], fixval);
        fixval = std::max(localdom.col_lower_[col], fixval);
        return fixval;
      };

      pdqsort(heurlp.getFractionalIntegers().begin(),
              heurlp.getFractionalIntegers().end(),
              [&](const std::pair<HighsInt, double>& a,
                  const std::pair<HighsInt, double>& b) {
                return std::make_pair(
                           std::abs(getFixVal(a.first, a.second) - a.second),
                           HighsHashHelpers::hash(
                               (uint64_t(a.first) << 32) +
                               heurlp.getFractionalIntegers().size())) <
                       std::make_pair(
                           std::abs(getFixVal(b.first, b.second) - b.second),
                           HighsHashHelpers::hash(
                               (uint64_t(b.first) << 32) +
                               heurlp.getFractionalIntegers().size()));
              });

      double change = 0.0;
      // select a set of fractional variables to fix
      for (auto fracint : heurlp.getFractionalIntegers()) {
        double fixval = getFixVal(fracint.first, fracint.second);

        if (localdom.col_lower_[fracint.first] < fixval) {
          ++numBranched;
          heur.branchUpwards(fracint.first, fixval, fracint.second);
          localdom.propagate();
          if (localdom.infeasible()) {
            localdom.conflictAnalysis(worker.getConflictPool(),
                                      worker.getGlobalDomain(),
                                      worker.getPseudocost());
            break;
          }

          fixingrate = neighbourhood.getFixingRate();
        }

        if (localdom.col_upper_[fracint.first] > fixval) {
          ++numBranched;
          heur.branchDownwards(fracint.first, fixval, fracint.second);
          localdom.propagate();
          if (localdom.infeasible()) {
            localdom.conflictAnalysis(worker.getConflictPool(),
                                      worker.getGlobalDomain(),
                                      worker.getPseudocost());
            break;
          }

          fixingrate = neighbourhood.getFixingRate();
        }

        if (fixingrate >= maxfixingrate) break;

        change += std::abs(fixval - fracint.second);
        if (change >= 0.5) break;
      }
    }

    if (numBranched == 0) break;
    heurlp.flushDomain(localdom);
  }

  // printf("stopped heur dive with fixing rate %g\n", fixingrate);
  // if there is no node left it means we backtracked to the global domain and
  // the subproblem was solved with the dive
  if (!heur.hasNode()) {
    worker.getHeurLpIterations() += heur.getLocalLpIterations();
    return;
  }
  // determine the fixing rate to decide if the problem is restricted enough to
  // be considered for solving a submip

  fixingrate = neighbourhood.getFixingRate();
  // printf("fixing rate is %g\n", fixingrate);
  if (fixingrate < 0.1 ||
      (mipsolver.submip && mipsolver.mipdata_->numImprovingSols != 0)) {
    // heur.childselrule = ChildSelectionRule::kBestCost;
    heur.setMinReliable(0);
    heur.solveDepthFirst(10, kDepthFirstNodeLimit);
    worker.getHeurLpIterations() += heur.getLocalLpIterations();
    if (mipsolver.submip) mipsolver.mipdata_->num_nodes += heur.getLocalNodes();
    // lpiterations += heur.lpiterations;
    // pseudocost = heur.pseudocost;
    return;
  }

  heurlp.removeObsoleteRows(false);
  HighsInt node_reduction_factor =
      mipsolver.mipdata_->parallelLockActive()
          ? std::max(
                HighsInt{1},
                static_cast<HighsInt>(mipsolver.mipdata_->workers.size()) / 4)
          : 1;
  const bool solve_sub_mip_return = solveSubMip(
      worker, heurlp.getLp(), heurlp.getLpSolver().getBasis(), fixingrate,
      localdom.col_lower_, localdom.col_upper_,
      500,  // std::max(50, int(0.05 *
      // (mipsolver.mipdata_->num_leaves))),
      200 + mipsolver.mipdata_->num_nodes / (node_reduction_factor * 20), 12);
  if (worker.terminatorTerminated()) return;
  if (!solve_sub_mip_return) {
    if (subMipShouldRetry(worker, heur, fixingrate, maxfixingrate, targetdepth))
      goto retry;
    return;
  }

  worker.getHeurLpIterations() += heur.getLocalLpIterations();
}

void HighsPrimalHeuristics::RINS(HighsMipWorker& worker,
                                 const std::vector<double>& relaxationsol) {
  // return if domain is infeasible
  if (worker.getGlobalDomain().infeasible()) return;

  if (relaxationsol.size() != static_cast<size_t>(mipsolver.numCol())) return;

  std::vector<HighsInt> intcols_;
  if (mipsolver.mipdata_->parallelLockActive()) {
    intcols_ = intcols;
  }
  std::vector<HighsInt>& intcols =
      mipsolver.mipdata_->parallelLockActive() ? intcols_ : this->intcols;
  intcols.erase(std::remove_if(intcols.begin(), intcols.end(),
                               [&](HighsInt i) {
                                 return worker.getGlobalDomain().isFixed(i);
                               }),
                intcols.end());

  HighsPseudocost pscost(worker.getPseudocost());
  HighsSearch heur(worker, pscost);

  HighsDomain& localdom = heur.getLocalDomain();
  heur.setHeuristic(true);

  // LP relaxation instantiation
  HighsLpRelaxation heurlp(worker.getLpRelaxation());
  heurlp.setStopIfStalled();
  heurlp.setMipWorker(worker);
  heurlp.setProfiling(mipsolver.profiling_);
  // only use the global upper limit as LP limit so that dual proofs are valid
  heurlp.setObjectiveLimit(worker.upper_limit);
  heurlp.setAdjustSymmetricBranchingCol(false);
  heur.setLpRelaxation(&heurlp);

  heurlp.getLpSolver().changeColsBounds(0, mipsolver.numCol() - 1,
                                        localdom.col_lower_.data(),
                                        localdom.col_upper_.data());
  localdom.clearChangedCols();
  heur.createNewNode();

  // determine the initial number of unfixed variables fixing rate to decide if
  // the problem is restricted enough to be considered for solving a submip
  double maxfixingrate = determineTargetFixingRate(worker);
  double minfixingrate = 0.25;
  double fixingrate = 0.0;
  bool stop = false;
  HighsInt nbacktracks = -1;
  HighsInt targetdepth = 1;
  HeuristicNeighbourhood neighbourhood(mipsolver, localdom);
retry:
  ++nbacktracks;
  neighbourhood.backtracked();
  // printf("current depth : %" HIGHSINT_FORMAT "   target depth : %"
  // HIGHSINT_FORMAT "\n", heur.getCurrentDepth(),
  //       targetdepth);
  if (heur.getCurrentDepth() > targetdepth) {
    if (!heur.backtrackUntilDepth(targetdepth)) {
      worker.getHeurLpIterations() += heur.getLocalLpIterations();
      return;
    }
  }

  assert(heur.hasNode());

  while (true) {
    heur.evaluateNode();
    if (heur.currentNodePruned()) {
      ++nbacktracks;
      // printf("backtrack1\n");
      if (worker.getGlobalDomain().infeasible()) {
        worker.getHeurLpIterations() += heur.getLocalLpIterations();
        return;
      }

      if (!heur.backtrack()) break;
      neighbourhood.backtracked();
      continue;
    }

    fixingrate = neighbourhood.getFixingRate();

    if (stop) break;
    if (fixingrate >= maxfixingrate) break;
    if (nbacktracks >= 10) break;

    std::vector<std::pair<HighsInt, double>>::iterator fixcandend;

    // partition the fractional variables to consider which ones should we fix
    // in this dive first if there is an incumbent, we dive towards the RINS
    // neighbourhood
    fixcandend = std::partition(
        heurlp.getFractionalIntegers().begin(),
        heurlp.getFractionalIntegers().end(),
        [&](const std::pair<HighsInt, double>& fracvar) {
          return std::abs(relaxationsol[fracvar.first] -
                          mipsolver.mipdata_->incumbent[fracvar.first]) <=
                 mipsolver.mipdata_->feastol;
        });

    bool fixtolpsol = true;

    auto getFixVal = [&](HighsInt col, double fracval) {
      double fixval;
      if (fixtolpsol) {
        // RINS neighbourhood (with extension)
        fixval = std::floor(relaxationsol[col] + 0.5);
      } else {
        // reinforce direction of this solution away from root
        // solution if the change is at least 0.4
        // otherwise take the direction where the objective gets worse
        // if objective is zero round to nearest integer
        fixval = calcFixVal(fracval - mipsolver.mipdata_->rootlpsol[col],
                            fracval, mipsolver.model_->col_cost_[col]);
      }
      // make sure we do not set an infeasible domain
      fixval = std::min(localdom.col_upper_[col], fixval);
      fixval = std::max(localdom.col_lower_[col], fixval);
      return fixval;
    };

    // no candidates left to fix for getting to the neighbourhood, therefore we
    // switch to a different diving strategy until the minimal fixing rate is
    // reached
    HighsInt numBranched = 0;
    if (heurlp.getFractionalIntegers().begin() == fixcandend) {
      fixingrate = neighbourhood.getFixingRate();
      double stopFixingRate =
          std::min(maxfixingrate, 1.0 - (1.0 - fixingrate) * 0.9);
      const auto& currlpsol = heurlp.getSolution().col_value;
      for (HighsInt i : intcols) {
        if (localdom.col_lower_[i] == localdom.col_upper_[i]) continue;

        if (std::abs(currlpsol[i] - mipsolver.mipdata_->incumbent[i]) <=
            mipsolver.mipdata_->feastol) {
          double fixval = HighsIntegers::nearestInteger(currlpsol[i]);
          if (localdom.col_lower_[i] < fixval) {
            ++numBranched;
            heur.branchUpwards(i, fixval, fixval - 0.5);
            localdom.propagate();
            if (localdom.infeasible()) {
              localdom.conflictAnalysis(worker.getConflictPool(),
                                        worker.getGlobalDomain(),
                                        worker.getPseudocost());
              break;
            }

            fixingrate = neighbourhood.getFixingRate();
          }
          if (localdom.col_upper_[i] > fixval) {
            ++numBranched;
            heur.branchDownwards(i, fixval, fixval + 0.5);
            localdom.propagate();
            if (localdom.infeasible()) {
              localdom.conflictAnalysis(worker.getConflictPool(),
                                        worker.getGlobalDomain(),
                                        worker.getPseudocost());
              break;
            }

            fixingrate = neighbourhood.getFixingRate();
          }

          if (fixingrate >= stopFixingRate) break;
        }
      }

      if (numBranched != 0) {
        // printf(
        //    "fixed %" HIGHSINT_FORMAT " additional cols, old fixing rate:
        //    %.2f%%, new fixing " "rate: %.2f%%\n", numBranched, fixingrate,
        //    getFixingRate());
        heurlp.flushDomain(localdom);
        continue;
      }

      if (fixingrate >= minfixingrate)
        break;  // if the RINS neighbourhood achieved a high enough fixing rate
                // by itself we stop here
      fixcandend = heurlp.getFractionalIntegers().end();
      // now sort the variables by their distance towards the value they will
      // be fixed to
      fixtolpsol = false;
    }

    // now sort the variables by their distance towards the value they will be
    // fixed to
    pdqsort(heurlp.getFractionalIntegers().begin(), fixcandend,
            [&](const std::pair<HighsInt, double>& a,
                const std::pair<HighsInt, double>& b) {
              return std::make_pair(
                         std::abs(getFixVal(a.first, a.second) - a.second),
                         HighsHashHelpers::hash(
                             (uint64_t(a.first) << 32) +
                             heurlp.getFractionalIntegers().size())) <
                     std::make_pair(
                         std::abs(getFixVal(b.first, b.second) - b.second),
                         HighsHashHelpers::hash(
                             (uint64_t(b.first) << 32) +
                             heurlp.getFractionalIntegers().size()));
            });

    double change = 0.0;
    // select a set of fractional variables to fix
    for (auto fracint = heurlp.getFractionalIntegers().begin();
         fracint != fixcandend; ++fracint) {
      double fixval = getFixVal(fracint->first, fracint->second);

      if (localdom.col_lower_[fracint->first] < fixval) {
        ++numBranched;
        heur.branchUpwards(fracint->first, fixval, fracint->second);
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(worker.getConflictPool(),
                                    worker.getGlobalDomain(),
                                    worker.getPseudocost());
          break;
        }

        fixingrate = neighbourhood.getFixingRate();
      }

      if (localdom.col_upper_[fracint->first] > fixval) {
        ++numBranched;
        heur.branchDownwards(fracint->first, fixval, fracint->second);
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(worker.getConflictPool(),
                                    worker.getGlobalDomain(),
                                    worker.getPseudocost());
          break;
        }

        fixingrate = neighbourhood.getFixingRate();
      }

      if (fixingrate >= maxfixingrate) break;

      change += std::abs(fixval - fracint->second);
      if (change >= 0.5) break;
    }

    if (numBranched == 0) break;

    heurlp.flushDomain(localdom);

    // printf("%" HIGHSINT_FORMAT "/%" HIGHSINT_FORMAT " fixed, fixingrate is
    // %g\n", nfixed, ntotal, fixingrate);
  }

  // if there is no node left it means we backtracked to the global domain and
  // the subproblem was solved with the dive
  if (!heur.hasNode()) {
    worker.getHeurLpIterations() += heur.getLocalLpIterations();
    return;
  }
  // determine the fixing rate to decide if the problem is restricted enough
  // to be considered for solving a submip

  // printf("fixing rate is %g\n", fixingrate);
  fixingrate = neighbourhood.getFixingRate();
  if (fixingrate < 0.1 ||
      (mipsolver.submip && mipsolver.mipdata_->numImprovingSols != 0)) {
    // heur.childselrule = ChildSelectionRule::kBestCost;
    heur.setMinReliable(0);
    heur.solveDepthFirst(10, kDepthFirstNodeLimit);
    worker.getHeurLpIterations() += heur.getLocalLpIterations();
    if (mipsolver.submip) mipsolver.mipdata_->num_nodes += heur.getLocalNodes();
    // lpiterations += heur.lpiterations;
    // pseudocost = heur.pseudocost;
    return;
  }

  heurlp.removeObsoleteRows(false);
  HighsInt node_reduction_factor =
      mipsolver.mipdata_->parallelLockActive()
          ? std::max(
                HighsInt{1},
                static_cast<HighsInt>(mipsolver.mipdata_->workers.size()) / 4)
          : 1;
  const bool solve_sub_mip_return = solveSubMip(
      worker, heurlp.getLp(), heurlp.getLpSolver().getBasis(), fixingrate,
      localdom.col_lower_, localdom.col_upper_,
      500,  // std::max(50, int(0.05 *
      // (mipsolver.mipdata_->num_leaves))),
      200 + mipsolver.mipdata_->num_nodes / (node_reduction_factor * 20), 12);
  if (worker.terminatorTerminated()) return;
  if (!solve_sub_mip_return) {
    if (subMipShouldRetry(worker, heur, fixingrate, maxfixingrate, targetdepth))
      goto retry;
    return;
  }

  worker.getHeurLpIterations() += heur.getLocalLpIterations();
}

bool HighsPrimalHeuristics::tryRoundedPoint(HighsMipWorker& worker,
                                            const std::vector<double>& point,
                                            const int solution_source) {
  HighsDomain localdom = worker.getGlobalDomain();
  bool integerFeasible = true;

  HighsInt numintcols = intcols.size();
  for (HighsInt i = 0; i != numintcols; ++i) {
    HighsInt col = intcols[i];
    double intval = point[col];
    double rounded;
    // check if solution value of integer-constrained variable is actually
    // integral
    bool feasible =
        fractionality(intval, &rounded) <= mipsolver.mipdata_->feastol;
    integerFeasible = integerFeasible && feasible;
    if (!feasible) continue;
    // use rounded solution value and check against bounds
    intval = rounded;
    intval = std::min(localdom.col_upper_[col], intval);
    intval = std::max(localdom.col_lower_[col], intval);

    localdom.fixCol(col, intval, HighsDomain::Reason::branching());
    if (localdom.infeasible()) {
      localdom.conflictAnalysis(worker.getConflictPool(),
                                worker.getGlobalDomain(),
                                worker.getPseudocost());
      return false;
    }
    localdom.propagate();
    if (localdom.infeasible()) {
      localdom.conflictAnalysis(worker.getConflictPool(),
                                worker.getGlobalDomain(),
                                worker.getPseudocost());
      return false;
    }
  }

  // All the integer columns are fixed, so a large LP needs no basis. Without a
  // useful one, simplex can reach its limit, and then IPM starts from scratch
  if (integerFeasible && numintcols != mipsolver.numCol() &&
      mipsolver.numRow() >= mipsolver.options_mip_->mip_ipm_min_lp_rows)
    return solveFixedLp(worker, localdom, solution_source);

  if (numintcols != mipsolver.numCol()) {
    // LP relaxation instantiation
    HighsLpRelaxation lprelax(mipsolver);
    lprelax.setStopIfStalled();
    lprelax.setMipWorker(worker);
    lprelax.setProfiling(mipsolver.profiling_);
    lprelax.loadModel();
    lprelax.setIterationLimit(
        std::max(int64_t{10000}, 2 * mipsolver.mipdata_->firstrootlpiters));
    lprelax.getLpSolver().changeColsBounds(0, mipsolver.numCol() - 1,
                                           localdom.col_lower_.data(),
                                           localdom.col_upper_.data());

    // check if only root presolve is allowed
    if (mipsolver.options_mip_->mip_root_presolve_only)
      lprelax.getLpSolver().setOptionValue("presolve", kHighsOffString);
    if (!mipsolver.options_mip_->mip_root_presolve_only &&
        (5 * numintcols) / mipsolver.numCol() >= 1)
      lprelax.getLpSolver().setOptionValue("presolve", kHighsOnString);
    else
      lprelax.getLpSolver().setBasis(mipsolver.mipdata_->firstrootbasis,
                                     "HighsPrimalHeuristics::tryRoundedPoint");

    HighsLpRelaxation::Status st = lprelax.resolveLp();

    if (st == HighsLpRelaxation::Status::kInfeasible) {
      std::vector<HighsInt> inds;
      std::vector<double> vals;
      double rhs;
      if (lprelax.computeDualInfProof(worker.getGlobalDomain(), inds, vals,
                                      rhs)) {
        HighsCutGeneration cutGen(lprelax, worker.getCutPool());
        cutGen.generateConflict(localdom, worker.getGlobalDomain(), inds, vals,
                                rhs);
      }
      return false;
    } else if (lprelax.unscaledPrimalFeasible(st)) {
      const auto& lpsol = lprelax.getLpSolver().getSolution().col_value;
      if (!integerFeasible) {
        // there may be fractional integer variables -> try ziRound heuristic
        ziRound(worker, lpsol);
        return trySolution(lpsol, solution_source, worker);
      } else {
        // all integer variables are fixed -> add incumbent
        addIncumbent(lpsol, lprelax.getObjective(), solution_source, worker);
        return true;
      }
    }
  }

  return trySolution(localdom.col_lower_, solution_source, worker);
}

bool HighsPrimalHeuristics::linesearchRounding(
    HighsMipWorker& worker, const std::vector<double>& point1,
    const std::vector<double>& point2, const int solution_source) {
  std::vector<double> roundedpoint;

  HighsInt numintcols = intcols.size();
  roundedpoint.resize(mipsolver.numCol());

  double alpha = 0.0;
  assert(int(mipsolver.mipdata_->uplocks.size()) == mipsolver.numCol());
  assert(int(point1.size()) == mipsolver.numCol());
  assert(int(point2.size()) == mipsolver.numCol());

  while (alpha < 1.0) {
    double nextalpha = 1.0;
    bool reachedpoint2 = true;
    // printf("trying alpha = %g\n", alpha);
    for (HighsInt i = 0; i != numintcols; ++i) {
      HighsInt col = intcols[i];
      assert(col >= 0);
      assert(col < mipsolver.numCol());
      if (mipsolver.mipdata_->uplocks[col] == 0) {
        roundedpoint[col] = std::ceil(std::max(point1[col], point2[col]) -
                                      mipsolver.mipdata_->feastol);
        continue;
      }

      if (mipsolver.mipdata_->downlocks[col] == 0) {
        roundedpoint[col] = std::floor(std::min(point1[col], point2[col]) +
                                       mipsolver.mipdata_->feastol);
        continue;
      }

      double convexcomb = (1.0 - alpha) * point1[col] + alpha * point2[col];
      double intpoint2 = std::floor(point2[col] + 0.5);
      roundedpoint[col] = std::floor(convexcomb + 0.5);

      if (roundedpoint[col] == intpoint2) continue;

      reachedpoint2 = false;
      double tmpalpha = (roundedpoint[col] + 0.5 + mipsolver.mipdata_->feastol -
                         point1[col]) /
                        std::abs(point2[col] - point1[col]);
      if (tmpalpha < nextalpha && tmpalpha > alpha + 1e-2) nextalpha = tmpalpha;
    }

    if (tryRoundedPoint(worker, roundedpoint, solution_source)) return true;

    if (reachedpoint2) return false;

    alpha = nextalpha;
  }

  return false;
}

void HighsPrimalHeuristics::randomizedRounding(
    HighsMipWorker& worker, const std::vector<double>& relaxationsol) {
  if (relaxationsol.size() != static_cast<size_t>(mipsolver.numCol())) return;
  if (mipsolver.tree_only_) return;

  HighsDomain localdom = worker.getGlobalDomain();
  HighsRandom& randgen =
      mipsolver.mipdata_->parallelLockActive() ? worker.randgen : this->randgen;

  for (HighsInt i : intcols) {
    double intval;
    if (mipsolver.mipdata_->uplocks[i] == 0)
      intval = std::ceil(relaxationsol[i] - mipsolver.mipdata_->feastol);
    else if (mipsolver.mipdata_->downlocks[i] == 0)
      intval = std::floor(relaxationsol[i] + mipsolver.mipdata_->feastol);
    else
      intval = std::floor(relaxationsol[i] + randgen.real(0.1, 0.9));

    intval = std::min(localdom.col_upper_[i], intval);
    intval = std::max(localdom.col_lower_[i], intval);

    localdom.fixCol(i, intval, HighsDomain::Reason::branching());
    if (localdom.infeasible()) {
      localdom.conflictAnalysis(worker.getConflictPool(),
                                worker.getGlobalDomain(),
                                worker.getPseudocost());
      return;
    }
    localdom.propagate();
    if (localdom.infeasible()) {
      localdom.conflictAnalysis(worker.getConflictPool(),
                                worker.getGlobalDomain(),
                                worker.getPseudocost());
      return;
    }
  }

  if (mipsolver.mipdata_->integer_cols.size() !=
      static_cast<size_t>(mipsolver.numCol())) {
    // LP relaxation instantiation
    HighsLpRelaxation lprelax(mipsolver);
    lprelax.setStopIfStalled();
    lprelax.setMipWorker(worker);
    lprelax.setProfiling(mipsolver.profiling_);
    lprelax.loadModel();
    lprelax.setIterationLimit(
        std::max(int64_t{10000}, 2 * mipsolver.mipdata_->firstrootlpiters));
    lprelax.getLpSolver().changeColsBounds(0, mipsolver.numCol() - 1,
                                           localdom.col_lower_.data(),
                                           localdom.col_upper_.data());

    // check if only root presolve is allowed
    if (mipsolver.options_mip_->mip_root_presolve_only)
      lprelax.getLpSolver().setOptionValue("presolve", kHighsOffString);

    if (!mipsolver.options_mip_->mip_root_presolve_only &&
        (5 * intcols.size()) / mipsolver.numCol() >= 1) {
      // LP to solve is very much smaller, so use presolve rather than
      // the root basis
      lprelax.getLpSolver().setOptionValue("presolve", kHighsOnString);
    } else {
      lprelax.getLpSolver().setBasis(
          mipsolver.mipdata_->firstrootbasis,
          "HighsPrimalHeuristics::randomizedRounding");
    }

    HighsLpRelaxation::Status st = lprelax.resolveLp();

    if (st == HighsLpRelaxation::Status::kInfeasible) {
      std::vector<HighsInt> inds;
      std::vector<double> vals;
      double rhs;
      if (lprelax.computeDualInfProof(worker.getGlobalDomain(), inds, vals,
                                      rhs)) {
        HighsCutGeneration cutGen(lprelax, worker.getCutPool());
        cutGen.generateConflict(localdom, worker.getGlobalDomain(), inds, vals,
                                rhs);
      }

    } else if (HighsLpRelaxation::unscaledPrimalFeasible(st)) {
      addIncumbent(lprelax.getLpSolver().getSolution().col_value,
                   lprelax.getObjective(), kSolutionSourceRandomizedRounding,
                   worker);
    }
  } else {
    trySolution(localdom.col_lower_, kSolutionSourceRandomizedRounding, worker);
  }
}

void HighsPrimalHeuristics::shifting(HighsMipWorker& worker,
                                     const std::vector<double>& relaxationsol) {
  if (relaxationsol.size() != static_cast<size_t>(mipsolver.numCol())) return;

  std::vector<double> current_relax_solution = relaxationsol;
  HighsInt t = 0;
  const HighsLp& currentLp = *mipsolver.model_;
  // LP relaxation instantiation
  HighsLpRelaxation lprelax(worker.getLpRelaxation());
  lprelax.setStopIfStalled();
  lprelax.setMipWorker(worker);
  lprelax.setProfiling(mipsolver.profiling_);
  HighsRandom& randgen =
      mipsolver.mipdata_->parallelLockActive() ? worker.randgen : this->randgen;
  std::vector<std::pair<HighsInt, double>> current_fractional_integers =
      lprelax.getFractionalIntegers();
  std::vector<std::tuple<HighsInt, HighsInt, double>> current_infeasible_rows =
      mipsolver.mipdata_->getInfeasibleRows(current_relax_solution);
  size_t previous_infeasible_rows_size = current_infeasible_rows.size();
  bool hasInfeasibleConstraints = current_infeasible_rows.size() != 0;
  HighsInt iterationsWithoutReductions = 0;
  HighsInt maxIterationsWithoutReductions = 5;
  std::unordered_map<HighsInt, std::vector<HighsInt>> shift_iterations_set;
  std::vector<HighsInt> shifts;

  auto findPairByIndex = [](std::vector<std::pair<HighsInt, double>>& vec,
                            HighsInt k) {
    return std::find_if(
        vec.begin(), vec.end(),
        [k](const std::pair<HighsInt, double>& p) { return p.first == k; });
  };

  auto findShiftsByIndex =
      [](const std::unordered_map<HighsInt, std::vector<HighsInt>>& shifts,
         HighsInt k) -> std::vector<HighsInt> {
    auto it = shifts.find(k);
    if (it != shifts.end()) {
      return it->second;
    }
    return {};
  };

  while ((current_fractional_integers.size() > 0 || hasInfeasibleConstraints) &&
         iterationsWithoutReductions <= maxIterationsWithoutReductions &&
         t <= static_cast<HighsInt>(mipsolver.mipdata_->integer_cols.size())) {
    t++;
    bool fractionalIntegersReduced = false;
    iterationsWithoutReductions++;
    if (hasInfeasibleConstraints) {
      // find an infeasible row that has a non-zero coefficient a(row,col) where
      // col in currentFractInt
      bool fractionalIntegerFound = false;
      HighsInt rIndex = 0;
      while (!fractionalIntegerFound &&
             rIndex != static_cast<HighsInt>(current_infeasible_rows.size())) {
        HighsInt r = std::get<0>(current_infeasible_rows[rIndex]);
        HighsInt start = mipsolver.mipdata_->ARstart_[r];
        HighsInt end = mipsolver.mipdata_->ARstart_[r + 1];
        for (HighsInt jInd = start; jInd != end; ++jInd) {
          auto it = findPairByIndex(current_fractional_integers,
                                    mipsolver.mipdata_->ARindex_[jInd]);
          fractionalIntegerFound = it != current_fractional_integers.end();
          if (fractionalIntegerFound) break;
        }
        rIndex++;
      }
      HighsInt row_index = rIndex - 1;
      if (!fractionalIntegerFound) {
        // otherwise select a random infeasible row
        row_index = randgen.integer(current_infeasible_rows.size());
      }

      HighsInt row = std::get<0>(current_infeasible_rows[row_index]);
      HighsInt row_sense = std::get<1>(current_infeasible_rows[row_index]);
      double infeasibility = std::get<2>(current_infeasible_rows[row_index]);
      double score_min = kHighsInf;
      HighsInt j_min = std::numeric_limits<HighsInt>::max();
      double x_j_min = kHighsInf;
      double aij_min = 0.0;
      bool moveValueUp = false;
      HighsInt start = mipsolver.mipdata_->ARstart_[row];
      HighsInt end = mipsolver.mipdata_->ARstart_[row + 1];
      for (HighsInt jInd = start; jInd != end; ++jInd) {
        HighsInt j = mipsolver.mipdata_->ARindex_[jInd];

        // skip fixed variables
        if (currentLp.col_lower_[j] == currentLp.col_upper_[j]) continue;

        // lambda for finding best shift
        auto repair = [&findPairByIndex, &current_fractional_integers,
                       &findShiftsByIndex, &shift_iterations_set, &t,
                       &score_min, &j_min, &aij_min, &x_j_min,
                       &current_relax_solution, &moveValueUp](
                          HighsInt col, HighsInt direction, HighsInt row_sense,
                          HighsInt numLocks, double coef, double cost,
                          bool isMaximization, bool isInteger, bool isAtBound) {
          if ((row_sense < 0 || direction * coef > 0) &&
              (row_sense > 0 || direction * coef < 0))
            return;

          // skip variables at bounds
          if (isAtBound) return;

          // search for column
          auto it = findPairByIndex(current_fractional_integers, col);

          // add data
          bool found = it != current_fractional_integers.end();

          double score = kHighsInf;
          if (found) {
            score = -1.0 + 1.0 / static_cast<double>(numLocks + 1);
          } else {
            const auto& shifts = findShiftsByIndex(shift_iterations_set, col);
            if (shifts.empty())
              score = direction * (isMaximization ? -cost : cost);
            else {
              score = 0.0;
              for (double shift : shifts) {
                if (direction * shift > 0)
                  score += pow(1.1, direction * shift - t);
              }
            }
            if (isInteger) score += 1;
          }

          if (score < score_min) {
            score_min = score;
            j_min = col;
            aij_min = coef;
            x_j_min = current_relax_solution[col];
            moveValueUp = direction > 0;
          }
        };

        // repair with up-rounding
        repair(j, HighsInt{1}, row_sense, mipsolver.mipdata_->downlocks[j],
               mipsolver.mipdata_->ARvalue_[jInd], currentLp.col_cost_[j],
               mipsolver.orig_model_->sense_ == ObjSense::kMaximize,
               currentLp.integrality_[j] == HighsVarType::kInteger,
               std::abs(currentLp.col_upper_[j] - current_relax_solution[j]) <=
                   mipsolver.mipdata_->feastol);

        // repair with down-rounding
        repair(j, HighsInt{-1}, row_sense, mipsolver.mipdata_->uplocks[j],
               mipsolver.mipdata_->ARvalue_[jInd], currentLp.col_cost_[j],
               mipsolver.orig_model_->sense_ == ObjSense::kMaximize,
               currentLp.integrality_[j] == HighsVarType::kInteger,
               std::abs(current_relax_solution[j] - currentLp.col_lower_[j]) <=
                   mipsolver.mipdata_->feastol);
      }

      if (j_min != std::numeric_limits<HighsInt>::max()) {
        // Update current_fractional_integers
        auto it = findPairByIndex(current_fractional_integers, j_min);
        if (it != current_fractional_integers.end()) {
          current_fractional_integers.erase(it);
          fractionalIntegersReduced = true;
        }
        // Update current_relax_solution and shift_iterations_set (for not
        // fractional integers)
        if (moveValueUp) {
          if (fractionalIntegersReduced) {
            current_relax_solution[j_min] =
                std::ceil(x_j_min - mipsolver.mipdata_->feastol);
          } else {
            if (currentLp.integrality_[j_min] == HighsVarType::kInteger) {
              // variable is integer and not at the upper bound, so increment
              // by 1.
              current_relax_solution[j_min] = x_j_min + 1.0;
            } else {
              current_relax_solution[j_min] = std::min(
                  x_j_min + infeasibility / std::abs(aij_min),
                  currentLp.col_upper_[j_min] + mipsolver.mipdata_->feastol);
            }
            shift_iterations_set[j_min].push_back(t);
          }
        } else {
          if (fractionalIntegersReduced) {
            current_relax_solution[j_min] =
                std::floor(x_j_min + mipsolver.mipdata_->feastol);
          } else {
            if (currentLp.integrality_[j_min] == HighsVarType::kInteger) {
              // variable is integer and not at the lower bound, so decrement
              // by 1.
              current_relax_solution[j_min] = x_j_min - 1.0;
            } else {
              current_relax_solution[j_min] = std::max(
                  x_j_min - infeasibility / std::abs(aij_min),
                  currentLp.col_lower_[j_min] - mipsolver.mipdata_->feastol);
            }

            shift_iterations_set[j_min].push_back(-t);
          }
        }
      }
    } else {
      double xi_max = -1;
      double delta_c_min = kHighsInf;
      HighsInt pind_j_min = std::numeric_limits<HighsInt>::max();
      HighsInt j_min = std::numeric_limits<HighsInt>::max();
      double x_j_min = kHighsInf;
      HighsInt sigma = 0;
      for (HighsInt i = 0;
           i != static_cast<HighsInt>(current_fractional_integers.size());
           ++i) {
        std::pair<HighsInt, double> it = current_fractional_integers[i];
        HighsInt col = it.first;
        assert(col >= 0);
        assert(col < mipsolver.numCol());

        auto isBetter = [&currentLp, &it, &xi_max, &delta_c_min, &pind_j_min,
                         &j_min, &x_j_min, &sigma,
                         &i](double col, double xi, double roundedval,
                             HighsInt direction) {
          double c_min = currentLp.col_cost_[col] * (roundedval - it.second);
          if (xi > xi_max || (xi == xi_max && c_min < delta_c_min)) {
            xi_max = xi;
            delta_c_min = c_min;
            pind_j_min = i;
            j_min = col;
            x_j_min = roundedval;
            sigma = direction;
          }
        };

        isBetter(col, mipsolver.mipdata_->uplocks[col],
                 std::floor(it.second + mipsolver.mipdata_->feastol),
                 HighsInt{-1});
        isBetter(col, mipsolver.mipdata_->downlocks[col],
                 std::ceil(it.second - mipsolver.mipdata_->feastol),
                 HighsInt{1});
      }
      if (sigma != 0) {
        current_relax_solution[j_min] = x_j_min;
      }
      if (pind_j_min != std::numeric_limits<HighsInt>::max()) {
        current_fractional_integers.erase(current_fractional_integers.begin() +
                                          pind_j_min);
        fractionalIntegersReduced = true;
      }
    }
    current_infeasible_rows =
        mipsolver.mipdata_->getInfeasibleRows(current_relax_solution);
    hasInfeasibleConstraints = current_infeasible_rows.size() != 0;
    if (current_infeasible_rows.size() < previous_infeasible_rows_size ||
        fractionalIntegersReduced)
      iterationsWithoutReductions = 0;
    previous_infeasible_rows_size = current_infeasible_rows.size();
  }
  // re-check for feasibility and add incumbent
  if (hasInfeasibleConstraints) {
    tryRoundedPoint(worker, current_relax_solution, kSolutionSourceShifting);
  } else {
    if (current_fractional_integers.size() > 0) {
      ziRound(worker, current_relax_solution);
    } else {
      trySolution(current_relax_solution, kSolutionSourceShifting, worker);
    }
  }
}

void HighsPrimalHeuristics::ziRound(HighsMipWorker& worker,
                                    const std::vector<double>& relaxationsol) {
  // if (mipsolver.submip) return;
  if (relaxationsol.size() != static_cast<size_t>(mipsolver.numCol())) return;

  std::vector<double> current_relax_solution = relaxationsol;

  auto zi = [this](double x) {
    return std::min(std::ceil(x - mipsolver.mipdata_->feastol) - x,
                    x - std::floor(x + mipsolver.mipdata_->feastol));
  };

  // auto localdom = mipsolver.mipdata_->getDomain();

  HighsCDouble zi_total = 0.0;
  for (HighsInt i : intcols) {
    zi_total += zi(current_relax_solution[i]);
  }

  if (zi_total <= mipsolver.mipdata_->feastol) return;

  const HighsLp& currentLp = *mipsolver.model_;

  std::vector<double> rowActivities;
  std::vector<double> XrowLower;
  std::vector<double> XrowUpper;
  rowActivities.resize(currentLp.num_row_);
  XrowLower.resize(currentLp.num_row_);
  XrowUpper.resize(currentLp.num_row_);

  HighsInt loop_count = 0;
  HighsInt max_loop_count = 5;
  HighsCDouble previous_zi_total;
  HighsCDouble improvement_in_feasibility = kHighsInf;

  while (zi_total > mipsolver.mipdata_->feastol &&
         improvement_in_feasibility > mipsolver.mipdata_->feastol &&
         loop_count <= max_loop_count) {
    previous_zi_total = zi_total;
    loop_count++;

    if (currentLp.num_row_ > 0)
      getLpRowBounds(currentLp, 0, currentLp.num_row_ - 1, XrowLower.data(),
                     XrowUpper.data());

    for (HighsInt j : intcols) {
      double relax_solution = current_relax_solution[j];
      if (fractionality(relax_solution) <= mipsolver.mipdata_->feastol)
        continue;

      rowActivities.assign(currentLp.num_row_, 0.0);
      calculateRowValuesQuad(currentLp, current_relax_solution, rowActivities);

      double min_row_ratio_for_upper = kHighsInf;
      double min_row_ratio_for_lower = kHighsInf;

      for (HighsInt el = currentLp.a_matrix_.start_[j];
           el < currentLp.a_matrix_.start_[j + 1]; el++) {
        HighsInt i = currentLp.a_matrix_.index_[el];
        double aij = currentLp.a_matrix_.value_[el];

        double slack_upper = XrowUpper[i] - rowActivities[i];
        double slack_lower = rowActivities[i] - XrowLower[i];
        min_row_ratio_for_upper =
            std::min(min_row_ratio_for_upper,
                     (aij > 0 ? slack_upper : -slack_lower) / aij);
        min_row_ratio_for_lower =
            std::min(min_row_ratio_for_lower,
                     (aij > 0 ? slack_lower : -slack_upper) / aij);
      }

      double upper_bound = std::min(currentLp.col_upper_[j] - relax_solution,
                                    min_row_ratio_for_upper);
      double lower_bound = std::min(relax_solution - currentLp.col_lower_[j],
                                    min_row_ratio_for_lower);

      auto performUpdates = [&](HighsInt col, double change) {
        double old_relax_solution = current_relax_solution[col];
        current_relax_solution[col] += change;
        zi_total =
            zi_total - zi(old_relax_solution) + zi(current_relax_solution[col]);
      };

      if (std::abs(zi(relax_solution + upper_bound) -
                   zi(relax_solution - lower_bound)) <=
              mipsolver.mipdata_->feastol &&
          zi(relax_solution + upper_bound) < zi(relax_solution)) {
        double XcolCost = currentLp.col_cost_[j];
        bool ubObjChangeSmaller = XcolCost * (relax_solution + upper_bound) <=
                                  XcolCost * (relax_solution - lower_bound);
        bool isMinimization = currentLp.sense_ == ObjSense::kMinimize;
        if ((isMinimization && ubObjChangeSmaller) ||
            (!isMinimization && !ubObjChangeSmaller)) {
          performUpdates(j, upper_bound);
        } else {
          performUpdates(j, -lower_bound);
        }
      } else if (zi(relax_solution + upper_bound) <
                     zi(relax_solution - lower_bound) &&
                 zi(relax_solution + upper_bound) < zi(relax_solution)) {
        performUpdates(j, upper_bound);
      } else if (zi(relax_solution + upper_bound) >
                     zi(relax_solution - lower_bound) &&
                 zi(relax_solution - lower_bound) < zi(relax_solution)) {
        performUpdates(j, -lower_bound);
      }
    }
    improvement_in_feasibility = previous_zi_total - zi_total;
  }
  // re-check for feasibility and add incumbent
  trySolution(current_relax_solution, kSolutionSourceZiRound, worker);
}

void HighsPrimalHeuristics::rootDiving(HighsMipWorker& worker) {
  // Diving in the LP relaxation (Berthold, Primal heuristics for mixed integer
  // programs, 2006; Achterberg, Constraint integer programming, 2007, Section
  // 9.2). All fractional columns are rounded up, those closest to the integer
  // above first. In models with fixed charges, open or build decisions and
  // set partitioning rows, rounding up keeps the rest feasible, whereas
  // rounding to nearest closes nearly everything, as the relaxation uses only
  // small fractions of the decisions that it needs
  if (worker.getGlobalDomain().infeasible()) return;
  constexpr HighsInt kMaxBacktracks = 30;
  // As many simplex iterations as so far. The iterations of an IPM and the
  // pivots of its crossover are much cheaper, so they don't count
  const int64_t ipm_iterations =
      mipsolver.mipdata_->total_ipm_crossover_iterations;
  const int64_t simplex_iterations =
      mipsolver.mipdata_->total_lp_iterations - ipm_iterations;
  const int64_t max_lp_iterations =
      std::max(int64_t{10000}, simplex_iterations);
  const double feastol = mipsolver.mipdata_->feastol;

  HighsPseudocost pscost(worker.getPseudocost());
  HighsSearch heur(worker, pscost);
  HighsDomain& localdom = heur.getLocalDomain();
  heur.setHeuristic(true);

  HighsLpRelaxation heurlp(worker.getLpRelaxation());
  heurlp.setStopIfStalled();
  heurlp.setMipWorker(worker);
  heurlp.setProfiling(mipsolver.profiling_);
  // only use the global upper limit as LP limit so that dual proofs are valid
  heurlp.setObjectiveLimit(worker.upper_limit);
  heurlp.setAdjustSymmetricBranchingCol(false);
  heur.setLpRelaxation(&heurlp);
  heurlp.getLpSolver().changeColsBounds(0, mipsolver.numCol() - 1,
                                        localdom.col_lower_.data(),
                                        localdom.col_upper_.data());
  localdom.clearChangedCols();
  heur.createNewNode();

  const double old_upper_limit = worker.upper_limit;
  std::vector<std::pair<double, HighsInt>> candidates;
  HighsInt num_backtracks = 0;
  HighsInt num_lps = 0;
  // Stop at any limit, user interrupt or termination of the MIP, also when
  // backtracking
  while (!heur.checkLimits()) {
    ++num_lps;
    heur.evaluateNode();
    if (heur.currentNodePruned()) {
      // Pruned by a new solution, by infeasibility or by the objective
      if (worker.upper_limit < old_upper_limit ||
          worker.getGlobalDomain().infeasible() ||
          ++num_backtracks > kMaxBacktracks || !heur.backtrack())
        break;
      continue;
    }
    if (heur.getLocalLpIterations() > max_lp_iterations) break;

    candidates.clear();
    for (const auto& fracint : heurlp.getFractionalIntegers())
      candidates.emplace_back(std::ceil(fracint.second) - fracint.second,
                              fracint.first);
    pdqsort(candidates.begin(), candidates.end());
    // Round several columns between two LPs as long as the total change is
    // small
    double change = 0.0;
    HighsInt num_branched = 0;
    for (const auto& candidate : candidates) {
      const HighsInt col = candidate.second;
      const double fracval = heurlp.getSolution().col_value[col];
      const double value = std::ceil(fracval - feastol);
      // Propagation may have changed the bounds since the LP was solved
      if (value > localdom.col_upper_[col] || value <= localdom.col_lower_[col])
        continue;
      ++num_branched;
      heur.branchUpwards(col, value, fracval);
      localdom.propagate();
      if (localdom.infeasible()) {
        localdom.conflictAnalysis(worker.getConflictPool(),
                                  worker.getGlobalDomain(),
                                  worker.getPseudocost());
        break;
      }
      change += candidate.first;
      if (change >= 0.5) break;
    }
    if (num_branched == 0) break;
    heurlp.flushDomain(localdom);
  }
  worker.getHeurLpIterations() += heur.getLocalLpIterations();
  if (!mipsolver.submip)
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Root dive ended: %" HIGHSINT_FORMAT
                 " LPs, %lld iterations of at most %lld (before it %lld "
                 "simplex, %lld IPM and crossover iterations)\n",
                 num_lps, static_cast<long long>(heur.getLocalLpIterations()),
                 static_cast<long long>(max_lp_iterations),
                 static_cast<long long>(simplex_iterations),
                 static_cast<long long>(ipm_iterations));
}

bool HighsPrimalHeuristics::oneOpt(HighsMipWorker& worker) {
  // 1-opt (Achterberg, Constraint integer programming, 2007, Section 9.3)
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  if (mipdata.incumbent.empty()) return false;
  std::vector<double> solution = mipdata.incumbent;
  const HighsLp& lp = *mipsolver.model_;
  std::vector<double> activity(lp.num_row_);
  for (HighsInt row = 0; row < lp.num_row_; ++row) {
    HighsCDouble sum = 0.0;
    for (HighsInt k = mipdata.ARstart_[row]; k < mipdata.ARstart_[row + 1]; ++k)
      sum += mipdata.ARvalue_[k] * solution[mipdata.ARindex_[k]];
    activity[row] = double(sum);
  }

  // The largest integral step that improves the objective: 0 if none
  auto improvingStep = [&](const HighsInt col) {
    const double direction = lp.col_cost_[col] > 0 ? -1.0 : 1.0;
    double step = direction > 0 ? lp.col_upper_[col] - solution[col]
                                : solution[col] - lp.col_lower_[col];
    for (HighsInt k = lp.a_matrix_.start_[col];
         k < lp.a_matrix_.start_[col + 1] && step > 0.5; ++k) {
      const HighsInt row = lp.a_matrix_.index_[k];
      const double change = direction * lp.a_matrix_.value_[k];
      const double room = change > 0 ? lp.row_upper_[row] - activity[row]
                                     : activity[row] - lp.row_lower_[row];
      step = std::min(step, std::max(room, 0.0) / std::fabs(change));
    }
    // An unbounded step belongs to an unbounded relaxation
    if (step >= kHighsInf) return 0.0;
    return direction * std::floor(step + mipdata.epsilon);
  };

  std::vector<std::pair<double, HighsInt>> candidates;
  for (const HighsInt col : mipdata.integer_cols) {
    if (lp.col_cost_[col] == 0.0) continue;
    const double step = improvingStep(col);
    if (step != 0.0) candidates.emplace_back(lp.col_cost_[col] * step, col);
  }
  if (candidates.empty()) return false;
  pdqsort(candidates.begin(), candidates.end());

  HighsInt num_moved = 0;
  for (const auto& candidate : candidates) {
    const HighsInt col = candidate.second;
    const double step = improvingStep(col);
    if (step == 0.0) continue;
    ++num_moved;
    solution[col] = std::round(solution[col] + step);
    for (HighsInt k = lp.a_matrix_.start_[col];
         k < lp.a_matrix_.start_[col + 1]; ++k)
      activity[lp.a_matrix_.index_[k]] += step * lp.a_matrix_.value_[k];
  }
  const double old_upper_bound = mipdata.upper_bound;
  trySolution(solution, kSolutionSourceHeuristic, worker);
  if (!mipsolver.submip)
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "1-opt: %d columns moved, objective improved by %g\n",
                 int(num_moved), old_upper_bound - mipdata.upper_bound);
  return mipdata.upper_bound < old_upper_bound;
}

bool HighsPrimalHeuristics::solveFixedLp(HighsMipWorker& worker,
                                         const HighsDomain& domain,
                                         const int solution_source,
                                         std::vector<double>* reduced_costs) {
  const HighsOptions& mip_options = *mipsolver.options_mip_;
  HighsLp lp = *mipsolver.model_;
  lp.integrality_.clear();
  lp.offset_ = 0;
  lp.col_lower_ = domain.col_lower_;
  lp.col_upper_ = domain.col_upper_;
  Highs highs;
  highs.setOptionValue("output_flag", false);
  highs.setOptionValue("threads", mip_options.threads);
  highs.setProfiling(mipsolver.profiling_);
  // Simplex for the reduced costs of a small LP
  if (!reduced_costs || lp.num_row_ >= mip_options.mip_ipm_min_lp_rows)
    highs.setOptionValue("solver", useHipo(mip_options, kMipIpmSolverString, lp)
                                       ? kHipoString
                                       : kIpxString);
  // No basis is needed, so no crossover
  highs.setOptionValue("run_crossover", kHighsOffString);
  highs.setOptionValue("small_matrix_value", mip_options.small_matrix_value);
  highs.setOptionValue(
      "time_limit",
      std::max(mip_options.time_limit - mipsolver.timer_.read(), 0.0));
  highs.passModel(std::move(lp));
  mipsolver.mipdata_->forwardInterruptToInnerLp(highs, /*may_poll=*/true);
  highs.optimizeLp();
  const HighsInfo& info = highs.getInfo();
  highsLogDev(mip_options.log_options, HighsLogType::kInfo,
              "Fixed LP: status %s, objective %.4f, max primal infeasibility "
              "%.2g, %d IPM iterations, %.1fs\n",
              highs.modelStatusToString(highs.getModelStatus()).c_str(),
              info.objective_function_value + mipsolver.model_->offset_,
              info.max_primal_infeasibility, int(info.ipm_iteration_count),
              highs.getRunTime());
  if (reduced_costs) {
    worker.getHeurLpIterations() +=
        std::max(HighsInt{0}, info.simplex_iteration_count) +
        std::max(HighsInt{0}, info.ipm_iteration_count);
    if (highs.getModelStatus() == HighsModelStatus::kOptimal &&
        highs.getSolution().dual_valid)
      *reduced_costs = highs.getSolution().col_dual;
    else
      reduced_costs->clear();
  }
  if (info.primal_solution_status != kSolutionStatusFeasible) return false;
  addIncumbent(highs.getSolution().col_value, info.objective_function_value,
               solution_source, worker);
  return true;
}

bool HighsPrimalHeuristics::roundAndComplete(HighsMipWorker& worker,
                                             HighsDomain& localdom,
                                             const int64_t max_lp_iterations) {
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double old_upper_bound = mipdata.upper_bound;
  HighsLpRelaxation heurlp(worker.getLpRelaxation());
  heurlp.setStopIfStalled();
  heurlp.setMipWorker(worker);
  heurlp.setProfiling(mipsolver.profiling_);
  heurlp.setObjectiveLimit(worker.upper_limit);
  heurlp.setAdjustSymmetricBranchingCol(false);
  heurlp.setIterationLimit(
      HighsInt(std::min(max_lp_iterations, int64_t{kHighsIInf})));
  const int64_t start_iterations = heurlp.getNumLpIterations();
  heurlp.flushDomain(localdom);
  const HighsLpRelaxation::Status status = heurlp.resolveLp(&localdom);
  const int64_t lp_iterations = heurlp.getNumLpIterations() - start_iterations;
  worker.getHeurLpIterations() += lp_iterations;
  highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
              "Neighbourhood LP: status %d, objective %.4f, %d fractional, "
              "%lld iterations\n",
              int(status), heurlp.getObjective() + mipsolver.model_->offset_,
              int(heurlp.getFractionalIntegers().size()),
              (long long)lp_iterations);
  if (localdom.infeasible() || !heurlp.scaledOptimal(status)) return false;
  const std::vector<double> lpsol = heurlp.getSolution().col_value;
  // The first trial may replace the incumbent
  const std::vector<double> incumbent = mipdata.incumbent;

  std::vector<std::pair<double, HighsInt>> order;
  for (const HighsInt col : mipdata.integer_cols)
    if (!localdom.isFixed(col))
      order.emplace_back(std::fabs(lpsol[col] - std::round(lpsol[col])), col);
  pdqsort(order.begin(), order.end());

  // Rows that tie a refuted column to the columns that may have caused it
  constexpr HighsInt kMaxRepairRowLength = 100;
  constexpr HighsInt kMaxRepair = 20;
  const HighsSparseMatrix& matrix = mipsolver.model_->a_matrix_;
  // The incumbent value wherever the LP solution is fractional: rounding to the
  // nearest value is seldom feasible
  // Columns that take their incumbent value before all the others. No column
  // of this set can be refuted, since the incumbent is feasible, so each
  // repair adds a column
  std::vector<uint8_t> keep_incumbent(mipsolver.numCol(), 0);
  bool complete = false;
  bool feasible = false;
  HighsInt repair = 0;
  HighsInt num_refuted = 0;
  for (; repair <= kMaxRepair && !complete; ++repair) {
    HighsDomain domain = localdom;
    auto fixColumn = [&](const HighsInt col, double value) {
      if (domain.isFixed(col)) return true;
      value = std::min(std::max(std::round(value), domain.col_lower_[col]),
                       domain.col_upper_[col]);
      domain.fixCol(col, value, HighsDomain::Reason::branching());
      domain.propagate();
      if (!domain.infeasible()) return true;
      domain.backtrack();
      domain.propagate();
      return false;
    };
    for (const auto& entry : order)
      if (keep_incumbent[entry.second])
        fixColumn(entry.second, incumbent[entry.second]);
    std::vector<HighsInt> refuted;
    for (const auto& entry : order) {
      if (domain.infeasible()) break;
      const HighsInt col = entry.second;
      const double value =
          entry.first <= mipdata.feastol ? lpsol[col] : incumbent[col];
      // A refuted value leaves the other one of a binary column
      if (!fixColumn(col, value) && !domain.infeasible() &&
          !fixColumn(col, incumbent[col]) && !domain.infeasible() &&
          !fixColumn(col, domain.col_lower_[col] + domain.col_upper_[col] -
                              incumbent[col]))
        refuted.push_back(col);
      if (domain.infeasible()) refuted.push_back(col);
    }
    num_refuted += refuted.size();
    if (refuted.empty()) {
      complete = !domain.infeasible();
      // Nothing to gain from the integer values of the incumbent
      const bool changed =
          complete &&
          std::any_of(order.begin(), order.end(),
                      [&](const std::pair<double, HighsInt>& e) {
                        return std::fabs(domain.col_lower_[e.second] -
                                         mipdata.incumbent[e.second]) >
                               mipdata.feastol;
                      });
      if (changed)
        feasible = solveFixedLp(worker, domain, kSolutionSourceHeuristic);
      break;
    }
    for (const HighsInt col : refuted) {
      keep_incumbent[col] = 1;
      for (HighsInt el = matrix.start_[col]; el < matrix.start_[col + 1];
           ++el) {
        const HighsInt row = matrix.index_[el];
        const HighsInt start = mipdata.ARstart_[row];
        const HighsInt end = mipdata.ARstart_[row + 1];
        if (end - start > kMaxRepairRowLength) continue;
        for (HighsInt k = start; k < end; ++k)
          keep_incumbent[mipdata.ARindex_[k]] = 1;
      }
    }
    }
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "Rounding: %d columns, %d repairs, %d refuted, "
                "%s\n",
                int(order.size()), int(repair), int(num_refuted),
                feasible   ? "feasible"
                : complete ? "infeasible or unchanged"
                           : "not complete");
    return mipdata.upper_bound < old_upper_bound;
}

void HighsPrimalHeuristics::rootImprovement(
    HighsMipWorker& worker, const std::vector<double>& relaxationsol) {
  // RINS (Danna, Rothberg, Le Pape, Exploring relaxation induced neighborhoods
  // to improve MIP solutions, 2005) with the first LP relaxation: one rounding
  // of the neighbourhood and then sub-MIPs
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  constexpr double kMinFixingRate = 0.3;
  constexpr int64_t kMaxSubMipLpIterations = 50000;
  const int64_t max_lp_iterations =
      std::max(int64_t{20000}, int64_t{mipsolver.numRow()});
  oneOpt(worker);
  for (HighsInt pass = 0;
       pass < mipsolver.options_mip_->mip_heuristic_root_improvement; ++pass) {
    if (worker.getGlobalDomain().infeasible() || mipdata.checkLimits()) return;
    HighsDomain localdom = worker.getGlobalDomain();
    HeuristicNeighbourhood neighbourhood(mipsolver, localdom);
    for (const HighsInt col : mipdata.integer_cols) {
      if (localdom.isFixed(col)) continue;
      const double value = std::round(mipdata.incumbent[col]);
      if (std::fabs(relaxationsol[col] - value) > mipdata.feastol) continue;
      if (value < localdom.col_lower_[col] || value > localdom.col_upper_[col])
        continue;
      localdom.fixCol(col, value, HighsDomain::Reason::branching());
      if (localdom.infeasible()) return;
    }
    localdom.propagate();
    if (localdom.infeasible()) return;
    const double fixing_rate = neighbourhood.getFixingRate();
    if (fixing_rate < kMinFixingRate) return;
    const double old_upper_bound = mipdata.upper_bound;
    const double start_time = mipsolver.timer_.read();
    if (pass == 0) {
      roundAndComplete(worker, localdom, max_lp_iterations);
    } else {
      const std::vector<double> start = mipdata.incumbent;
      solveSubMip(worker, *mipsolver.model_, HighsBasis(), fixing_rate,
                  localdom.col_lower_, localdom.col_upper_, 5000, 5000,
                  kHighsIInf, kMaxSubMipLpIterations, &start);
    }
    // The time is only printed
    highsLogUser(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                 "Root improvement %d (%s): %.1f%% of the integer columns "
                 "fixed, objective improved by %g, %.1fs\n",
                 int(pass), pass == 0 ? "rounding" : "sub-MIP",
                 100 * fixing_rate, old_upper_bound - mipdata.upper_bound,
                 mipsolver.timer_.read() - start_time);
    if (pass > 0 && mipdata.upper_bound >= old_upper_bound) return;
  }
}

// Share of the integer columns that is free in the first sub-MIP of
// groupSearch, and the smallest share
constexpr double kGroupSearchStartShare = 0.045;
constexpr double kGroupSearchMinShare = 0.0045;
// but at least this number, or half of the integer columns
constexpr double kGroupSearchMinCols = 100;

void HighsPrimalHeuristics::setupGroups() {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const std::vector<HighsInt>& integer_cols = mipdata.integer_cols;
  const HighsInt num_int = integer_cols.size();
  group_search = GroupSearch();
  group_search.size =
      std::min(std::max(kGroupSearchStartShare * num_int, kGroupSearchMinCols),
               0.5 * num_int);
  const HighsInt max_group_size =
      std::max(HighsInt{1}, HighsInt(0.5 * group_search.size));

  // Connected components (disjoint sets) with a limit on the row length.
  // Components that are too large are split again with a smaller limit
  std::vector<HighsInt> parent(mipsolver.numCol(), -1);
  std::vector<HighsInt> open = integer_cols;
  auto find = [&](HighsInt col) {
    while (parent[col] != col) {
      parent[col] = parent[parent[col]];
      col = parent[col];
    }
    return col;
  };
  std::vector<HighsInt> count(mipsolver.numCol(), 0);
  std::vector<std::pair<HighsInt, HighsInt>> assigned;
  for (const HighsInt max_row_length : {8, 4, 2, 1}) {
    if (open.empty()) break;
    std::fill(parent.begin(), parent.end(), -1);
    for (const HighsInt col : open) parent[col] = col;
    for (HighsInt row = 0; row < mipsolver.numRow(); ++row) {
      const HighsInt start = mipdata.ARstart_[row];
      const HighsInt end = mipdata.ARstart_[row + 1];
      if (end - start > max_row_length) continue;
      HighsInt first = -1;
      for (HighsInt k = start; k < end; ++k) {
        const HighsInt col = mipdata.ARindex_[k];
        if (parent[col] < 0) continue;
        if (first < 0)
          first = find(col);
        else
          parent[find(col)] = first;
      }
    }
    for (const HighsInt col : open) ++count[find(col)];
    std::vector<HighsInt> still_open;
    for (const HighsInt col : open) {
      const HighsInt root = find(col);
      if (count[root] <= max_group_size)
        assigned.emplace_back(root, col);
      else
        still_open.push_back(col);
    }
    for (const HighsInt col : open) count[col] = 0;
    // A root is in one component per limit, and its columns leave together
    open = std::move(still_open);
  }
  pdqsort(assigned.begin(), assigned.end());
  for (size_t i = 0; i < assigned.size(); ++i) {
    if (i == 0 || assigned[i].first != assigned[i - 1].first)
      group_search.start.push_back(HighsInt(i));
    group_search.cols.push_back(assigned[i].second);
  }
  group_search.tried.assign(group_search.start.size(), 0);
  group_search.start.push_back(HighsInt(assigned.size()));
}

bool HighsPrimalHeuristics::scoreGroups(HighsMipWorker& worker) {
  const HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const std::vector<double> incumbent = mipdata.incumbent;
  HighsDomain domain = worker.getGlobalDomain();
  for (const HighsInt col : mipdata.integer_cols) {
    if (domain.isFixed(col)) continue;
    const double value = std::round(incumbent[col]);
    if (value < domain.col_lower_[col] || value > domain.col_upper_[col])
      return false;
    domain.fixCol(col, value, HighsDomain::Reason::branching());
    if (domain.infeasible()) return false;
  }
  std::vector<double> reduced_costs;
  // The domain is not propagated: that would move the reduced costs of the
  // integer columns to the bounds of other columns
  solveFixedLp(worker, domain, kSolutionSourceHeuristic, &reduced_costs);
  if (reduced_costs.empty()) return false;

  const HighsDomain& global = worker.getGlobalDomain();
  const std::vector<double>& lpsol = mipdata.firstlpsol;
  const HighsInt num_group = group_search.tried.size();
  for (std::vector<double>& score : group_search.score)
    score.assign(num_group, 0.0);
  for (HighsInt g = 0; g < num_group; ++g) {
    double best = -kHighsInf;
    double sum = 0.0;
    for (HighsInt k = group_search.start[g]; k < group_search.start[g + 1];
         ++k) {
      const HighsInt col = group_search.cols[k];
      if (global.isFixed(col)) continue;
      const double value = std::round(incumbent[col]);
      const double reduced_cost = reduced_costs[col];
      // Decrease of the objective per unit of a possible change
      if (value < global.col_upper_[col]) best = std::max(best, -reduced_cost);
      if (value > global.col_lower_[col]) best = std::max(best, reduced_cost);
      // Decrease for the change to the LP value
      sum -= reduced_cost * (lpsol[col] - value);
    }
    group_search.score[0][g] = best;
    group_search.score[1][g] = sum;
  }
  std::fill(group_search.tried.begin(), group_search.tried.end(), 0);
  group_search.done.clear();
  group_search.scored_objective = mipdata.upper_bound;
  return true;
}

void HighsPrimalHeuristics::groupSearch(HighsMipWorker& worker) {
  // Adaptive large neighbourhood search (Hendel, Adaptive large neighborhood
  // search for mixed integer programming, 2022) over groups of columns
  HighsMipSolverData& mipdata = *mipsolver.mipdata_;
  const double effort =
      mipsolver.options_mip_->mip_heuristic_group_search_effort;
  if (effort <= 0 || mipsolver.submip || mipdata.parallelLockActive() ||
      mipdata.incumbent.empty())
    return;
  constexpr double kMaxRelGap = 0.05;
  constexpr int64_t kMaxSubMipLpIterations = 100000;
  constexpr HighsInt kMinIntegerCols = 20;
  // The LPs of a sub-MIP that the interior point method solves have few
  // iterations, but each sub-MIP has work that depends on the size
  const int64_t submip_work = mipsolver.numRow() / 50;
  GroupSearch& s = group_search;

  auto remaining = [&]() {
    const double other_iterations = double(
        std::max(int64_t{0}, mipdata.total_lp_iterations - s.lp_iterations));
    return int64_t(effort *
                   (other_iterations + 2.0 * mipsolver.numRow() + 10000)) -
           s.lp_iterations;
  };

  while (remaining() > submip_work) {
    if (worker.getGlobalDomain().infeasible() || mipdata.checkLimits()) return;
    const double gap = mipdata.upper_bound - mipdata.lower_bound;
    if (gap <= mipdata.feastol ||
        gap > kMaxRelGap *
                  std::fabs(mipdata.upper_bound + mipsolver.model_->offset_))
      return;
    if (s.start.empty()) setupGroups();
    const HighsInt num_int = s.cols.size();
    if (num_int < kMinIntegerCols ||
        mipdata.firstlpsol.size() != size_t(mipsolver.numCol()))
      return;
    if (mipdata.upper_bound != s.scored_objective) {
      const int64_t start_iterations = worker.getHeurLpIterations();
      const bool ok = scoreGroups(worker);
      s.lp_iterations +=
          worker.getHeurLpIterations() - start_iterations + submip_work;
      flushStatistics(*const_cast<HighsMipSolver*>(&mipsolver), worker);
      if (!ok) return;
      continue;
    }

    // The rule with the largest upper confidence bound on its reward
    HighsInt rule = 0;
    HighsInt num_submip = 0;
    for (const HighsInt n : s.num_submip) num_submip += n;
    double best_bound = -1;
    for (HighsInt r = 0; r < GroupSearch::kNumRule; ++r) {
      const double bound =
          s.num_submip[r] == 0
              ? kHighsInf
              : s.reward[r] / s.num_submip[r] +
                    std::sqrt(0.5 * std::log(num_submip + 1.0) /
                              s.num_submip[r]);
      if (bound > best_bound) {
        best_bound = bound;
        rule = r;
      }
    }

    // Groups that were free less often for this incumbent first
    const HighsInt num_group = s.tried.size();
    std::vector<HighsInt> order(num_group);
    std::iota(order.begin(), order.end(), 0);
    std::vector<uint8_t> is_free(num_group);
    HighsInt num_free = 0;
    bool is_new = false;
    constexpr HighsInt kMaxTrial = 50;
    for (HighsInt trial = 0; trial < kMaxTrial && !is_new; ++trial) {
      pdqsort(order.begin(), order.end(), [&](HighsInt a, HighsInt b) {
        return std::make_tuple(s.tried[a], -s.score[rule][a], a) <
               std::make_tuple(s.tried[b], -s.score[rule][b], b);
      });
      std::fill(is_free.begin(), is_free.end(), 0);
      num_free = 0;
      for (const HighsInt g : order) {
        const HighsInt group_size = s.start[g + 1] - s.start[g];
        if (num_free > 0 && num_free + group_size > s.size) continue;
        is_free[g] = 1;
        num_free += group_size;
        if (num_free > 0.9 * s.size) break;
      }
      is_new = s.done
                   .insert(HighsHashHelpers::vector_hash(is_free.data(),
                                                         is_free.size()))
                   .second;
      for (HighsInt g = 0; g < num_group; ++g) s.tried[g] += is_free[g];
    }
    if (!is_new) return;

    HighsDomain localdom = worker.getGlobalDomain();
    HeuristicNeighbourhood neighbourhood(mipsolver, localdom);
    for (HighsInt g = 0; g < num_group; ++g) {
      if (is_free[g]) continue;
      for (HighsInt k = s.start[g]; k < s.start[g + 1]; ++k) {
        const HighsInt col = s.cols[k];
        if (localdom.isFixed(col)) continue;
        const double value = std::round(mipdata.incumbent[col]);
        if (value < localdom.col_lower_[col] ||
            value > localdom.col_upper_[col])
          continue;
        localdom.fixCol(col, value, HighsDomain::Reason::branching());
        if (localdom.infeasible()) return;
      }
    }
    localdom.propagate();
    if (localdom.infeasible()) return;

    const double fixing_rate = neighbourhood.getFixingRate();
    const double old_upper_bound = mipdata.upper_bound;
    const std::vector<double> start = mipdata.incumbent;
    SubMipResult result;
    solveSubMip(worker, *mipsolver.model_, HighsBasis(), fixing_rate,
                localdom.col_lower_, localdom.col_upper_, 5000, 5000,
                kHighsIInf, std::min(kMaxSubMipLpIterations, remaining()),
                &start, &result);
    s.lp_iterations += result.lp_iterations + submip_work;
    flushStatistics(*const_cast<HighsMipSolver*>(&mipsolver), worker);
    const double gain = std::max(old_upper_bound - mipdata.upper_bound, 0.0);
    const bool improved = gain > 1e-3 * gap;
    const bool solved = result.status == HighsModelStatus::kOptimal ||
                        result.status == HighsModelStatus::kInfeasible;
    ++s.num_submip[rule];
    s.reward[rule] += gain / (gain + 0.05 * gap) *
                      (1.0 - 0.5 * std::min(double(result.lp_iterations) /
                                                double(kMaxSubMipLpIterations),
                                            1.0));
    highsLogDev(mipsolver.options_mip_->log_options, HighsLogType::kInfo,
                "Group search: rule %d, %d of %d integer columns free, %s, "
                "objective improved by %g, %lld LP iterations\n",
                int(rule), int(num_free), int(num_int),
                utilModelStatusToString(result.status).c_str(), gain,
                (long long)result.lp_iterations);
    if (mipsolver.termination_status_ != HighsModelStatus::kNotset) return;
    if (solved)
      s.size = std::min(1.5 * s.size, 0.5 * num_int);
    else if (!improved)
      s.size = std::max(0.7 * s.size,
                        std::min(std::max(kGroupSearchMinShare * num_int,
                                          kGroupSearchMinCols),
                                 0.5 * num_int));
  }
}

void HighsPrimalHeuristics::feasibilityPump(HighsMipWorker& worker) {
  // LP relaxation instantiation
  HighsLpRelaxation lprelax(worker.getLpRelaxation());
  lprelax.setStopIfStalled();
  lprelax.setMipWorker(worker);
  lprelax.setProfiling(mipsolver.profiling_);
  std::unordered_set<std::vector<HighsInt>, HighsVectorHasher, HighsVectorEqual>
      referencepoints;
  std::vector<double> roundedsol;
  HighsLpRelaxation::Status status = lprelax.resolveLp();
  worker.getHeurLpIterations() += lprelax.getNumLpIterations();

  HighsRandom& randgen =
      mipsolver.mipdata_->parallelLockActive() ? worker.randgen : this->randgen;

  std::vector<double> fracintcost;
  std::vector<HighsInt> fracintset;

  std::vector<HighsInt> mask(mipsolver.numCol(), 1);
  std::vector<double> cost(mipsolver.numCol(), 0.0);

  lprelax.getLpSolver().setOptionValue("simplex_strategy",
                                       kSimplexStrategyPrimal);
  lprelax.setObjectiveLimit();
  lprelax.getLpSolver().setOptionValue(
      "primal_simplex_bound_perturbation_multiplier", 0.0);

  lprelax.setIterationLimit(5 * mipsolver.mipdata_->avgrootlpiters);

  while (!lprelax.getFractionalIntegers().empty()) {
    const auto& lpsol = lprelax.getLpSolver().getSolution().col_value;
    roundedsol = lprelax.getLpSolver().getSolution().col_value;

    std::vector<HighsInt> referencepoint;
    referencepoint.reserve(mipsolver.mipdata_->integer_cols.size());

    HighsDomain localdom = worker.getGlobalDomain();
    for (HighsInt i : mipsolver.mipdata_->integer_cols) {
      assert(mipsolver.isColInteger(i));
      double intval = std::floor(roundedsol[i] + randgen.real(0.4, 0.6));
      intval = std::max(intval, localdom.col_lower_[i]);
      intval = std::min(intval, localdom.col_upper_[i]);
      roundedsol[i] = intval;
      referencepoint.push_back((HighsInt)intval);
      if (!localdom.infeasible()) {
        localdom.fixCol(i, intval, HighsDomain::Reason::branching());
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(worker.getConflictPool(),
                                    worker.getGlobalDomain(),
                                    worker.getPseudocost());
          continue;
        }
        localdom.propagate();
        if (localdom.infeasible()) {
          localdom.conflictAnalysis(worker.getConflictPool(),
                                    worker.getGlobalDomain(),
                                    worker.getPseudocost());
          continue;
        }
      }
    }

    bool havecycle = !referencepoints.emplace(referencepoint).second;
    for (HighsInt k = 0; havecycle && k < 2; ++k) {
      for (HighsInt i = 0; i != 10; ++i) {
        HighsInt flippos =
            randgen.integer(mipsolver.mipdata_->integer_cols.size());
        HighsInt col = mipsolver.mipdata_->integer_cols[flippos];
        if (roundedsol[col] > lpsol[col])
          roundedsol[col] = (HighsInt)std::floor(lpsol[col]);
        else if (roundedsol[col] < lpsol[col])
          roundedsol[col] = (HighsInt)std::ceil(lpsol[col]);
        else if (roundedsol[col] < worker.getGlobalDomain().col_upper_[col])
          roundedsol[col] = worker.getGlobalDomain().col_upper_[col];
        else
          roundedsol[col] = worker.getGlobalDomain().col_lower_[col];

        referencepoint[flippos] = (HighsInt)roundedsol[col];
      }
      havecycle = !referencepoints.emplace(referencepoint).second;
    }

    if (havecycle) return;

    if (linesearchRounding(worker, lpsol, roundedsol,
                           kSolutionSourceFeasibilityPump))
      return;

    if (lprelax.getNumLpIterations() >=
        1000 + mipsolver.mipdata_->avgrootlpiters * 5)
      break;

    for (HighsInt i : mipsolver.mipdata_->integer_cols) {
      assert(mipsolver.isColInteger(i));

      if (mipsolver.mipdata_->uplocks[i] == 0 ||
          mipsolver.mipdata_->downlocks[i] == 0)
        cost[i] = 0.0;
      else if (lpsol[i] > roundedsol[i] - mipsolver.mipdata_->feastol)
        cost[i] = -1.0 + randgen.real(-1e-4, 1e-4);
      else
        cost[i] = 1.0 + randgen.real(-1e-4, 1e-4);
    }

    lprelax.getLpSolver().changeColsCost(mask.data(), cost.data());
    int64_t niters = -lprelax.getNumLpIterations();
    status = lprelax.resolveLp();
    niters += lprelax.getNumLpIterations();
    if (niters == 0) break;
    worker.getHeurLpIterations() += niters;
  }

  if (lprelax.getFractionalIntegers().empty() &&
      HighsLpRelaxation::unscaledPrimalFeasible(status)) {
    addIncumbent(lprelax.getLpSolver().getSolution().col_value,
                 lprelax.getObjective(), kSolutionSourceFeasibilityPump,
                 worker);
  }
}

void HighsPrimalHeuristics::centralRounding(HighsMipWorker& worker) {
  if (mipsolver.mipdata_->analyticCenter.size() !=
      static_cast<size_t>(mipsolver.numCol()))
    return;

  if (!mipsolver.mipdata_->firstlpsol.empty())
    linesearchRounding(worker, mipsolver.mipdata_->firstlpsol,
                       mipsolver.mipdata_->analyticCenter,
                       kSolutionSourceCentralRounding);
  else if (!mipsolver.mipdata_->rootlpsol.empty())
    linesearchRounding(worker, mipsolver.mipdata_->rootlpsol,
                       mipsolver.mipdata_->analyticCenter,
                       kSolutionSourceCentralRounding);
  else
    linesearchRounding(worker, mipsolver.mipdata_->analyticCenter,
                       mipsolver.mipdata_->analyticCenter,
                       kSolutionSourceCentralRounding);
}

#if 0
void HighsPrimalHeuristics::clique() {
  HighsHashTable<HighsInt, double> entries;
  double offset = 0.0;

  HighsDomain& globaldom = mipsolver.mipdata_->getDomain();
  for (HighsInt j = 0; j != mipsolver.numCol(); ++j) {
    HighsInt col = j;
    double val = mipsolver.colCost(col);
    if (val == 0.0) continue;

    if (!globaldom.isBinary(col)) {
      offset += val * globaldom.col_lower_[col];
      continue;
    }

    mipsolver.mipdata_->cliquetable.resolveSubstitution(col, val, offset);
    entries[col] += val;
  }

  std::vector<double> profits;
  std::vector<HighsCliqueTable::CliqueVar> objvars;

  for (const auto& entry : entries) {
    double objprofit = -entry.value();
    if (objprofit < 0) {
      offset += objprofit;
      profits.push_back(-objprofit);
      objvars.emplace_back(entry.key(), 0);
    } else {
      profits.push_back(objprofit);
      objvars.emplace_back(entry.key(), 1);
    }
  }

  std::vector<double> solution(mipsolver.numCol());

  HighsInt nobjvars = profits.size();
  for (HighsInt i = 0; i != nobjvars; ++i) solution[objvars[i].col] = objvars[i].val;

  std::vector<std::vector<HighsCliqueTable::CliqueVar>> cliques;
  double bestviol;
  HighsInt bestviolpos;
  HighsInt numcliques;

  cliques = mipsolver.mipdata_->cliquetable.separateCliques(
      solution, mipsolver.mipdata_->getDomain(), mipsolver.mipdata_->feastol);
  numcliques = cliques.size();
  while (numcliques != 0) {
    bestviol = 0.5;
    bestviolpos = -1;

    for (HighsInt c = 0; c != numcliques; ++c) {
      double viol = -1.0;
      for (HighsCliqueTable::CliqueVar clqvar : cliques[c])
        viol += clqvar.weight(solution);

      if (viol > bestviolpos) {
        bestviolpos = c;
        bestviol = viol;
      }
    }

    cliques = mipsolver.mipdata_->cliquetable.separateCliques(
        solution, mipsolver.mipdata_->getDomain(), mipsolver.mipdata_->feastol);
    numcliques = cliques.size();
  }
}
#endif

bool HighsPrimalHeuristics::addIncumbent(const std::vector<double>& sol,
                                         double solobj,
                                         const int solution_source,
                                         HighsMipWorker& worker) {
  if (mipsolver.mipdata_->parallelLockActive()) {
    return worker.addIncumbent(sol, solobj, solution_source);
  } else {
    return mipsolver.mipdata_->addIncumbent(sol, solobj, solution_source);
  }
}

bool HighsPrimalHeuristics::trySolution(const std::vector<double>& solution,
                                        const int solution_source,
                                        HighsMipWorker& worker) {
  if (mipsolver.mipdata_->parallelLockActive()) {
    return worker.trySolution(solution, solution_source);
  } else {
    return mipsolver.mipdata_->trySolution(solution, solution_source);
  }
}

HighsInt HighsPrimalHeuristics::getNumSuccessObservations(
    HighsMipWorker& worker) const {
  return numSuccessObservations + worker.getHeurNumSuccessObservations();
}

HighsInt HighsPrimalHeuristics::getNumInfeasObservations(
    HighsMipWorker& worker) const {
  return numInfeasObservations + worker.getHeurNumInfeasObservations();
}

double HighsPrimalHeuristics::getSuccessObservations(
    HighsMipWorker& worker) const {
  return successObservations + worker.getHeurSuccessObservations();
}

double HighsPrimalHeuristics::getInfeasObservations(
    HighsMipWorker& worker) const {
  return infeasObservations + worker.getHeurInfeasObservations();
}

void HighsPrimalHeuristics::flushStatistics(HighsMipSolver& mipsolver,
                                            HighsMipWorker& worker) {
  int64_t total_repair_lp;
  int64_t total_repair_lp_feasible;
  int64_t total_repair_lp_iterations;
  int64_t lp_iterations;
  double successObservations;
  HighsInt numSuccessObservations;
  double infeasObservations;
  HighsInt numInfeasObservations;
  HighsInt max_submip_level;
  HighsModelStatus termination_status;
  worker.getHeurStatsValues(total_repair_lp, total_repair_lp_feasible,
                            total_repair_lp_iterations, lp_iterations,
                            successObservations, numSuccessObservations,
                            infeasObservations, numInfeasObservations,
                            max_submip_level, termination_status);

  mipsolver.mipdata_->total_repair_lp += total_repair_lp;
  mipsolver.mipdata_->total_repair_lp_feasible += total_repair_lp_feasible;
  mipsolver.mipdata_->total_repair_lp_iterations += total_repair_lp_iterations;
  mipsolver.mipdata_->heuristic_lp_iterations += lp_iterations;
  mipsolver.mipdata_->total_lp_iterations += lp_iterations;
  mipsolver.max_submip_level =
      std::max(mipsolver.max_submip_level, max_submip_level);
  if (termination_status != HighsModelStatus::kNotset &&
      mipsolver.termination_status_ == HighsModelStatus::kNotset) {
    mipsolver.termination_status_ = termination_status;
  }
  this->successObservations += successObservations;
  this->numSuccessObservations += numSuccessObservations;
  this->infeasObservations += infeasObservations;
  this->numInfeasObservations += numInfeasObservations;
  worker.resetHeurStats();
}
