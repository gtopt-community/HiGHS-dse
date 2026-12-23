#include "Solver.h"

#include <cassert>
#include <cmath>
#include <iostream>

#include "UpLookingSolver.h"
#include "ipm/IpxWrapper.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "lp_data/HighsSolution.h"
#include "parallel/HighsParallel.h"
#include "util/HighsAvailableMemory.h"

namespace hipo {

Int Solver::load(const HighsLp& lp, const HighsHessian& Q) {
  if (model_.init(lp, Q)) {
    logger_.printInfo("Error with model\n");
    return kErrorModel;
  }
  return kOk;
}

void Solver::chooseAllowedParallelism(const HighsOptions& Hoptions) {
  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
    options_.parallel[i] = ParallelType::kChoose;

  // set default based on option `parallel`
  options_.setParallel(ParallelTechnique::kAnalyse, ParallelType::kOn);
  options_.setParallel(ParallelTechnique::kOrderNE, ParallelType::kOn);
  options_.setParallel(ParallelTechnique::kOrderAS, ParallelType::kOn);
  if (Hoptions.parallel == kHighsOffString) {
    options_.setParallel(ParallelTechnique::kTree, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kNode, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kForwardSolve, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kDiagonalSolve, ParallelType::kOff);
    options_.setParallel(ParallelTechnique::kBackwardSolve, ParallelType::kOff);
  }

  // override with option `hipo_parallel_type`
  if (Hoptions.parallel == kHighsOnString) {
    if (Hoptions.hipo_parallel_type == kHipoTreeString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOn);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOff);
    } else if (Hoptions.hipo_parallel_type == kHipoNodeString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOff);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOn);
    } else if (Hoptions.hipo_parallel_type == kHipoBothString) {
      options_.setParallel(ParallelTechnique::kTree, ParallelType::kOn);
      options_.setParallel(ParallelTechnique::kNode, ParallelType::kOn);
    }
  }

  // override if threads is 1
  if (highs::parallel::num_threads() == 1) {
    for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i)
      options_.parallel[i] = ParallelType::kOff;
  }

  // override with option `hipo_parallel_force` or `hipo_parallel_forbid`
  for (Int i = 0; i < static_cast<Int>(ParallelTechnique::kCount); ++i) {
    bool force = testParallelBit(Hoptions.hipo_parallel_force, i);
    bool forbid = testParallelBit(Hoptions.hipo_parallel_forbid, i);
    if (force && forbid) continue;
    if (force) options_.parallel[i] = ParallelType::kOn;
    if (forbid) options_.parallel[i] = ParallelType::kOff;
  }
}

void Solver::setOptions(const HighsOptions& highs_options) {
  options_.display = highs_options.output_flag;
  options_.log_options = &highs_options.log_options;

  // Debug option is already considered through log_options.log_dev_level in
  // hipo::Logger::debug

  options_.timeless_log = highs_options.timeless_log;
  options_.feasibility_tol =
      std::min(highs_options.primal_feasibility_tolerance,
               highs_options.dual_feasibility_tolerance);
  options_.optimality_tol = highs_options.ipm_optimality_tolerance;
  options_.crossover_tol = highs_options.start_crossover_tolerance;
  options_.crossover_shortcut_tol =
      highs_options.hipo_crossover_shortcut_tolerance;

  if (highs_options.kkt_tolerance != kDefaultKktTolerance) {
    options_.feasibility_tol = highs_options.kkt_tolerance;
    options_.optimality_tol = 1e-1 * highs_options.kkt_tolerance;
    options_.crossover_tol = 1e-1 * highs_options.kkt_tolerance;
  }

  // hipo uses same timer as highs, so it is fine to pass the same time limit
  options_.time_limit = highs_options.time_limit;

  options_.max_iter = highs_options.ipm_iteration_limit;
  options_.crossover = highs_options.run_crossover;
  options_.no_progress_crossover = highs_options.ipm_no_progress_crossover;
  options_.no_progress_crossover_tol =
      highs_options.ipm_no_progress_crossover_tolerance;
  options_.crossover_start_max_optimal_iter =
      highs_options.ipm_crossover_start_max_optimal_iterations;
  options_.crossover_start_max_residual_factor =
      highs_options.ipm_crossover_start_max_residual_factor;
  options_.limit_to_available_memory = highs_options.hipo_stop_if_no_memory;
  const double total_memory = totalMemoryBytes();
  options_.memory_limit = total_memory > 0 ? total_memory : kHighsInf;
  options_.nla = highs_options.hipo_system;
  options_.ordering = highs_options.hipo_ordering;
  options_.factor = highs_options.hipo_factor;
  options_.block_size = highs_options.hipo_block_size;
  options_.random_seed = highs_options.random_seed + 42;
  chooseAllowedParallelism(highs_options);

  options_orig_ = options_;
  Hoptions_ = highs_options;
  resetOptions();
}

void Solver::resetOptions() {
  options_ = options_orig_;
  if (options_.display) logger_.setOptions(options_.log_options);
  control_.setOptions(options_);
}
void Solver::setCallback(HighsCallback& callback) {
  control_.setCallback(callback);
}
void Solver::setTimer(const HighsTimer& timer) { control_.setTimer(timer); }

void Solver::reset() {
  m_ = model_.m();
  n_ = model_.n();

  info_ = Info{};

  info_.ipx_used = false;
  info_.m_solver = m_;
  info_.n_solver = n_;
  info_.m_original = model_.m_orig();
  info_.n_original = model_.n_orig();

  resetOptions();

  iter_ = 0;
  alpha_primal_ = 0.0;
  alpha_dual_ = 0.0;
  sigma_ = 0.0;
  controls_ = SolverControls{};
  controls_.reg_p_factor.assign(n_, 1.0);
  controls_.reg_d_factor.assign(m_, 1.0);
  recovery_ = Recovery{};
  centring_ = Centring{};
  guard_cols_.clear();
  prev_point_valid_ = false;
  pinf_window_.clear();
  dinf_window_.clear();

  LS_.reset();
  it_.reset();
}

void Solver::solve() {
  doSolve();
  info_.ipm_iter = iter_;
  finaliseStatus();
  printSummary();
}

void Solver::doSolve() {
  if (!model_.ready()) {
    info_.error = kErrorModel;
    return;
  }

  if (!HighsTaskExecutor::isRunning()) {
    info_.error = kErrorScheduler;
    return;
  }

  reset();

  // iterate object needs to be initialised before potentially interrupting
  it_.reset(new Iterate(model_, info_, controls_));

  if (checkInterrupt()) return;

  printInfo();

  runIpm();
  printDiagnostics();
  // A factorisation stopped by the time limit is reported by finaliseStatus
  if (errorOrInterrupt()) return;

  runIpx();
  if (errorOrInterrupt()) return;

  it_->finalResiduals();
}

void Solver::runIpm() {
  if (initialise()) return;

  while (iter_ < options_.max_iter) {
    if (prepareIter()) {
      resetAfterNan(iter_);
      break;
    }
    if (computeDirection()) {
      if (restartWithMultifrontal()) continue;
      resetAfterNan(iter_ - 1);
      break;
    }
    makeStep();
    runDiagnostics();
    updatePeakMemory();
    printOutput();
  }
}

isFailure Solver::computeDirection() {
  if (predictor()) return true;
  for (Int pass = 0; pass < kGuardPasses && shortStepGuard(); ++pass)
    if (predictor()) return true;
  return correctors();
}

isFailure Solver::initialise() {
  Clock clock;

  start_time_ = control_.elapsed();
  peak_memory_ = 0;

  kkt_.reset(new KktMatrix(model_, controls_, info_, logger_, options_));

  if (initialiseLinearSolver()) return true;

  it_->history.append();
  it_->history.back().factorisation_used = LS_->type();

  if (checkInterrupt()) return true;

  chooseNumberOfCorrectors();

  if (startingPoint()) return true;

  it_->residual1234();
  it_->computeMu();
  it_->indicators();

  runDiagnostics();
  updatePeakMemory();
  printOutput();

  if (checkInterrupt()) return true;

  info_.times[kInitialiseTime] += clock.stop();
  return false;
}

shouldTerminate Solver::prepareIter() {
  Clock clock;

  // a nan iterate must not be saved as best, and the norms can hide nan
  if (checkIterate()) return true;
  it_->saveBest(options_.feasibility_tol, options_.optimality_tol, iter_);

  it_->computeInfeasDrop(crossoverIsOn(), options_.feasibility_tol,
                         options_.optimality_tol);

  // Termination is checked first, so that an iterate that satisfies the
  // termination criteria is accepted even if stagnation is detected.
  if (checkTermination()) return true;
  if (checkInfeasibilityOrStagnation()) return true;
  if (checkInterrupt()) return true;

  ++iter_;

  if (model_.adjustFreeVars(it_->x, it_->xl, it_->xu, logger_)) {
    it_->residual1234();
    it_->computeMu();
  }

  LS_->clear();

  it_->history.append();
  it_->history.back().factorisation_used = LS_->type();

  it_->computeScaling();
  releaseGuardColumns();

  info_.times[kPrepareTime] += clock.stop();
  return false;
}

bool Solver::shortStepGuard() {
  // Columns far from both bounds with tiny z can form directions in which
  // A * dx is nearly zero. Their regularised pivots give them almost no
  // curvature, so the direction moves them by many times their distance to
  // the bounds and the step collapses. More primal regularisation on those
  // columns only gives them curvature.
  if (model_.qp()) return false;

  double alpha_p, alpha_d;
  stepsToBoundary(alpha_p, alpha_d, it_->delta);
  if (std::min(alpha_p, alpha_d) >= kGuardAlpha) return false;

  // nearly free columns, not guarded yet, that block the step
  const NewtonDir& d = it_->delta;
  const double near_free = kNearFreeRatio * controls_.baseRegP();
  std::vector<HighsBool> guarded(n_, false);
  for (Int j : guard_cols_) guarded[j] = true;

  Int added = 0;
  for (Int j = 0; j < n_; ++j) {
    if (guarded[j] || !(it_->scaling[j] < near_free)) continue;
    double ratio = 1.0;
    if (model_.hasLb(j)) {
      if (d.xl[j] < 0) ratio = std::min(ratio, -it_->xl[j] / d.xl[j]);
      if (d.zl[j] < 0) ratio = std::min(ratio, -it_->zl[j] / d.zl[j]);
    }
    if (model_.hasUb(j)) {
      if (d.xu[j] < 0) ratio = std::min(ratio, -it_->xu[j] / d.xu[j]);
      if (d.zu[j] < 0) ratio = std::min(ratio, -it_->zu[j] / d.zu[j]);
    }
    if (ratio < kGuardRatio) {
      guard_cols_.push_back(j);
      controls_.reg_p_factor[j] *= kGuardRegFactor;
      ++added;
    }
  }
  if (added == 0) return false;

  std::stringstream log_stream;
  log_stream << "Short-step guard: steps " << sci(alpha_p, 0, 1) << " "
             << sci(alpha_d, 0, 1) << ", primal regularisation of " << added
             << " nearly free columns times " << sci(kGuardRegFactor, 0, 1)
             << "\n";
  it_->history.back().messages += log_stream.str();

  // refactorise with the new regularisation
  LS_->clear();
  return true;
}

void Solver::releaseGuardColumns() {
  const double near_free = kNearFreeRatio * controls_.baseRegP();
  size_t kept = 0;
  for (Int j : guard_cols_) {
    if (it_->scaling[j] < near_free)
      guard_cols_[kept++] = j;
    else
      controls_.reg_p_factor[j] /= kGuardRegFactor;
  }
  guard_cols_.resize(kept);
}

isFailure Solver::predictor() {
  Clock clock;

  if (checkInterrupt()) return true;

  sigmaAffine();
  it_->residual56(sigma_);
  residualNorms(it_->history.back().res_norm_before);

  if (solveNewtonSystem(it_->delta)) return true;

  info_.times[kPredictorTime] += clock.stop();
  return false;
}

isFailure Solver::correctors() {
  Clock clock;

  if (checkInterrupt()) return true;

  sigmaCorrectors();
  if (centralityCorrectors()) return true;

  info_.times[kCorrectorsTime] += clock.stop();
  return false;
}

isFailure Solver::prepareIpx(const double start_crossover_tol) {
  assert(!model_.qp());

  ipx::Parameters ipx_param;
  ipx_param.display = options_.display;
  ipx_param.highs_logging = true;
  ipx_param.log_options = options_.log_options;
  ipx_param.dualize = 0;

  if (options_.crossover == kHighsOnString)
    ipx_param.run_crossover = 1;
  else if (options_.crossover == kHighsOffString)
    ipx_param.run_crossover = 0;
  else
    ipx_param.run_crossover = -1;

  ipx_param.ipm_feasibility_tol = options_.feasibility_tol;
  ipx_param.ipm_optimality_tol = options_.optimality_tol;
  ipx_param.start_crossover_tol =
      start_crossover_tol > 0 ? start_crossover_tol : options_.crossover_tol;
  ipx_param.time_limit = options_.time_limit;
  ipx_param.timeless_log = options_.timeless_log;
  ipx_param.ipm_maxiter = options_.max_iter - iter_;
  ipx_param.crossover_after_no_progress = options_.no_progress_crossover;
  ipx_param.no_progress_crossover_tol = options_.no_progress_crossover_tol;
  ipx_param.crossover_start_max_optimal_iter =
      options_.crossover_start_max_optimal_iter;
  ipx_param.crossover_start_max_residual_factor =
      options_.crossover_start_max_residual_factor;
  ipx_lps_.SetParameters(ipx_param);

  ipx_lps_.SetCallback(control_.callback());

  Int load_status = model_.loadIntoIpx(ipx_lps_);

  if (load_status) {
    logger_.printInfo("Error loading model into IPX\n");
    return true;
  }
  return false;
}

isFailure Solver::prepareIpxStartingPoint() {
  std::vector<double> x, xl, xu, slack, y, zl, zu;
  getInteriorSolution(x, xl, xu, slack, y, zl, zu);

  Int start_point_status = ipx_lps_.LoadIPMStartingPoint(
      x.data(), xl.data(), xu.data(), slack.data(), y.data(), zl.data(),
      zu.data());

  if (start_point_status) {
    logger_.printInfo("Error loading starting point into IPX\n");
    return true;
  }

  return false;
}

void Solver::runIpx() {
  if (checkInterrupt()) return;

  if (statusNeedsRefinement() && refinementIsOn()) {
    logger_.print("\nRestarting with IPX\n");
    refineWithIpx();
  } else if (statusAllowsCrossover() && crossoverIsOn()) {
    logger_.print("\nRunning crossover with IPX\n");
    crossoverWithIpx();
  }
}

void Solver::refineWithIpx() {
  if (prepareIpx()) return;
  if (prepareIpxStartingPoint()) return;
  ipx_lps_.Solve();
  info_.ipx_info = ipx_lps_.GetInfo();

  // Hipo status_1 is no progress. If ipx fails, leave current hipo status,
  // because no progress is better than failed status.

  const bool ipx_status_usable =
      info_.ipx_info.status_ipm != IPX_STATUS_not_run &&
      info_.ipx_info.status_ipm != IPX_STATUS_failed;

  if (ipx_status_usable) {
    info_.ipx_used = true;
    setStatus1(IpxToHipoStatus(info_.ipx_info.status_ipm));

    // IPX runs crossover after its IPM stopped with no progress
    // (ipm_no_progress_crossover) and then reports the IPM as imprecise, so
    // status2 may only be set when status1 allows it: a crossover that hit
    // the time limit after no progress is seen by the caller in ipx_info
    const bool status1_allows_status2 =
        getStatus1() == kStatusOptimal || getStatus1() == kStatusImprecise;
    const bool crossover_status_usable =
        status1_allows_status2 &&
        info_.ipx_info.status_crossover != IPX_STATUS_not_run &&
        info_.ipx_info.status_crossover != IPX_STATUS_failed;

    if (crossover_status_usable)
      setStatus2(IpxToHipoStatus(info_.ipx_info.status_crossover));
  }
}

bool Solver::useCrossoverShortcut() {
  const double tol = options_.crossover_shortcut_tol;
  if (tol <= 0) return false;
  it_->computeInfeasDrop(true, options_.feasibility_tol,
                         options_.optimality_tol);
  const double infeas_drop = it_->infeas_drop;
  const char* reason = nullptr;
  if (getStatus1() != kStatusOptimal)
    reason = "HiPO did not stop optimal";
  else if (infeas_drop <= 0)
    reason = "the point is not feasible and optimal";
  else if (infeas_drop < options_.crossover_tol)
    reason = "IPX accepts the point without it";
  else if (infeas_drop > tol)
    reason = "the infeasibility after dropping is too large";
  logger_.print(
      "Crossover shortcut %s: infeasibility after dropping %.2e, "
      "start_crossover_tolerance %.2e, shortcut tolerance %.2e%s%s\n",
      reason ? "not used" : "used", infeas_drop, options_.crossover_tol, tol,
      reason ? ", " : "", reason ? reason : "");
  return reason == nullptr;
}

void Solver::setStatusFromIpxCrossover() {
  const bool ipx_status_usable =
      info_.ipx_info.status_ipm != IPX_STATUS_not_run &&
      info_.ipx_info.status_ipm != IPX_STATUS_failed;

  if (ipx_status_usable) {
    info_.ipx_used = true;
    setStatus2(IpxToHipoStatus(info_.ipx_info.status_ipm));

    const bool crossover_status_usable =
        info_.ipx_info.status_crossover != IPX_STATUS_not_run &&
        info_.ipx_info.status_crossover != IPX_STATUS_failed;

    if (crossover_status_usable)
      setStatus2(IpxToHipoStatus(info_.ipx_info.status_crossover));
  }
}

void Solver::crossoverWithIpx() {
  // Hipo status_1 is optimal. If ipx fails, leave current hipo status,
  // because optimal without crossover is better than failed status.
  if (useCrossoverShortcut()) {
    // IPX accepts the point when its infeasibility after dropping is within
    // the shortcut tolerance, so normally runs crossover at once
    if (prepareIpx(options_.crossover_shortcut_tol)) return;
    if (prepareIpxStartingPoint()) return;
    ipx_lps_.Solve();
    info_.ipx_info = ipx_lps_.GetInfo();
    const bool crossover_basis =
        info_.ipx_info.status_crossover == IPX_STATUS_optimal ||
        info_.ipx_info.status_crossover == IPX_STATUS_imprecise;
    if (crossover_basis) {
      info_.crossover_shortcut = true;
      setStatusFromIpxCrossover();
      return;
    }
    // A time limit is not passed by running IPX again
    if (info_.ipx_info.status_crossover == IPX_STATUS_time_limit ||
        info_.ipx_info.status_ipm == IPX_STATUS_time_limit) {
      setStatusFromIpxCrossover();
      return;
    }
    logger_.print(
        "Crossover shortcut gave no basis, so run IPX iterations and "
        "crossover\n");
  }
  if (prepareIpx()) return;
  if (prepareIpxStartingPoint()) return;
  ipx_lps_.Solve();
  info_.ipx_info = ipx_lps_.GetInfo();
  setStatusFromIpxCrossover();
}

isFailure Solver::solveNewtonSystem(NewtonDir& delta) {
  solve6x6(delta, it_->res);
  if (info_.error) return true;

  refine(delta);
  if (it_->isDirFinite(delta)) return false;
  if (it_->isDirNan(delta)) {
    logger_.printInfo("Direction is nan\n");
    info_.error = kErrorNan;
    return true;
  }
  if (it_->isDirInf(delta)) {
    logger_.printInfo("Direction is inf\n");
    info_.error = kErrorNan;
    return true;
  }

  return false;
}

isSuccess Solver::restartWithMultifrontal() {
  if (!info_.error) return false;
  // If the time limit is reached, the failure may be due to the factorisation
  // being interrupted, so don't try again with another factorisation.
  if (control_.timeLimitReached()) return false;
  if (!switchToMultifrontal()) return false;
  logger_.printInfo("Switching to FactorHighs because of bad direction\n");
  resetToBestIter(iter_ - 1);
  return true;
}

void Solver::solve2x2(NewtonDir& delta, const Residuals& rhs) {
  Clock clock;

  std::vector<double>& theta_inv = it_->scaling;

  std::vector<double>& res7 = res7_;
  it_->residual7(rhs, res7);

  // NORMAL EQUATIONS
  if (options_.nla == kHipoNormalEqString) {
    std::vector<double> res8 = it_->residual8(rhs, res7);

    if (!LS_->valid_) {
      info_.error = LS_->factorNE(theta_inv);
      if (info_.error) {
        logger_.printInfo("Error while factorising normal equations\n");
        return;
      }
      LS_->getReg(it_->Rp, it_->Rd);
      recordFactorisationSignals();
    }

    info_.error = LS_->solveNE(res8, delta.y);
    if (info_.error) {
      logger_.printInfo("Error while solving normal equations\n");
      return;
    }

    // Compute delta.x
    // Deltax = A^T * Deltay - res7;
    delta.x = res7;
    model_.A().alphaProductPlusY(-1.0, delta.y, delta.x, true);
    vectorScale(delta.x, -1.0);

    // Deltax = (Theta^-1+Rp+Q)^-1 * Deltax
    for (Int i = 0; i < n_; ++i) {
      double denom = theta_inv[i] + controls_.regP(i);
      if (model_.qp()) denom += model_.Q().diag(i);
      delta.x[i] /= denom;
    }

  }

  // AUGMENTED SYSTEM
  else {
    if (!LS_->valid_) {
      info_.error = LS_->factorAS(theta_inv);
      if (info_.error) {
        logger_.printInfo("Error while factorising augmented system\n");
        return;
      }
      LS_->getReg(it_->Rp, it_->Rd);
      recordFactorisationSignals();
    }

    info_.error = LS_->solveAS(res7, rhs.r1, delta.x, delta.y);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return;
    }
  }

  info_.times[kSolve2x2Time] += clock.stop();
}

void Solver::solve6x6(NewtonDir& delta, const Residuals& rhs) {
  solve2x2(delta, rhs);
  if (info_.error) return;
  recoverDirection(delta, rhs);
}

void Solver::recoverDirection(NewtonDir& delta, const Residuals& rhs) {
  Clock clock;

  const std::vector<double>& xl = it_->xl;
  const std::vector<double>& xu = it_->xu;
  const std::vector<double>& zl = it_->zl;
  const std::vector<double>& zu = it_->zu;
  const std::vector<double>& res2 = rhs.r2;
  const std::vector<double>& res3 = rhs.r3;
  const std::vector<double>& res4 = rhs.r4;
  const std::vector<double>& res5 = rhs.r5;
  const std::vector<double>& res6 = rhs.r6;

  forVector(n_, [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) {
      if (model_.hasLb(i)) {
        delta.xl[i] = delta.x[i] - res2[i];
        delta.zl[i] = (res5[i] - zl[i] * delta.xl[i]) / xl[i];
      } else {
        delta.xl[i] = 0.0;
        delta.zl[i] = 0.0;
      }
      if (model_.hasUb(i)) {
        delta.xu[i] = res3[i] - delta.x[i];
        delta.zu[i] = (res6[i] - zu[i] * delta.xu[i]) / xu[i];
      } else {
        delta.xu[i] = 0.0;
        delta.zu[i] = 0.0;
      }
    }
  });

  info_.times[kRecoverTime] += clock.stop();
}

void Solver::recordFactorisationSignals() {
  IterationRecord& record = it_->history.back();
  const double eps = std::numeric_limits<double>::epsilon();

  FactorInfo& info = factor_info_;
  LS_->getFactorInfo(info);
  const std::vector<double>& Px = info.Px;
  const std::vector<double>& Py = info.Py;

  // 2x2 pivots and inertia: n negative pivots for the augmented system, none
  // for the normal equations
  record.num_2x2 = info.num_2x2;
  const bool normal_eq = options_.nla == kHipoNormalEqString;
  const Int expected_neg = normal_eq ? 0 : n_;
  record.wrong_inertia = std::abs(info.num_neg - expected_neg) + info.num_zero;
  record.num_pivots = normal_eq ? m_ : n_ + m_;

  // pivot statistics, 1x1 pivots only
  struct PivotStats {
    Int dynamic_reg = 0;
    Int wrong_sign = 0;
    Int reg_dominated = 0;
    double max_reg = 0.0;
    double min_pivot = kHighsInf;
    double max_pivot = 0.0;
    void add(const PivotStats& s) {
      dynamic_reg += s.dynamic_reg;
      wrong_sign += s.wrong_sign;
      reg_dominated += s.reg_dominated;
      max_reg = std::max(max_reg, s.max_reg);
      min_pivot = std::min(min_pivot, s.min_pivot);
      max_pivot = std::max(max_pivot, s.max_pivot);
    }
  };
  auto addPivot = [&](PivotStats& s, double p, double reg, double static_reg) {
    if (!std::isfinite(p)) return;
    // the computed regularisation is exact up to rounding of the pivot
    if (std::abs(reg - static_reg) >
        1e-6 * static_reg + 1e2 * eps * std::abs(p))
      ++s.dynamic_reg;
    if (p + reg < 0.0) ++s.wrong_sign;
    if (std::abs(p) < kPivotRegDominatedRatio * reg) ++s.reg_dominated;
    s.max_reg = std::max(s.max_reg, reg);
    s.min_pivot = std::min(s.min_pivot, std::abs(p + reg));
    s.max_pivot = std::max(s.max_pivot, std::abs(p + reg));
  };
  auto combine = [](PivotStats& a, const PivotStats& b) { a.add(b); };
  PivotStats stats = reduceVector<PivotStats>(
      (Int)Px.size(),
      [&](Int start, Int end) {
        PivotStats s;
        for (Int i = start; i < end; ++i)
          addPivot(s, Px[i], it_->Rp[i], controls_.regP(i));
        return s;
      },
      combine);
  stats.add(reduceVector<PivotStats>((Int)Py.size(),
                                     [&](Int start, Int end) {
                                       PivotStats s;
                                       for (Int i = start; i < end; ++i)
                                         addPivot(s, Py[i], it_->Rd[i],
                                                  controls_.regD(i));
                                       return s;
                                     },
                                     combine));
  record.num_dynamic_reg = stats.dynamic_reg;
  record.num_wrong_sign = stats.wrong_sign;
  record.num_reg_dominated = stats.reg_dominated;
  record.max_reg = stats.max_reg;
  record.min_pivot = stats.min_pivot;
  record.max_pivot = stats.max_pivot;

  // Nearly free columns, only for LPs: the bound m used by the detector holds
  // only at a vertex. Columns with a large dual residual absorbed by the
  // regularisation.
  struct ColumnSignals {
    Int near_free = 0;
    std::vector<Int> absorbed;
  };
  const std::vector<double>& theta_inv = it_->scaling;
  const bool qp = model_.qp();
  const double dual_tol =
      options_.feasibility_tol * (1.0 + model_.normScaledObj());
  ColumnSignals cols = reduceVector<ColumnSignals>(
      n_,
      [&](Int start, Int end) {
        ColumnSignals s;
        for (Int j = start; j < end; ++j) {
          if (!qp && theta_inv[j] < kNearFreeRatio * it_->Rp[j]) ++s.near_free;
          double diag_j = theta_inv[j];
          if (qp) diag_j += model_.Q().diag(j);
          if (diag_j < it_->Rp[j] && std::abs(it_->res.r4[j]) > dual_tol)
            s.absorbed.push_back(j);
        }
        return s;
      },
      [](ColumnSignals& a, const ColumnSignals& b) {
        a.near_free += b.near_free;
        a.absorbed.insert(a.absorbed.end(), b.absorbed.begin(),
                          b.absorbed.end());
      });
  record.num_near_free = cols.near_free;
  absorbed_cols_ = std::move(cols.absorbed);
  record.num_absorbed_cols = absorbed_cols_.size();

  // rows with a large residual absorbed by the regularisation
  auto denominator = [&](Int j) {
    double denom = theta_inv[j] + it_->Rp[j];
    if (qp) denom += model_.Q().diag(j);
    return denom;
  };
  auto largeResidual = [&](Int i) {
    const double tol =
        options_.feasibility_tol * (1.0 + std::abs(model_.b()[i]));
    return std::abs(it_->res.r1[i]) > tol;
  };
  if (model_.hasARowwise() && parallelVector(m_)) {
    // the diagonal of the normal equations is needed only for the rows with a
    // large residual; it is summed in the order of the loop by columns
    const HighsSparseMatrix& AR = model_.ARowwise();
    absorbed_rows_ = reduceVector<std::vector<Int>>(
        m_,
        [&](Int start, Int end) {
          std::vector<Int> absorbed;
          for (Int i = start; i < end; ++i) {
            if (!largeResidual(i)) continue;
            double diag = 0.0;
            for (Int el = AR.start_[i]; el < AR.start_[i + 1]; ++el)
              diag +=
                  AR.value_[el] * AR.value_[el] / denominator(AR.index_[el]);
            if (diag < it_->Rd[i]) absorbed.push_back(i);
          }
          return absorbed;
        },
        [](std::vector<Int>& a, const std::vector<Int>& b) {
          a.insert(a.end(), b.begin(), b.end());
        });
  } else {
    const HighsSparseMatrix& A = model_.A();
    std::vector<double> diag(m_, 0.0);
    for (Int j = 0; j < n_; ++j) {
      const double denom = denominator(j);
      for (Int el = A.start_[j]; el < A.start_[j + 1]; ++el)
        diag[A.index_[el]] += A.value_[el] * A.value_[el] / denom;
    }
    absorbed_rows_.clear();
    for (Int i = 0; i < m_; ++i)
      if (diag[i] < it_->Rd[i] && largeResidual(i)) absorbed_rows_.push_back(i);
  }
  record.num_absorbed_rows = absorbed_rows_.size();
}

void Solver::residualNorms(double* norms) const {
  norms[0] = infNorm(it_->res.r1);
  const std::array<double, 3> cols = infNorms<3>(
      n_, {{it_->res.r2.data(), it_->res.r3.data(), it_->res.r4.data()}});
  std::copy(cols.begin(), cols.end(), norms + 1);
}

void Solver::stepsToBoundary(const NewtonDir& delta, const NewtonDir* cor,
                             const std::vector<double>& weights,
                             std::vector<BoundarySteps>& steps) const {
  // For each weight w and each of xl, xu, zl, zu, compute the largest alpha <=
  // 1 s.t. v + alpha * (dv + w * cor) >= 0, and the blocking index.

  const double damp = 1.0 - 1e3 * std::numeric_limits<double>::epsilon();
  const Int num_weights = weights.size();

  struct Component {
    const double* v;
    const double* dv;
    const double* cor;
    bool lower;
  };
  const std::array<Component, BoundarySteps::kCount> components = {
      {{it_->xl.data(), delta.xl.data(), cor ? cor->xl.data() : nullptr, true},
       {it_->xu.data(), delta.xu.data(), cor ? cor->xu.data() : nullptr, false},
       {it_->zl.data(), delta.zl.data(), cor ? cor->zl.data() : nullptr, true},
       {it_->zu.data(), delta.zu.data(), cor ? cor->zu.data() : nullptr,
        false}}};

  // Entries that decrease alpha are rare. A block of entries is first scanned
  // without branches, so that the loop can be vectorised, and only the blocks
  // with some of them are processed one entry at a time. The entries without
  // bound are zero, and are excluded only by the second loop.
  const Int kScan = 256;
  auto blockStep = [&](const Component& c, double w, Int start, Int end,
                       double& alpha, Int& block) {
    double lowest = 0.0;
    if (c.cor) {
      for (Int i = start; i < end; ++i) {
        const double v = c.v[i] + alpha * (c.dv[i] + c.cor[i] * w);
        lowest = v < lowest ? v : lowest;
      }
    } else {
      for (Int i = start; i < end; ++i) {
        const double v = c.v[i] + alpha * (c.dv[i] + 0.0);
        lowest = v < lowest ? v : lowest;
      }
    }
    if (!(lowest < 0.0)) return;
    for (Int i = start; i < end; ++i) {
      if (c.lower ? !model_.hasLb(i) : !model_.hasUb(i)) continue;
      const double d = c.dv[i] + (c.cor ? c.cor[i] * w : 0.0);
      if (c.v[i] + alpha * d < 0.0) {
        alpha = -(c.v[i] * damp) / d;
        block = i;
      }
    }
  };

  // Each chunk computes its own steps; the smallest ones are returned, with
  // ties broken by the index. Chunks are used also in serial, so that the
  // result does not depend on the number of threads.
  auto chunkSteps = [&](Int start, Int end, BoundarySteps* chunk) {
    for (Int first = start; first < end; first += kScan) {
      const Int last = std::min(end, first + kScan);
      for (Int k = 0; k < BoundarySteps::kCount; ++k)
        for (Int w = 0; w < num_weights; ++w)
          blockStep(components[k], weights[w], first, last, chunk[w].alpha[k],
                    chunk[w].block[k]);
    }
  };

  steps.assign(num_weights, BoundarySteps{});
  if (n_ < kVectorParallelMin) {
    chunkSteps(0, n_, steps.data());
    return;
  }
  const Int chunks = (n_ - 1) / kVectorChunk + 1;
  std::vector<BoundarySteps> local(chunks * num_weights);
  auto run = [&](Int first, Int last) {
    for (Int c = first; c < last; ++c)
      chunkSteps(c * kVectorChunk, std::min(n_, (c + 1) * kVectorChunk),
                 &local[c * num_weights]);
  };
  if (parallelVector(n_))
    highs::parallel::for_each(0, chunks, run);
  else
    run(0, chunks);
  for (Int c = 0; c < chunks; ++c) {
    for (Int w = 0; w < num_weights; ++w) {
      const BoundarySteps& step = local[c * num_weights + w];
      BoundarySteps& best = steps[w];
      for (Int k = 0; k < BoundarySteps::kCount; ++k) {
        if (step.block[k] >= 0 &&
            (best.block[k] < 0 || step.alpha[k] < best.alpha[k])) {
          best.alpha[k] = step.alpha[k];
          best.block[k] = step.block[k];
        }
      }
    }
  }
}

void Solver::stepsToBoundary(double& alpha_primal, double& alpha_dual,
                             const NewtonDir& delta) const {
  // compute primal and dual steps to boundary, given direction
  std::vector<BoundarySteps> steps;
  stepsToBoundary(delta, nullptr, {0.0}, steps);
  alpha_primal = steps[0].primal();
  alpha_dual = steps[0].dual();
}

void Solver::stepSizes() {
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;
  std::vector<double>& dxl = it_->delta.xl;
  std::vector<double>& dxu = it_->delta.xu;
  std::vector<double>& dzl = it_->delta.zl;
  std::vector<double>& dzu = it_->delta.zu;

  // parameters for Mehrotra heuristic
  const double gamma_f = controls_.step_fraction;
  const double gamma_a = 1.0 / (1.0 - gamma_f);

  // compute stepsizes and blocking components
  std::vector<BoundarySteps> steps;
  stepsToBoundary(it_->delta, nullptr, {0.0}, steps);
  const Int block_xl = steps[0].block[0];
  const Int block_xu = steps[0].block[1];
  const Int block_zl = steps[0].block[2];
  const Int block_zu = steps[0].block[3];
  const double alpha_xl = steps[0].alpha[0];
  const double alpha_xu = steps[0].alpha[1];
  const double alpha_zl = steps[0].alpha[2];
  const double alpha_zu = steps[0].alpha[3];

  double max_p = std::min(alpha_xl, alpha_xu);
  double max_d = std::min(alpha_zl, alpha_zu);

  // compute mu with current stepsizes
  double mu_full = 0.0;
  Int num_finite = 0;
  for (Int i = 0; i < n_; ++i) {
    if (model_.hasLb(i)) {
      mu_full += (xl[i] + max_p * dxl[i]) * (zl[i] + max_d * dzl[i]);
      ++num_finite;
    }
    if (model_.hasUb(i)) {
      mu_full += (xu[i] + max_p * dxu[i]) * (zu[i] + max_d * dzu[i]);
      ++num_finite;
    }
  }
  mu_full /= num_finite;
  mu_full /= gamma_a;

  // compute new stepsizes based on Mehrotra heuristic

  // primal
  double alpha_p = 1.0;
  Int block_p = -1;
  if (max_p < 1.0) {
    if (alpha_xl <= alpha_xu) {
      block_p = block_xl;
      double temp = mu_full / (zl[block_p] + max_d * dzl[block_p]);
      alpha_p = (temp - xl[block_p]) / dxl[block_p];
    } else {
      block_p = block_xu;
      double temp = mu_full / (zu[block_p] + max_d * dzu[block_p]);
      alpha_p = (temp - xu[block_p]) / dxu[block_p];
    }
    alpha_p = std::max(alpha_p, gamma_f * max_p);
    alpha_p = std::min(alpha_p, 1.0);
    assert(block_p >= 0);
  }

  // dual
  double alpha_d = 1.0;
  Int block_d = -1;
  if (max_d < 1.0) {
    if (alpha_zl <= alpha_zu) {
      block_d = block_zl;
      double temp = mu_full / (xl[block_d] + max_p * dxl[block_d]);
      alpha_d = (temp - zl[block_d]) / dzl[block_d];
    } else {
      block_d = block_zu;
      double temp = mu_full / (xu[block_d] + max_p * dxu[block_d]);
      alpha_d = (temp - zu[block_d]) / dzu[block_d];
    }
    alpha_d = std::max(alpha_d, gamma_f * max_d);
    alpha_d = std::min(alpha_d, 1.0);
    assert(block_d >= 0);
  }

  alpha_primal_ = std::min(alpha_p, controls_.max_step);
  alpha_dual_ = std::min(alpha_d, controls_.max_step);

  if (model_.qp()) {
    alpha_primal_ = std::min(alpha_primal_, alpha_dual_);
    alpha_dual_ = alpha_primal_;
  }

  assert(alpha_primal_ > 0 && alpha_primal_ < 1 && alpha_dual_ > 0 &&
         alpha_dual_ < 1);
}

void Solver::makeStep() {
  Clock clock;
  stepSizes();
  it_->makeStep(alpha_primal_, alpha_dual_);
  it_->residual1234();
  it_->computeMu();
  it_->indicators();

  IterationRecord& record = it_->history.back();
  record.alpha_primal = alpha_primal_;
  record.alpha_dual = alpha_dual_;
  residualNorms(record.res_norm_after);

  info_.times[kStepTime] += clock.stop();
}

isFailure Solver::startingPoint() {
  std::vector<double>& x = it_->x;
  std::vector<double>& xl = it_->xl;
  std::vector<double>& xu = it_->xu;
  std::vector<double>& y = it_->y;
  std::vector<double>& zl = it_->zl;
  std::vector<double>& zu = it_->zu;

  // *********************************************************************
  // x starting point
  // *********************************************************************
  // compute feasible x
  for (Int i = 0; i < n_; ++i) {
    x[i] = 0.0;
    x[i] = std::max(x[i], model_.lb(i));
    x[i] = std::min(x[i], model_.ub(i));
  }

  const std::vector<double> empty_scaling;
  std::vector<double> temp_m(m_);

  // store b in y
  y = model_.b();
  if (norm2(y) < 1e-6) vectorAdd(y, 1e-3);

  if (options_.nla == kHipoNormalEqString) {
    // use y to store b-A*x
    model_.A().alphaProductPlusY(-1.0, x, y);

    // solve A*A^T * dx = b-A*x with factorisation and store the result in
    // temp_m

    // factorise A*A^T
    info_.error = LS_->factorNE(empty_scaling);
    if (info_.error) {
      logger_.printInfo("Error while factorising normal equations\n");
      return true;
    }

    info_.error = LS_->solveNE(y, temp_m);
    if (info_.error) {
      logger_.printInfo("Error while solving normal equations\n");
      return true;
    }

  } else if (options_.nla == kHipoAugmentedString) {
    // obtain solution of A*A^T * dx = b-A*x by solving
    // [ -I  A^T] [...] = [ -x]
    // [  A   0 ] [ dx] = [ b ]

    info_.error = LS_->factorAS(empty_scaling);
    if (info_.error) {
      logger_.printInfo("Error while factorising augmented system\n");
      return true;
    }

    std::vector<double> rhs_x(n_);
    for (Int i = 0; i < n_; ++i) rhs_x[i] = -x[i];
    std::vector<double> lhs_x(n_);
    info_.error = LS_->solveAS(rhs_x, y, lhs_x, temp_m);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return true;
    }
  }

  // compute dx = A^T * (A*A^T)^{-1} * (b-A*x) and store the result in xl
  xl.assign(n_, 0.0);
  model_.A().alphaProductPlusY(1.0, temp_m, xl, true);

  // x += dx;
  vectorAdd(x, 1.0, xl, 1.0);
  // *********************************************************************

  // *********************************************************************
  // xl, xu starting point
  // *********************************************************************
  // compute xl, xu that satisfy linear constraints
  {
    double violation{};
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        xl[i] = x[i] - model_.lb(i);
        violation = std::min(violation, xl[i]);
      } else {
        xl[i] = 0.0;
      }
      if (model_.hasUb(i)) {
        xu[i] = model_.ub(i) - x[i];
        violation = std::min(violation, xu[i]);
      } else {
        xu[i] = 0.0;
      }
    }

    // shift to be positive
    violation = 1.0 + std::max(0.0, -1.5 * violation);
    vectorAdd(xl, violation);
    vectorAdd(xu, violation);
  }
  // *********************************************************************

  // *********************************************************************
  // y starting point
  // *********************************************************************

  std::vector<double> cPlusQx = model_.c();
  if (norm2(cPlusQx) < 1e-6) vectorAdd(cPlusQx, 1e-3);
  if (model_.qp()) model_.Q().alphaProductPlusY(1.0, x, cPlusQx);

  double max_norm_x = std::max(infNorm(x), std::max(infNorm(xl), infNorm(xu)));
  if (infNorm(cPlusQx) > max_norm_x * 1e3) cPlusQx = model_.c();

  if (options_.nla == kHipoNormalEqString) {
    // compute A*(c+Qx)
    std::fill(temp_m.begin(), temp_m.end(), 0.0);
    model_.A().alphaProductPlusY(1.0, cPlusQx, temp_m);

    info_.error = LS_->solveNE(temp_m, y);
    if (info_.error) {
      logger_.printInfo("Error while solvingF normal equations\n");
      return true;
    }

  } else if (options_.nla == kHipoAugmentedString) {
    // obtain solution of A*A^T * y = A*(c+Qx) by solving
    // [ -I  A^T] [...] = [ c+Qx ]
    // [  A   0 ] [ y ] = [   0  ]

    std::vector<double> rhs_y(m_, 0.0);
    std::vector<double> lhs_x(n_);

    info_.error = LS_->solveAS(cPlusQx, rhs_y, lhs_x, y);
    if (info_.error) {
      logger_.printInfo("Error while solving augmented system\n");
      return true;
    }
  }
  // *********************************************************************

  // *********************************************************************
  // zl, zu starting point
  // *********************************************************************
  // compute c + Q * x - A^T * y and store in zl
  zl = cPlusQx;
  model_.A().alphaProductPlusY(-1.0, y, zl, true);

  // split result between zl and zu
  {
    double violation = 0.0;
    for (Int i = 0; i < n_; ++i) {
      double val = zl[i];
      zl[i] = 0.0;
      zu[i] = 0.0;

      if (model_.hasLb(i) && model_.hasUb(i)) {
        zl[i] = 0.5 * val;
        zu[i] = -0.5 * val;
      } else if (model_.hasLb(i)) {
        zl[i] = val;
      } else if (model_.hasUb(i)) {
        zu[i] = -val;
      }

      violation = std::min(violation, zl[i]);
      violation = std::min(violation, zu[i]);
    }

    // shift to be positive

    violation = 1.0 + std::max(0.0, -1.5 * violation);
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        zl[i] += violation;
      }
      if (model_.hasUb(i)) {
        zu[i] += violation;
      }
    }
  }
  // *********************************************************************

  // *********************************************************************
  // improve centrality
  // *********************************************************************
  {
    double xsum{1.0};
    double zsum{1.0};
    double mu{1.0};

    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        xsum += xl[i];
        zsum += zl[i];
        mu += xl[i] * zl[i];
      }
      if (model_.hasUb(i)) {
        xsum += xu[i];
        zsum += zu[i];
        mu += xu[i] * zu[i];
      }
    }

    double dx = 0.5 * mu / zsum;
    double dz = 0.5 * mu / xsum;

    vectorAdd(xl, dx);
    vectorAdd(xu, dx);
    for (Int i = 0; i < n_; ++i) {
      if (model_.hasLb(i)) {
        zl[i] += dz;
      }
      if (model_.hasUb(i)) {
        zu[i] += dz;
      }
    }
  }
  // *********************************************************************

  return false;
}

void Solver::sigmaAffine() {
  const bool small_steps =
      std::min(alpha_primal_, alpha_dual_) < kSigmaAffineSmallStep;
  sigma_ = small_steps ? sigmaFromStepsizes() : kSigmaAffine;
  sigma_ = centring_.apply(sigma_);

  it_->history.back().sigma_aff = sigma_;
}

void Solver::sigmaCorrectors() {
  sigma_ = centring_.apply(sigmaFromStepsizes());

  it_->history.back().sigma = sigma_;
}

double Solver::sigmaFromStepsizes() const {
  if ((alpha_primal_ > 0.5 && alpha_dual_ > 0.5) || iter_ == 1) return 0.01;
  if (alpha_primal_ > 0.2 && alpha_dual_ > 0.2) return 0.1;
  if (alpha_primal_ > 0.1 && alpha_dual_ > 0.1) return 0.25;
  if (alpha_primal_ > 0.05 && alpha_dual_ > 0.05) return 0.5;
  return 0.9;
}

void Solver::residualsMcc() {
  Clock clock;

  // compute right-hand side for multiple centrality correctors
  const std::vector<double>& xl = it_->xl;
  const std::vector<double>& xu = it_->xu;
  const std::vector<double>& zl = it_->zl;
  const std::vector<double>& zu = it_->zu;
  const NewtonDir& delta = it_->delta;
  Residuals& res = it_->res;

  // stepsizes of current direction
  double alpha_p, alpha_d;
  stepsToBoundary(alpha_p, alpha_d, delta);

  // compute increased stepsizes
  alpha_p = std::max(1.0, alpha_p + kMccIncreaseAlpha);
  alpha_d = std::max(1.0, alpha_d + kMccIncreaseAlpha);

  const double small = sigma_ * it_->mu * kGammaCorrector;
  const double large = sigma_ * it_->mu / kGammaCorrector;
  const double lowest = -sigma_ * it_->mu / kGammaCorrector;

  // entry of res5 or res6, given the product at the trial point
  auto correction = [&](double prod) {
    // prod is small, use something positive
    if (prod < small) return small - prod;
    // prod is large, use something negative, not lower than -sigma*mu/gamma
    if (prod > large) return std::max(large - prod, lowest);
    return 0.0;
  };

  vectorFill(res.r1, m_, 0.0);
  forVector(n_, [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) {
      res.r2[i] = 0.0;
      res.r3[i] = 0.0;
      res.r4[i] = 0.0;
      res.r5[i] = model_.hasLb(i) ? correction((xl[i] + alpha_p * delta.xl[i]) *
                                               (zl[i] + alpha_d * delta.zl[i]))
                                  : 0.0;
      res.r6[i] = model_.hasUb(i) ? correction((xu[i] + alpha_p * delta.xu[i]) *
                                               (zu[i] + alpha_d * delta.zu[i]))
                                  : 0.0;
    }
  });

  info_.times[kResidualsTime] += clock.stop();
}

isFailure Solver::centralityCorrectors() {
  // compute stepsizes of current direction
  double alpha_p_old, alpha_d_old;
  stepsToBoundary(alpha_p_old, alpha_d_old, it_->delta);

  Int cor;
  const Int max_cor = std::min(info_.correctors, controls_.max_correctors);
  for (cor = 0; cor < max_cor; ++cor) {
    residualsMcc();

    // every component is overwritten by solveNewtonSystem
    NewtonDir& corrector = corrector_;
    if (static_cast<Int>(corrector.x.size()) != n_ ||
        static_cast<Int>(corrector.y.size()) != m_)
      corrector = NewtonDir(m_, n_);
    if (solveNewtonSystem(corrector)) return true;

    double alpha_p, alpha_d;
    double wp = alpha_p_old * alpha_d_old;
    double wd = wp;
    bestWeight(it_->delta, corrector, wp, wd, alpha_p, alpha_d);

    const double min_increase = kMccIncreaseAlpha * kMccIncreaseMin;

    if (model_.qp()) {
      // For QPs, the primal and dual correctors are accepted or rejected
      // together, with the same weight, otherwise the direction does not
      // satisfy the Newton equations, because of the term Q * dx in the dual
      // residual. The corrector is accepted if it increases the smallest
      // stepsize, since primal and dual stepsizes are the same.
      if (std::min(alpha_p, alpha_d) <
          std::min(alpha_p_old, alpha_d_old) + min_increase) {
        // reject corrector
        break;
      }

      assert(wp == wd);
      vectorAdd(it_->delta.x, 1.0, corrector.x, wp);
      vectorAdd(it_->delta.xl, 1.0, corrector.xl, wp);
      vectorAdd(it_->delta.xu, 1.0, corrector.xu, wp);
      vectorAdd(it_->delta.y, 1.0, corrector.y, wd);
      vectorAdd(it_->delta.zl, 1.0, corrector.zl, wd);
      vectorAdd(it_->delta.zu, 1.0, corrector.zu, wd);
      alpha_p_old = alpha_p;
      alpha_d_old = alpha_d;

    } else {
      if (alpha_p < alpha_p_old + min_increase &&
          alpha_d < alpha_d_old + min_increase) {
        // reject corrector
        break;
      }

      if (alpha_p >= alpha_p_old + min_increase) {
        // accept primal corrector
        vectorAdd(it_->delta.x, 1.0, corrector.x, wp);
        vectorAdd(it_->delta.xl, 1.0, corrector.xl, wp);
        vectorAdd(it_->delta.xu, 1.0, corrector.xu, wp);
        alpha_p_old = alpha_p;
      }
      if (alpha_d >= alpha_d_old + min_increase) {
        // accept dual corrector
        vectorAdd(it_->delta.y, 1.0, corrector.y, wd);
        vectorAdd(it_->delta.zl, 1.0, corrector.zl, wd);
        vectorAdd(it_->delta.zu, 1.0, corrector.zu, wd);
        alpha_d_old = alpha_d;
      }
    }

    if (alpha_p > 0.95 && alpha_d > 0.95) {
      // stepsizes are large enough, stop
      ++cor;
      break;
    }

    // else, keep computing correctors
  }

  it_->history.back().correctors = cor;

  return false;
}

void Solver::bestWeight(const NewtonDir& delta, const NewtonDir& corrector,
                        double& wp, double& wd, double& alpha_p,
                        double& alpha_d) const {
  // Find the best primal and dual weights for the corrector in the interval
  // [alpha_p_old * alpha_d_old, 1].
  // Upon return, wp and wd are the optimal weights, alpha_p and alpha_d are
  // the corresponding stepsizes.

  // keep track of best stepsizes
  alpha_p = 0.0;
  alpha_d = 0.0;

  // initial weight
  double w = wp;

  // divide interval into 9 points
  const double step = (1.0 - w) / 8;

  // For QPs, primal and dual weights must be the same (see
  // centralityCorrectors), and the weight is chosen to maximise the smallest
  // stepsize.
  const bool same_weight = model_.qp();

  // for each weight, compute stepsizes and save best ones
  std::vector<double> weights;
  for (; w <= 1.0; w += step) {
    weights.push_back(w);
    if (step == 0.0) break;
  }
  std::vector<BoundarySteps> steps;
  stepsToBoundary(delta, &corrector, weights, steps);

  for (size_t k = 0; k < weights.size(); ++k) {
    w = weights[k];
    const double ap = steps[k].primal();
    const double ad = steps[k].dual();
    if (same_weight) {
      if (std::min(ap, ad) > std::min(alpha_p, alpha_d)) {
        alpha_p = ap;
        alpha_d = ad;
        wp = w;
        wd = w;
      }
    } else {
      if (ap > alpha_p) {
        alpha_p = ap;
        wp = w;
      }
      if (ad > alpha_d) {
        alpha_d = ad;
        wd = w;
      }
    }
  }
}

shouldTerminate Solver::checkIterate() {
  bool terminate = false;

  // Check with one parallel pass whether there is anything to report
  const bool valid =
      it_->isIterFinite() &&
      reduceVector<char>(
          n_,
          [&](Int start, Int end) -> char {
            for (Int i = start; i < end; ++i)
              if ((model_.hasLb(i) && (it_->xl[i] < 0 || it_->zl[i] < 0)) ||
                  (model_.hasUb(i) && (it_->xu[i] < 0 || it_->zu[i] < 0)))
                return false;
            return true;
          },
          [](char& a, char b) { a = a && b; });
  if (valid) return false;

  if (it_->isNan()) {
    logger_.printInfo("\nIterate is nan\n");
    info_.error = kErrorNan;
    terminate = true;
  } else if (it_->isInf()) {
    logger_.printInfo("\nIterate is inf\n");
    info_.error = kErrorNan;
    terminate = true;
  } else {
    for (Int i = 0; i < n_; ++i) {
      if ((model_.hasLb(i) && it_->xl[i] < 0) ||
          (model_.hasLb(i) && it_->zl[i] < 0) ||
          (model_.hasUb(i) && it_->xu[i] < 0) ||
          (model_.hasUb(i) && it_->zu[i] < 0)) {
        logger_.printInfo("\nIterate has negative component\n");
        info_.error = kErrorNegativeComponent;
        terminate = true;
      }
    }
  }

  return terminate;
}

void Solver::runDiagnostics() {
  // needed by the progress test; also computed in prepareIter, for termination
  it_->computeInfeasDrop(crossoverIsOn(), options_.feasibility_tol,
                         options_.optimality_tol);

  IterationRecord& record = it_->history.back();
  record.report = IterationReport{};
  record.report.iter = iter_;

  std::stringstream log_stream;
  if (iter_ > 0) {
    it_->diagnostics.stagnation(*it_, iter_, options_.feasibility_tol,
                                options_.optimality_tol, options_.crossover_tol,
                                record.report, log_stream);
    it_->diagnostics.numerical(*it_, record.report, log_stream);
    it_->diagnostics.centrality(*it_, record.report, log_stream);
  }
  it_->diagnostics.divergence(*it_, iter_, record.report);
  record.report.alpha_min = std::min(record.alpha_primal, record.alpha_dual);

  SolverCapabilities capabilities;
  capabilities.can_switch = LS_ && LS_->type() == kUpLookingType &&
                            options_.factor == kHighsChooseString;
  capabilities.can_drop_pivots =
      LS_ && LS_->canDropPivots() && options_.nla == kHipoNormalEqString;
  capabilities.can_decrease_reg = controls_.reg_p_scale > 1.0;
  const Recovery::ProposedAction proposed =
      recovery_.proposeAction(record.report, capabilities);
  record.action = proposed.action;
  record.reset_to_best = proposed.reset_to_best;

  // the short-step guard may have added messages already
  record.messages += log_stream.str();
}

shouldTerminate Solver::applyAction(IterationRecord& record) {
  // changes of regularisation take effect at the next factorisation, the
  // others at the next iteration
  const char* name = actionProperties(record.action).name;
  std::stringstream log_stream;
  switch (record.action) {
    case RecoveryAction::kDropBadPivots:
      LS_->dropBadPivots();
      log_stream << "Applied " << name << " bad pivots\n";
      break;

    case RecoveryAction::kRecentre:
      centring_.start(kRecentreSigmaMin, kRecentreIter, true);
      log_stream << "Applied " << name << ", sigma at least "
                 << sci(kRecentreSigmaMin, 0, 1) << " for up to "
                 << kRecentreIter << " iterations\n";
      break;

    case RecoveryAction::kIncreaseReg:
      controls_.reg_p_scale *= kRegPrimalIncreaseFactor;
      controls_.reg_d_scale *= kRegDualIncreaseFactor;
      log_stream << "Applied " << name << ", regularisation scales "
                 << sci(controls_.reg_p_scale, 0, 1) << " "
                 << sci(controls_.reg_d_scale, 0, 1) << "\n";
      break;

    case RecoveryAction::kDecreaseLocalReg: {
      // dual regularisation of the absorbed rows and primal regularisation of
      // the absorbed columns, down to a floor
      auto decrease = [](std::vector<double>& factors,
                         const std::vector<Int>& indices) {
        Int changed = 0;
        for (Int k : indices) {
          double& factor = factors[k];
          const double new_factor =
              std::max(factor / kLocalRegDecreaseFactor, kMinRegFactor);
          if (new_factor < factor) {
            factor = new_factor;
            ++changed;
          }
        }
        return changed;
      };
      const Int rows = decrease(controls_.reg_d_factor, absorbed_rows_);
      const Int cols = decrease(controls_.reg_p_factor, absorbed_cols_);
      if (rows + cols == 0) {
        record.messages += std::string("Would apply ") + name +
                           ", rows and columns at minimum\n";
        return false;
      }
      log_stream << "Applied " << name << " to " << rows << " rows and " << cols
                 << " columns\n";
      break;
    }

    case RecoveryAction::kDecreaseReg:
      controls_.reg_p_scale =
          std::max(1.0, controls_.reg_p_scale / kRegDecreaseFactor);
      log_stream << "Applied " << name << ", primal regularisation scale "
                 << sci(controls_.reg_p_scale, 0, 1) << "\n";
      break;

    case RecoveryAction::kUndoDecreaseReg:
      controls_.reg_p_scale *= kRegDecreaseFactor;
      log_stream << "Applied " << name << ", primal regularisation scale "
                 << sci(controls_.reg_p_scale, 0, 1) << "\n";
      break;

    case RecoveryAction::kSwitchFactorisation:
      // proposed only if possible; otherwise give up, as for stop
      if (!switchToMultifrontal()) {
        record.messages += "Could not apply switch, applied stop\n";
        terminateStagnation();
        return true;
      }
      logger_.printInfo("Switching to FactorHighs because of no progress\n");
      log_stream << "Applied " << name << " to FactorHighs\n";
      break;

    case RecoveryAction::kTerminate:
      record.messages += std::string("Applied ") + name + "\n";
      terminateStagnation();
      return true;

    case RecoveryAction::kNone:
      return false;
  }

  if (record.reset_to_best) {
    resetToBestIter(iter_);
    it_->diagnostics.clear(iter_);
    log_stream << "Reset to the best iterate\n";
  }
  record.messages += log_stream.str();
  return false;
}

shouldTerminate Solver::checkInfeasibilityOrStagnation() {
  IterationRecord& record = it_->history.back();
  if (handleInfeasible(record.report)) return true;
  if (centring_.step(record)) record.messages += "Centring finished\n";
  return applyAction(record);
}

shouldTerminate Solver::handleInfeasible(const IterationReport& report) {
  // Divergence, stagnation and a dual objective above the primal one with
  // infeasibilities that do not decrease are possible signs of infeasibility.
  const bool suspect_infeasible = report.stagnation() ||
                                  report.has(IssueType::kDivergence) ||
                                  stuckInfeasible();

  // The signs of divergence only trigger the search for a certificate. The
  // status is declared only if the certificate is verified on the original
  // problem. The point is computed and saved only when infeasibility is
  // suspected, so prev_point_ is the point of the last suspicious iteration.
  const bool have_point = model_.lpOrig() && (!model_.qp() || model_.QOrig());
  if (!suspect_infeasible || !have_point) return false;

  HighsSolution point;
  Hoptions_.output_flag = logger_.debug(2);
  getHipoNonVertexSolution(Hoptions_, *model_.lpOrig(), model_.n_orig(),
                           model_.m_orig(), model_.rhsOrig(),
                           model_.constraintsOrig(), *this,
                           HighsModelStatus::kUnknown, point);

  bool terminate = false;
  const Certificate primal_ray = checkPrimalRay(point);
  const Certificate dual_ray =
      primal_ray.valid() ? Certificate{} : checkDualRay(point);
  if (primal_ray.valid()) {
    logger_.print("=== Dual infeasible\n");
    printCertificate(primal_ray, "dual");
    setStatus(kStatusDualInfeasible);
    terminate = true;
  } else if (dual_ray.valid()) {
    logger_.print("=== Primal infeasible\n");
    printCertificate(dual_ray, "primal");
    setStatus(kStatusPrimalInfeasible);
    terminate = true;
  }

  prev_point_ = std::move(point);
  prev_point_valid_ = true;

  return terminate;
}

void Solver::printCertificate(const Certificate& certificate,
                              const char* name) const {
  if (certificate.large_radius)
    logger_.print("* Certificate: %s feasible points have norm >= %.2e\n", name,
                  certificate.radius);
  else
    logger_.print(
        "* Certificate: no %s feasible point within %.0e times the size of the "
        "current one\n",
        name, kCertificateBox);
}

bool Solver::stuckInfeasible() {
  if (getStatus1() == kStatusOptimal) return false;

  pinf_window_.push_back(it_->pinf);
  dinf_window_.push_back(it_->dinf);
  if (static_cast<Int>(pinf_window_.size()) <= kStuckWindow) return false;
  auto stuck = [](const std::vector<double>& window) {
    const size_t last = window.size() - 1;
    return window[last] > kStuckFactor * window[last - kStuckWindow];
  };
  // The infeasibilities are relative, so they may be below the tolerance while
  // the problem is infeasible in absolute terms. The gap tells the two cases
  // apart, since it does not close in the second one.
  const bool gap_open =
      it_->dobj > it_->pobj && it_->pdgap > std::sqrt(options_.optimality_tol);
  return gap_open && (stuck(pinf_window_) || stuck(dinf_window_));
}

bool Solver::dualRayBox(const std::vector<double>& ray,
                        const HighsSolution& point) const {
  // Let y be a candidate dual ray and w = A^T * y. Any x satisfies
  //  y^T * (A * x) = w^T * x.
  // Consider the box |x_j| <= s_j, with s_j = kCertificateBox * (1 + |x*_j|)
  // and x* the current point. If x is feasible and in the box, then
  //  y^T * (A * x) >= g, using the row bounds, or the activity in the box
  //  w^T * x       <= h, using the column bounds, or the box.
  // Hence, if g > h there is no feasible point in the box. The feasibility
  // tolerance is subtracted, so that there is also no point in the box that
  // satisfies all the bounds within the tolerance.
  // Unlike dualRayRadius, the box depends on the size of each variable, rather
  // than on the largest bound of the problem.
  const HighsLp& lp = *model_.lpOrig();
  const Int n = lp.num_col_;
  const Int m = lp.num_row_;
  if (m == 0) return false;

  double y_norm = 0.0;
  for (Int i = 0; i < m; ++i) y_norm = std::max(y_norm, std::abs(ray[i]));
  if (y_norm == 0.0 || !std::isfinite(y_norm)) return false;
  std::vector<double> y(m);
  for (Int i = 0; i < m; ++i) y[i] = ray[i] / y_norm;

  std::vector<double> w;
  lp.a_matrix_.productTranspose(w, y);

  std::vector<double> box(n);
  std::vector<double> activity(m, 0.0);
  for (Int j = 0; j < n; ++j) {
    box[j] = kCertificateBox * (1.0 + std::abs(point.col_value[j]));
    for (Int el = lp.a_matrix_.start_[j]; el < lp.a_matrix_.start_[j + 1]; ++el)
      activity[lp.a_matrix_.index_[el]] +=
          std::abs(lp.a_matrix_.value_[el]) * box[j];
  }

  const double tol = options_.feasibility_tol;
  for (double sign : {1.0, -1.0}) {
    double g = 0.0;
    double h = 0.0;
    double scale = 0.0;
    double slack = 0.0;
    for (Int i = 0; i < m; ++i) {
      const double v = sign * y[i];
      if (v == 0.0) continue;
      const double term = v > 0.0 ? v * std::max(lp.row_lower_[i], -activity[i])
                                  : v * std::min(lp.row_upper_[i], activity[i]);
      g += term;
      scale += std::abs(term);
      slack += std::abs(v) * tol;
    }
    for (Int j = 0; j < n; ++j) {
      const double v = sign * w[j];
      if (v == 0.0) continue;
      const double term = v > 0.0 ? v * std::min(lp.col_upper_[j], box[j])
                                  : v * std::max(lp.col_lower_[j], -box[j]);
      h += term;
      scale += std::abs(term);
      slack += std::abs(v) * tol;
    }
    // guard against cancellation in g and h
    if (g - h > slack + kCertificateTol * scale) return true;
  }
  return false;
}

bool Solver::primalRayBox(const std::vector<double>& ray,
                          const HighsSolution& point) const {
  // Let d be a candidate primal ray. As in primalRayRadius, any dual feasible
  // point (y, z) of an LP satisfies
  //  c^T * d = y^T * (A * d) + z^T * d.
  // The terms in the recession cone are nonnegative. The others are bounded
  // using the box |y_i| <= kCertificateBox * (1 + |y*_i|), and similarly for z,
  // with (y*, z*) the current point. Hence, if c^T * d is below this bound,
  // there is no dual feasible point in the box.
  const HighsLp& lp = *model_.lpOrig();
  if (model_.qp()) return false;
  const Int n = lp.num_col_;
  const Int m = lp.num_row_;
  const double sense = static_cast<double>(static_cast<HighsInt>(lp.sense_));

  double d_norm = 0.0;
  for (Int j = 0; j < n; ++j) d_norm = std::max(d_norm, std::abs(ray[j]));
  if (d_norm == 0.0 || !std::isfinite(d_norm)) return false;
  std::vector<double> d(n);
  for (Int j = 0; j < n; ++j) d[j] = ray[j] / d_norm;

  std::vector<double> Ad;
  lp.a_matrix_.product(Ad, d);

  double cd = 0.0;
  double scale = 0.0;
  double bound = 0.0;
  auto add = [&](double v, double lo, double up, double dual) {
    const bool inconsistent =
        (v < 0.0 && lo > -kHighsInf) || (v > 0.0 && up < kHighsInf);
    if (inconsistent)
      bound += std::abs(v) * kCertificateBox * (1.0 + std::abs(dual));
  };
  const double tol = options_.feasibility_tol;
  for (Int j = 0; j < n; ++j) {
    cd += sense * lp.col_cost_[j] * d[j];
    scale += std::abs(lp.col_cost_[j] * d[j]);
    bound += std::abs(d[j]) * tol;
    add(d[j], lp.col_lower_[j], lp.col_upper_[j], point.col_dual[j]);
  }
  for (Int i = 0; i < m; ++i)
    add(Ad[i], lp.row_lower_[i], lp.row_upper_[i], point.row_dual[i]);

  return -cd > bound + kCertificateTol * (scale + bound);
}

double Solver::primalRayRadius(const std::vector<double>& ray) const {
  // Let d be a candidate primal ray. Any dual feasible point (x, y, z) of the
  // problem, scaled by the sense so that it is a minimisation, satisfies
  //  c + Q * x = A^T * y + z
  // with y, z having the signs required by the bounds, so that
  //  c^T * d = -x^T * Q * d + y^T * (A * d) + z^T * d.
  // If d is in the recession cone of the column bounds and A * d is in the
  // recession cone of the row bounds, the last two terms are nonnegative.
  // Otherwise, they are bounded below by -||(y, z)||_inf * V, with V the sum of
  // the violations of the recession cones. The first term is bounded below by
  // -||x||_inf * ||Q * d||_1, which is added to V.
  // Hence, if c^T * d < 0, any dual feasible point has
  //  ||(x, y, z)||_inf >= R = -c^T * d / V.
  // Returns R, which is infinite if d is an exact primal ray, and zero if d is
  // not a descent direction. R does not depend on the scaling of d.
  const HighsLp& lp = *model_.lpOrig();
  const Int n = lp.num_col_;
  const Int m = lp.num_row_;
  const double sense = static_cast<double>(static_cast<HighsInt>(lp.sense_));

  double d_norm = 0.0;
  for (Int j = 0; j < n; ++j) d_norm = std::max(d_norm, std::abs(ray[j]));
  if (d_norm == 0.0 || !std::isfinite(d_norm)) return 0.0;
  std::vector<double> d(n);
  for (Int j = 0; j < n; ++j) d[j] = ray[j] / d_norm;

  // descent, with a guard against cancellation
  double cd = 0.0;
  double cd_scale = 0.0;
  for (Int j = 0; j < n; ++j) {
    cd += sense * lp.col_cost_[j] * d[j];
    cd_scale += std::abs(lp.col_cost_[j] * d[j]);
  }
  if (!(cd < -kCertificateTol * cd_scale)) return 0.0;

  double viol = 0.0;
  for (Int j = 0; j < n; ++j) {
    if (lp.col_lower_[j] > -kHighsInf) viol += std::max(0.0, -d[j]);
    if (lp.col_upper_[j] < kHighsInf) viol += std::max(0.0, d[j]);
  }

  std::vector<double> Ad;
  lp.a_matrix_.product(Ad, d);
  for (Int i = 0; i < m; ++i) {
    if (lp.row_lower_[i] > -kHighsInf) viol += std::max(0.0, -Ad[i]);
    if (lp.row_upper_[i] < kHighsInf) viol += std::max(0.0, Ad[i]);
  }

  if (model_.qp()) {
    std::vector<double> Qd;
    model_.QOrig()->product(d, Qd);
    for (Int j = 0; j < n; ++j) viol += std::abs(Qd[j]);
  }

  return viol > 0.0 ? -cd / viol : kHighsInf;
}

double Solver::dualRayRadius(const std::vector<double>& ray) const {
  // Let y be a candidate dual ray (Farkas certificate) and w = A^T * y. Any
  // primal feasible x,
  // with r = A * x, satisfies y^T * r = w^T * x. Each entry of y (resp w) is
  // consistent with the bounds if the row (resp column) bound on the side
  // given by its sign is finite. Then
  //  y^T * r >= g - sum_{i inconsistent} |y_i| * |r_i|
  //          >= g - ||x||_inf * sum_{i inconsistent} |y_i| * ||A_i||_1
  //  w^T * x <= h + ||x||_inf * sum_{j inconsistent} |w_j|
  // with
  //  g = sum_{i consistent} y_i * (y_i > 0 ? row_lower_i : row_upper_i)
  //  h = sum_{j consistent} w_j * (w_j > 0 ? col_upper_j : col_lower_j).
  // Hence, if g > h, any feasible x has ||x||_inf >= R = (g - h) / V, with V
  // the sum of the inconsistent terms.
  // The sign convention of the duals is irrelevant, since any y with g > h is
  // a certificate, so both y and -y are tried and the largest R is returned.
  // R is infinite if y is an exact dual ray, and zero if g <= h. R does not
  // depend on the scaling of y.
  const HighsLp& lp = *model_.lpOrig();
  const Int n = lp.num_col_;
  const Int m = lp.num_row_;
  if (m == 0) return 0.0;

  double y_norm = 0.0;
  for (Int i = 0; i < m; ++i) y_norm = std::max(y_norm, std::abs(ray[i]));
  if (y_norm == 0.0 || !std::isfinite(y_norm)) return 0.0;
  std::vector<double> y(m);
  for (Int i = 0; i < m; ++i) y[i] = ray[i] / y_norm;

  std::vector<double> w;
  lp.a_matrix_.productTranspose(w, y);

  std::vector<double> row_norm(m, 0.0);
  for (Int j = 0; j < n; ++j)
    for (Int el = lp.a_matrix_.start_[j]; el < lp.a_matrix_.start_[j + 1]; ++el)
      row_norm[lp.a_matrix_.index_[el]] += std::abs(lp.a_matrix_.value_[el]);

  // Add the contribution of entry v, using bound lo if v > 0 and bound up if
  // v < 0, to sum if the bound is finite, or to viol otherwise.
  auto add = [](double v, double lo, double up, double weight, double& sum,
                double& scale, double& viol) {
    if (v == 0.0) return;
    const double bound = v > 0 ? lo : up;
    if (std::abs(bound) >= kHighsInf) {
      viol += std::abs(v) * weight;
    } else {
      sum += v * bound;
      scale += std::abs(v * bound);
    }
  };

  double radius = 0.0;
  for (double sign : {1.0, -1.0}) {
    double g = 0.0;
    double h = 0.0;
    double scale = 0.0;
    double viol = 0.0;
    for (Int i = 0; i < m; ++i)
      add(sign * y[i], lp.row_lower_[i], lp.row_upper_[i], row_norm[i], g,
          scale, viol);
    // h is a maximum, so the bounds are swapped
    for (Int j = 0; j < n; ++j)
      add(sign * w[j], lp.col_upper_[j], lp.col_lower_[j], 1.0, h, scale, viol);

    // guard against cancellation in g and h
    if (!(g - h > kCertificateTol * std::max(scale, 1.0))) continue;

    radius = std::max(radius, viol > 0.0 ? (g - h) / viol : kHighsInf);
  }

  return radius;
}

Solver::Certificate Solver::checkPrimalRay(const HighsSolution& point) const {
  // Candidates are the current point and the displacement from the previous
  // point. If the iterates diverge, both are dominated by the direction of
  // divergence. The certificate is accepted if any dual feasible point must be
  // much larger than the problem data.
  const HighsLp& lp = *model_.lpOrig();
  if (!lp.a_matrix_.isColwise()) return {};
  const Int n = lp.num_col_;

  double radius = primalRayRadius(point.col_value);
  bool empty_box = primalRayBox(point.col_value, point);
  if (prev_point_valid_) {
    std::vector<double> d(n);
    for (Int j = 0; j < n; ++j)
      d[j] = point.col_value[j] - prev_point_.col_value[j];
    radius = std::max(radius, primalRayRadius(d));
    empty_box = empty_box || primalRayBox(d, point);
  }

  double c_norm = 0.0;
  for (Int j = 0; j < n; ++j)
    c_norm = std::max(c_norm, std::abs(lp.col_cost_[j]));
  const double threshold = kCertificateMinRadius * (1.0 + c_norm);

  logger_.printDetailed("Primal ray radius %.2e, threshold %.2e, box %s\n",
                        radius, threshold,
                        empty_box ? "empty" : "not proven empty");
  return {radius >= threshold, empty_box, radius};
}

Solver::Certificate Solver::checkDualRay(const HighsSolution& point) const {
  // Candidates are the current row duals and the displacement from the
  // previous point. If the iterates diverge, both are dominated by the
  // direction of divergence. The certificate is accepted if any feasible point
  // must be much larger than the problem data.
  const HighsLp& lp = *model_.lpOrig();
  if (!lp.a_matrix_.isColwise()) return {};
  const Int n = lp.num_col_;
  const Int m = lp.num_row_;

  double radius = dualRayRadius(point.row_dual);
  bool empty_box = dualRayBox(point.row_dual, point);
  if (prev_point_valid_) {
    std::vector<double> y(m);
    for (Int i = 0; i < m; ++i)
      y[i] = point.row_dual[i] - prev_point_.row_dual[i];
    radius = std::max(radius, dualRayRadius(y));
    empty_box = empty_box || dualRayBox(y, point);
  }

  double bound_norm = 0.0;
  for (Int j = 0; j < n; ++j) {
    if (lp.col_lower_[j] > -kHighsInf)
      bound_norm = std::max(bound_norm, std::abs(lp.col_lower_[j]));
    if (lp.col_upper_[j] < kHighsInf)
      bound_norm = std::max(bound_norm, std::abs(lp.col_upper_[j]));
  }
  for (Int i = 0; i < m; ++i) {
    if (lp.row_lower_[i] > -kHighsInf)
      bound_norm = std::max(bound_norm, std::abs(lp.row_lower_[i]));
    if (lp.row_upper_[i] < kHighsInf)
      bound_norm = std::max(bound_norm, std::abs(lp.row_upper_[i]));
  }
  const double threshold = kCertificateMinRadius * (1.0 + bound_norm);

  logger_.printDetailed("Dual ray radius %.2e, threshold %.2e, box %s\n",
                        radius, threshold,
                        empty_box ? "empty" : "not proven empty");
  return {radius >= threshold, empty_box, radius};
}

void Solver::resetAfterNan(Int iter) {
  // no best iterate saved, so no valid iterate to pass to IPX
  if (info_.error != kErrorNan || it_->best_iter < 0) return;
  resetToBestIter(iter);
  logger_.printInfo("Stopping at the best iterate because of nan\n");
  info_.error = kOk;
  // as for stop, IPX refines the best iterate, or runs crossover from it
  if (getStatus1() == kStatusOptimal)
    setStatus2(kStatusNoProgress);
  else
    setStatus1(kStatusNoProgress);
}

void Solver::terminateStagnation() {
  if (getStatus1() == kStatusOptimal) {
    assert(crossoverIsOn());
    setStatus2(kStatusNoProgress);
    resetToBestIter(iter_);
  } else {
    // The last iterate may be frozen or degraded, so the best one is checked
    // first, and the last one only if the best one fails. If neither passes,
    // the best one is kept.
    bool at_best = it_->best_iter != iter_ && it_->swapBest();
    bool accept = checkTerminationKkt(true);
    if (!accept && at_best) {
      it_->swapBest();
      accept = checkTerminationKkt(true);
      if (accept)
        at_best = false;
      else
        it_->swapBest();
    }
    if (at_best) {
      prev_point_valid_ = false;
      printOutput(true);
    }

    if (accept) {
      logger_.printw(
          "HiPO stagnated but HiGHS considers the solution acceptable\n");
      logger_.print("=== Primal-dual feasible point found\n");
      setStatus1(kStatusOptimal);
    } else {
      setStatus1(kStatusNoProgress);
    }
  }
}

shouldTerminate Solver::checkTermination() {
  bool feasible = it_->pinf < options_.feasibility_tol &&
                  it_->dinf < options_.feasibility_tol;
  bool optimal = it_->pdgap < options_.optimality_tol;

  bool terminate = false;

  if (feasible && optimal) {
    if (crossoverIsOn()) {
      if (getStatus1() != kStatusOptimal) {
        logger_.print("=== Primal-dual feasible point found\n");
        setStatus1(kStatusOptimal);
      }
      bool ready_for_crossover = it_->infeas_drop < options_.crossover_tol;
      if (ready_for_crossover) {
        logger_.print("=== Ready for crossover\n");
        terminate = true;
      }

    } else {
      terminate = checkTerminationKkt();
      if (terminate) {
        logger_.print("=== Primal-dual feasible point found\n");
        setStatus1(kStatusOptimal);
      }
    }
  }

  return terminate;
}

isSuccess Solver::checkTerminationKkt(bool stagnation) {
  if (!model_.lpOrig()) return false;
  if (model_.qp() && !model_.QOrig()) return false;

  const HighsLp& lp = *model_.lpOrig();
  HighsModelStatus model_status = HighsModelStatus::kOptimal;
  HighsInfo highs_info;
  HighsSolution highs_solution;

  // Allow kktCheck to print only in debug mode (this is a copy of highs
  // options, not the original)
  Hoptions_.output_flag = logger_.debug(2);

  getHipoNonVertexSolution(Hoptions_, lp, model_.n_orig(), model_.m_orig(),
                           model_.rhsOrig(), model_.constraintsOrig(), *this,
                           model_status, highs_solution);

  bool success = false;

  if (model_.qp()) {
    // HiGHS QP check does not check the optimality gap
    if (it_->pdgap < options_.optimality_tol) {
      std::vector<double> gradient;
      model_.QOrig()->product(highs_solution.col_value, gradient);
      for (Int i = 0; i < lp.num_col_; ++i) gradient[i] += lp.col_cost_[i];

      getKktFailures(Hoptions_, true, lp, gradient, highs_solution, highs_info);

      success = highs_info.num_primal_infeasibilities == 0 &&
                highs_info.num_dual_infeasibilities <= 0 &&
                highs_info.num_semi_infeasibilities <= 0;
    }

  } else {
    const double max_violation = stagnation ? kKktStagnationRelativeViolation
                                            : kKktMaxAllowedRelativeViolation;
    lpNoBasisKktCheck(model_status, highs_info, lp, highs_solution, Hoptions_,
                      "During HiPO solve", max_violation);
    success = model_status == HighsModelStatus::kOptimal;
  }

  if (success)
    logger_.printInfo("Kkt check successful\n");
  else
    logger_.printInfo("Kkt check failed\n");

  return success;
}

shouldTerminate Solver::checkInterrupt() {
  bool terminate = false;
  Int status = control_.interruptCheck(iter_);
  if (status) {
    setStatus((Status)status);
    terminate = true;
  }
  return terminate;
}

void Solver::resetToBestIter(Int iter, bool print) {
  bool did_reset = it_->resetBest(iter);
  if (did_reset) prev_point_valid_ = false;
  if (did_reset && print) printOutput(true);
}

isFailure Solver::initialiseLinearSolver() {
  LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, controls_, info_,
                                  *it_, logger_, control_));
  info_.error = LS_->setup();
  if (info_.error) return true;

  LS_->clear();

  // Use uplooking factorisation instead of multifrontal if
  // - very few operations needed or
  // - very few nz per column in L or
  // - multifrontal is dominated by assembly operations
  const bool should_switch_to_uplooking =
      LS_->flops() < kUplookFlopsThresh ||
      LS_->nz() < kUplookNzPerColLower * kkt_->n() ||
      LS_->flops() < kUplookSpopsRatioLower * LS_->spops() ||
      (LS_->nz() < kUplookNzPerColUpper * kkt_->n() &&
       LS_->flops() < kUplookSpopsRatioUpper * LS_->spops());

  bool do_switch;
  if (options_.factor == kHipoFactorMultifrontal)
    do_switch = false;
  else if (options_.factor == kHipoFactorUplooking)
    do_switch = true;
  else
    do_switch = should_switch_to_uplooking;

  // Up-looking may later switch to multifrontal, so check for that too
  LS_->checkMemory();

  if (do_switch) {
    LS_.reset(new UpLookingSolver(*kkt_, info_, it_->history, controls_, model_,
                                  control_));
    LS_->setup();
    LS_->clear();
  }

  return false;
}

isSuccess Solver::switchToMultifrontal() {
  if (LS_->type() != kUpLookingType || options_.factor != kHighsChooseString)
    return false;

  LS_.reset(new FactorHighsSolver(*kkt_, options_, model_, controls_, info_,
                                  *it_, logger_, control_));
  LS_->clear();
  it_->diagnostics.clear(iter_);
  info_.error = kOk;
  return true;
}

Int64 baseMemoryBytes(const Model& model, const Iterate* it,
                      const KktMatrix* kkt) {
  Int64 bytes = model.heldBytes();
  if (it) bytes += it->heldBytes();
  if (kkt) bytes += kkt->heldBytes();
  return bytes;
}

Int64 Solver::heldBytes() const {
  Int64 bytes = baseMemoryBytes(model_, it_.get(), kkt_.get());
  if (LS_) bytes += LS_->heldBytes();
  return bytes;
}

void Solver::updatePeakMemory() {
  peak_memory_ = std::max(peak_memory_, heldBytes());
}

void Solver::printHeader() const {
  if (iter_ % 20 == 0) {
    logger_.print("%5s %16s %16s %10s %10s %9s", "iter", "primal obj",
                  "dual obj", "pinf", "dinf", "gap");
    if (!options_.timeless_log) logger_.print(" %7s", "time");
    if (logger_.debug(1)) {
      if (!options_.timeless_log) logger_.print(" %6s", "mem");
      logger_.print(" %13s %13s %5s %5s %5s %17s %17s %27s", "alpha p/d",
                    "sigma af/co", "cor", "solv", "fact", "static reg p/d",
                    "min/max Theta", "(xj * zj / mu)_range_&_num");
      logger_.print(" %17s %17s %17s %8s %5s %5s %6s %13s %s", "bw/cw error",
                    "piv dyn/sgn/dom", "min/max pivot", "max reg", "2x2",
                    "inert", "free", "absorb r/c", "issues");
    }
    logger_.print("\n");
  }
}

// issue codes, followed by the recovery action taken, e.g. "RN >reg+"
static std::string issuesAndAction(const IterationRecord& record) {
  std::string s = record.report.codes();
  if (record.action != RecoveryAction::kNone)
    s += std::string(" >") + actionProperties(record.action).name;
  return s;
}

void Solver::printOutput(bool reset) const {
  printHeader();

  if (!reset) {
    logger_.print("%5d ", iter_);
  } else {
    logger_.print(" Resetting to iteration %d\n", it_->best_iter);
    logger_.print("%5d ", it_->best_iter);
  }

  logger_.print("%16.8e %16.8e %10.2e %10.2e %9.2e", it_->pobj, it_->dobj,
                it_->pinf, it_->dinf, it_->pdgap);
  if (!options_.timeless_log) logger_.print(" %7.1f", control_.elapsed());
  if (logger_.debug(1) && !reset) {
    const IterationRecord& record = it_->history.back();
    if (!options_.timeless_log)
      logger_.print(" %6.2f", heldBytes() / (1024.0 * 1024.0 * 1024.0));
    logger_.print(
        " %6.2f %6.2f %6.2f %6.2f %5d %5d %5c %8.1e %8.1e %8.1e %8.1e %8.1e "
        "%8.1e %4d %4d %8.1e",
        alpha_primal_, alpha_dual_, record.sigma_aff, record.sigma,
        record.correctors, record.num_solves,
        LinearSolverTypeToString((LinearSolverType)record.factorisation_used)
            .front(),
        controls_.baseRegP(), controls_.baseRegD(), record.min_theta,
        record.max_theta, record.min_prod, record.max_prod,
        record.num_small_prod, record.num_large_prod, record.bw_error);
    logger_.print(" %8.1e %5d %5d %5d %8.1e %8.1e %8.1e %5d %5d %6d %6d %6d %s",
                  record.cw_error, (int)record.num_dynamic_reg,
                  (int)record.num_wrong_sign, (int)record.num_reg_dominated,
                  record.min_pivot, record.max_pivot, record.max_reg,
                  (int)record.num_2x2, (int)record.wrong_inertia,
                  (int)record.num_near_free, (int)record.num_absorbed_rows,
                  (int)record.num_absorbed_cols,
                  issuesAndAction(record).c_str());
  }
  logger_.print("\n");
}

void Solver::printDiagnostics() const {
  // Print the messages stored by runDiagnostics, for each iteration that has
  // any, as
  //    iter  codes   first message
  //                  second message
  if (!it_) return;

  std::stringstream log_stream;
  bool header_printed = false;

  for (const IterationRecord& record : it_->history.records) {
    const std::string& messages = record.messages;
    if (messages.empty()) continue;

    if (!header_printed) {
      log_stream << "\nDiagnostics\n iter  issues  messages\n";
      header_printed = true;
    } else {
      log_stream << '\n';
    }

    // iteration and issue codes before the first message, blanks before the
    // others, so that the messages are aligned
    std::string codes = record.report.codes();
    if (codes.size() < 6) codes.resize(6, ' ');
    const std::string first_prefix =
        integer(record.report.iter, 5) + "  " + codes + "  ";
    const std::string other_prefix(first_prefix.size(), ' ');

    // messages are separated by newlines
    size_t start = 0;
    while (start < messages.size()) {
      size_t end = messages.find('\n', start);
      if (end == std::string::npos) end = messages.size();
      log_stream << (start == 0 ? first_prefix : other_prefix);
      log_stream.write(messages.data() + start, end - start);
      log_stream << '\n';
      start = end + 1;
    }
  }

  if (!header_printed) return;
  log_stream << "\nIssue codes:\n" << issueCodesLegend();
  logger_.printInfo("%s", log_stream.str().c_str());
}

void Solver::printInfo() const {
  std::stringstream log_stream;
  log_stream << "\nRunning HiPO\n";
  log_stream << textline("Engine:") << "adaptive\n";
  log_stream << textline("Threads:") << highs::parallel::num_threads() << '\n';

  if (!options_.timeless_log) {
    log_stream << textline("Memory limit:")
               << ((options_.memory_limit >= kHighsInf)
                       ? "none"
                       : memoryString(options_.memory_limit))
               << '\n';
  }
  logger_.print(log_stream.str().c_str());

  model_.print(logger_);
}

void Solver::printSummary() const {
  std::stringstream log_stream;

  log_stream << "\nSummary\n";
  if (!options_.timeless_log) {
    log_stream << textline("HiPO runtime:")
               << fix(control_.elapsed() - start_time_, 0, 2) << "\n";
    log_stream << textline("HiPO memory peak:") << memoryString(peak_memory_)
               << "\n";
  }

  log_stream << textline("Status:") << statusString(info_.status) << "\n";
  log_stream << textline("Status Crossover:")
             << statusString(IpxToHipoStatus(info_.ipx_info.status_crossover))
             << "\n";
  if (info_.error)
    log_stream << textline("Error:") << errorString((Error)info_.error) << "\n";

  log_stream << textline("HiPO iterations:") << integer(iter_) << "\n";
  if (info_.ipx_used)
    log_stream << textline("IPX iterations:") << integer(info_.ipx_info.iter)
               << "\n";

  if (logger_.debug(1)) {
    log_stream << textline("Correctors:") << integer(info_.correctors) << '\n';
    log_stream << textline("Factorisations:") << integer(info_.factor_number)
               << '\n';
    log_stream << textline("Solves:") << integer(info_.solve_number) << '\n';

    if (!options_.timeless_log) {
      log_stream << textline("Avg time per factorisation:")
                 << sci(info_.times[kFactoriseTime] / info_.factor_number, 0, 2)
                 << '\n';
      log_stream << textline("Avg time per solve:")
                 << sci(info_.times[kSolveTime] / info_.solve_number, 0, 2)
                 << '\n';
    }
  }
  logger_.print(log_stream.str().c_str());

  if (logger_.debug(1)) {
    logger_.print("\nTime profile\n");

    logger_.print(" Initialise           %.2f\n", info_.times[kInitialiseTime]);
    logger_.print(" Prepare iter         %.2f\n", info_.times[kPrepareTime]);
    logger_.print(" Predictor            %.2f\n", info_.times[kPredictorTime]);
    logger_.print(" Correctors           %.2f\n", info_.times[kCorrectorsTime]);
    logger_.print(" Step                 %.2f\n", info_.times[kStepTime]);
    logger_.print("\n");

    logger_.print(" 2x2 system           %.2f\n", info_.times[kSolve2x2Time]);
    logger_.print(" Recover direction    %.2f\n", info_.times[kRecoverTime]);
    logger_.print(" Residuals            %.2f\n", info_.times[kResidualsTime]);
    logger_.print("\n");

    logger_.print(" Structure NE         %.2f\n",
                  info_.times[kMatrixStructureTime_NE]);
    logger_.print(" Structure AS         %.2f\n",
                  info_.times[kMatrixStructureTime_AS]);
    logger_.print(" Matrix values        %.2f\n",
                  info_.times[kMatrixValuesTime]);

    logger_.print(" Analyse NE           %.2f\n", info_.times[kAnalyseTime_NE]);
    logger_.print(" Analyse AS           %.2f\n", info_.times[kAnalyseTime_AS]);

    logger_.print(" Factorise            %.2f\n", info_.times[kFactoriseTime]);

    logger_.print(" Solve                %.2f\n", info_.times[kSolveTime]);
    logger_.print(" Residual             %.2f\n",
                  info_.times[kRefinementResTime]);
    logger_.print(" Error                %.2f\n",
                  info_.times[kRefinementErrorTime]);
    logger_.print(" Insert/split         %.2f\n",
                  info_.times[kInsertSplitTime]);
    logger_.print("\n");
  }

  logger_.print("\n");
}

void Solver::getOriginalDims(Int& num_row, Int& num_col) const {
  num_row = model_.m_orig();
  num_col = model_.n_orig();
}
const Info& Solver::getInfo() const { return info_; }
void Solver::getInteriorSolution(
    std::vector<double>& x, std::vector<double>& xl, std::vector<double>& xu,
    std::vector<double>& slack, std::vector<double>& y, std::vector<double>& zl,
    std::vector<double>& zu) const {
  // prepare and return solution with internal format

  if (!info_.ipx_used) {
    model_.postprocess(x, xl, xu, slack, y, zl, zu, *it_);
  } else {
    ipx_lps_.GetInteriorSolution(x.data(), xl.data(), xu.data(), slack.data(),
                                 y.data(), zl.data(), zu.data());
  }
}

Int Solver::getBasicSolution(std::vector<double>& x, std::vector<double>& slack,
                             std::vector<double>& y, std::vector<double>& z,
                             Int* cbasis, Int* vbasis) const {
  return ipx_lps_.GetBasicSolution(x.data(), slack.data(), y.data(), z.data(),
                                   cbasis, vbasis);
}

void Solver::chooseNumberOfCorrectors() {
  if (kMaxCorrectors > 0) {
    // Compute estimate of effort to factorise and solve

    // Effort to factorise depends on the number of flops
    double fact_effort = LS_->flops() + 100 * LS_->spops();

    // Effort to solve depends on the number of nonzeros of L multiplied by 2,
    // because there are two sweeps through L (forward and backward).
    double solv_effort = 2.0 * LS_->nz();

    // The factorise phase uses BLAS-3 and can be parallelised, the solve
    // phase uses BLAS-2 and cannot be parallelised. To account for this, the
    // factorisation effort is multiplied by a coefficient < 1, estimated
    // empirically.
    double alpha = 1.0 / 112.0;

    double ratio = alpha * fact_effort / solv_effort;
    if (std::isnan(ratio)) ratio = 0;

    // At each ipm iteration, there are up to (1+k) directions computed, where
    // k is the number of correctors. Each direction requires up (1+f) solves,
    // where f is the number of refinement steps. So, up to (1+k)(1+f) solves
    // are performed per iteration. However, not all refinement steps are used
    // all the time, so use f/2.
    // Therefore, we want (1+k)(1+f/2) < ratio.

    double thresh = ratio / (1.0 + controls_.refine_max_iter / 2.0) - 1;

    info_.correctors = std::floor(thresh);
    info_.correctors = std::max(info_.correctors, (Int)1);
    info_.correctors = std::min(info_.correctors, kMaxCorrectors);

  } else {
    info_.correctors = -kMaxCorrectors;
  }
}

bool Solver::solved() const { return info_.status >= kStatusTypeSolved; }
bool Solver::stopped() const {
  return info_.status > kStatusTypeStopped && info_.status < kStatusTypeFailed;
}
bool Solver::failed() const {
  return info_.status > kStatusTypeFailed && info_.status < kStatusTypeSolved;
}
bool Solver::statusAllowsCrossover() const {
  return getStatus1() == kStatusOptimal;
}
bool Solver::statusNeedsRefinement() const {
  return getStatus1() == kStatusNoProgress;
}
bool Solver::refinementIsOn() const {
  return options_.refine_with_ipx && !model_.qp();
}
bool Solver::crossoverIsOn() const {
  return options_.crossover == kHighsOnString && !model_.qp();
}

bool Solver::errorOrInterrupt() const {
  return getStatus() == kStatusTimeLimit ||
         getStatus() == kStatusUserInterrupt || info_.error;
}

// status1 should only be set if status2 is empty.
// status2 should only be set if status1 is optimal or imprecise.
// final status should consider status2 if non empty, or status 1 otherwise.

void Solver::setStatus1(Status status) {
  assert(getStatus2() == kStatusNotSet);
  status_phase1 = status;
}
void Solver::setStatus2(Status status) {
  assert(getStatus1() == kStatusOptimal || getStatus1() == kStatusImprecise);
  status_phase2 = status;
}
void Solver::setStatus(Status status) {
  if (getStatus1() == kStatusNotSet)
    setStatus1(status);
  else
    setStatus2(status);
}

Status Solver::getStatus1() const { return status_phase1; }
Status Solver::getStatus2() const { return status_phase2; }
Status Solver::getStatus() const {
  if (getStatus2() != kStatusNotSet)
    return getStatus2();
  else
    return getStatus1();
}

void Solver::finaliseStatus() {
  info_.status = getStatus();
  if (info_.error) {
    // The time limit stops analyse and factorise by making them fail, so
    // report such a failure after the time limit as the time limit. Other
    // errors, such as NaN or failed allocation, stay errors
    const bool stoppable =
        info_.error == kErrorAnalyse || info_.error == kErrorFactorise;
    if (stoppable && control_.timeLimitReached()) {
      info_.error = kOk;
      info_.status = kStatusTimeLimit;
    } else {
      info_.status = kStatusError;
    }
  }
  if (info_.status == kStatusNotSet) info_.status = kStatusMaxIter;
}

}  // namespace hipo
