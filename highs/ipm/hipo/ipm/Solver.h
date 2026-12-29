#ifndef HIPO_SOLVER_H
#define HIPO_SOLVER_H

#include <array>
#include <string>
#include <vector>

#include "Centring.h"
#include "Control.h"
#include "Diagnostics.h"
#include "FactorHighsSolver.h"
#include "Info.h"
#include "Iterate.h"
#include "LinearSolver.h"
#include "Model.h"
#include "Options.h"
#include "Parameters.h"
#include "Recovery.h"
#include "Status.h"
#include "ipm/InfeasibilityProof.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/IntConfig.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "ipm/hipo/auxiliary/VectorOperations.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "ipm/ipx/lp_solver.h"
#include "lp_data/HStruct.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsInfo.h"
#include "lp_data/HighsLp.h"
#include "util/HighsSparseMatrix.h"
#include "util/HighsTimer.h"

namespace hipo {

using isFailure = bool;
using shouldTerminate = bool;
using isSuccess = bool;

class Solver {
  Model model_;
  std::unique_ptr<LinearSolver> LS_;
  std::unique_ptr<KktMatrix> kkt_;

  // FactorHighs or up-looking and their system, while the double-double
  // factorisation of option hipo_double_double_retry, with a matrix of its own,
  // is in use
  std::unique_ptr<LinearSolver> native_solver_;
  std::unique_ptr<KktMatrix> retry_kkt_;
  std::string native_nla_;
  bool retried_ = false;
  std::unique_ptr<Iterate> it_;
  Int m_{}, n_{};
  Int iter_{};
  double alpha_primal_{}, alpha_dual_{};
  double sigma_{};
  SolverControls controls_{};
  Recovery recovery_{};
  Info info_;
  Control control_;
  Options options_{};
  Options options_orig_{};
  HighsOptions Hoptions_{};
  ipx::LpSolver ipx_lps_;
  Logger logger_;
  double start_time_;

  // largest memory held at the end of an iteration, in bytes
  Int64 peak_memory_ = 0;

  // Status of ipm iterations up to pd feas solution found (potentially using
  // ipx to refine, in which case the ipx status_ipm is converted to hipo
  // status).
  Status status_phase1 = kStatusNotSet;

  // Status of ipm iterations after pd feas solution found, or status of
  // crossover if it is run, in which case ipx status_crossover is converted to
  // hipo status.
  Status status_phase2 = kStatusNotSet;

  // Looks for proofs of infeasibility in the iterations in which it is
  // suspected
  InfeasibilityMonitor infeas_monitor_;

  // See solutionBeforeRetry
  HighsSolution solution_before_retry_;
  // The ipm stopped because the problem looks infeasible, without a proof
  bool unproven_infeasible_ = false;

  // used by refine, kept to avoid allocating them at each linear system
  NewtonDir correction_{0, 0};
  NewtonDir refined_{0, 0};

  // also kept to avoid allocating them: the centrality corrector, res7 of
  // solve2x2 and the information about the last factorisation
  NewtonDir corrector_{0, 0};
  std::vector<double> res7_;
  FactorInfo factor_info_;

  // infeasibilities of each iteration, for stuckInfeasible
  std::vector<double> pinf_window_;
  std::vector<double> dinf_window_;

  // rows and columns absorbed by the regularisation at the last factorisation
  std::vector<Int> absorbed_rows_;
  std::vector<Int> absorbed_cols_;

  // centring mode, started by the centre action
  Centring centring_{};

  // columns whose primal regularisation was increased by the short-step guard
  std::vector<Int> guard_cols_;

 public:
  // ===================================================================================
  // Load an LP or QP:
  //
  //  min   obj^T * x + 1/2 * x^T * Q * x
  //  s.t.  Ax {<=,=,>=} rhs
  //        lower <= x <= upper
  //
  // Transform constraints in equalities by adding slacks to inequalities:
  //  <= : add slack    0 <= s_i <= +inf
  //  >= : add slack -inf <= s_i <=    0
  // ===================================================================================
  Int load(const HighsLp& lp, const HighsHessian& Q);

  // ===================================================================================
  // Specify options, callback and timer.
  // ===================================================================================
  void setOptions(const HighsOptions& highs_options);
  void setCallback(HighsCallback& callback);
  void setTimer(const HighsTimer& timer);

  // ===================================================================================
  // Solve the LP or QP
  // ===================================================================================
  void solve();

  // ===================================================================================
  // Extract information
  // ===================================================================================
  void getInteriorSolution(std::vector<double>& x, std::vector<double>& xl,
                           std::vector<double>& xu, std::vector<double>& slack,
                           std::vector<double>& y, std::vector<double>& zl,
                           std::vector<double>& zu) const;
  // The final point of HiPO, also if IPX ran after it
  void getHipoPoint(std::vector<double>& x, std::vector<double>& xl,
                    std::vector<double>& xu, std::vector<double>& slack,
                    std::vector<double>& y, std::vector<double>& zl,
                    std::vector<double>& zu) const;

  // HiPO's optimal solution if the crossover shortcut was used, or if IPX gave
  // no basis and crossover was tried again from HiPO's point, otherwise not
  // valid
  const HighsSolution& solutionBeforeRetry() const {
    return solution_before_retry_;
  }

  Int getBasicSolution(std::vector<double>& x, std::vector<double>& slack,
                       std::vector<double>& y, std::vector<double>& z,
                       Int* cbasis, Int* vbasis) const;
  const Info& getInfo() const;
  void getOriginalDims(Int& num_row, Int& num_col) const;

  bool solved() const;
  bool stopped() const;
  bool failed() const;

  void setIpxTimerOffset(const double offset) {
    this->ipx_lps_.setTimerOffset(offset);
  }

 private:
  void saveSolutionBeforeRetry();
  // Functions to run the various stages of the ipm
  void doSolve();
  void runIpm();
  isFailure initialise();
  shouldTerminate prepareIter();

  // ===================================================================================
  // Compute the direction of the iteration: predictor, solved again if the
  // short-step guard changes the regularisation, then correctors.
  // ===================================================================================
  isFailure computeDirection();

  isFailure predictor();

  // ===================================================================================
  // Short-step guard, for LPs: if the step of the predictor is below
  // kGuardAlpha and nearly free columns block it, multiply their primal
  // regularisation by kGuardRegFactor and return true, so that the predictor is
  // solved again.
  // ===================================================================================
  bool shortStepGuard();

  // ===================================================================================
  // Give back the default primal regularisation to the columns of the guard
  // that are no longer nearly free.
  // ===================================================================================
  void releaseGuardColumns();
  isFailure correctors();

  // ===================================================================================
  // Interface with IPX
  // ===================================================================================
  // A positive start_crossover_tol replaces options_.crossover_tol. With
  // accept_starting_point IPX makes no iteration from the point it is given
  isFailure prepareIpx(const double start_crossover_tol = 0,
                       const bool accept_starting_point = false);
  // Whether crossover starts from HiPO's point without IPX iterations
  bool useCrossoverShortcut();
  void setStatusFromIpxCrossover();
  isFailure prepareIpxStartingPoint();
  void runIpx();
  void refineWithIpx();
  void crossoverWithIpx();

  // ===================================================================================
  // Determine the maximum number of correctors to use, based on the relative
  // cost of factorisation and solve. Based on the heuristic in "Multiple
  // Centrality Corrections in a Primal-Dual Method for Linear Programming".
  // ===================================================================================
  void chooseNumberOfCorrectors();

  // ===================================================================================
  // Solve:
  //
  // ___Augmented system___
  //
  //      [ -Theta^{-1}-Q  A^T ] [ Deltax ] = [ res7 ]
  //      [ A              0   ] [ Deltay ] = [ res1 ]
  //
  // with:
  //  res7 = res4 - Xl^{-1} * (res5 + Zl * res2) + Xu^{-1} * (res6 - Zu * res3)
  //  Theta^{-1} = diag( scaling )
  //
  // (the computation of res7 takes into account only the components for which
  // the correspoding upper/lower bounds are finite)
  //
  // OR
  //
  // ___Normal equations___
  //
  //      A * (Theta^{-1}+Q)^{-1} * A^T * Deltay = res8
  //      Delta x = (Theta^{-1}+Q)^{-1} * (A^T* Deltay - res7)
  //
  // with:
  //  res8 = res1 + A * (Theta^{-1}+Q)^{-1} * res7
  //
  // NB: normal equations available only if Q is zero or diagonal.
  // ===================================================================================
  isFailure solveNewtonSystem(NewtonDir& delta);
  void solve2x2(NewtonDir& delta, const Residuals& rhs);
  void solve6x6(NewtonDir& delta, const Residuals& rhs);

  // ===================================================================================
  // Reconstruct the solution of the full Newton system:
  //
  //  Deltaxl = Deltax - res2
  //  Deltaxu = res3 - Deltax
  //  Deltazl = Xl^{-1} * (res5 - zl * Deltaxl)
  //  Deltazu = Xu^{-1} * (res6 - zu * Deltaxu)
  // ===================================================================================
  void recoverDirection(NewtonDir& delta, const Residuals& rhs);

  // ===================================================================================
  // Functions for iterative refinement on the large 6x6 system
  // ===================================================================================
  void refine(NewtonDir& delta);
  double computeComponentwiseError(const ResidualNorms& res_norms) const;
  // norms that do not change during the refinement of a direction
  struct RefineNorms {
    double Rd, Rp, xl, xu, zl, zu;
    double res[6];
  };
  RefineNorms refineNorms() const;
  double computeBlockwiseError(const ResidualNorms& res_norms,
                               const RefineNorms& norms) const;

  // ===================================================================================
  // Signals collected in it_->history, to detect numerical trouble:
  // - pivot statistics, nearly free columns, absorbed rows and columns, after
  //   each factorisation (needs it_->Rp, it_->Rd, it_->res);
  // - infinity norms of r1, r2, r3, r4 of it_->res.
  // ===================================================================================
  void recordFactorisationSignals();
  void residualNorms(double* norms) const;

  // ===================================================================================
  // Steps to boundary are computed so that
  //
  //  x  + alpha_primal * Deltax
  //  xl + alpha_primal * Deltaxl > 0     (if lower bound finite)
  //  xu + alpha_primal * Deltaxu > 0     (if upper bound finite)
  //
  //  y  + alpha_dual * Deltay
  //  zl + alpha_dual * Deltazl > 0       (if lower bound finite)
  //  zu + alpha_dual * Deltazu > 0       (if upper bound finite)
  //
  // If cor is valid, the direction used is delta + weight * cor
  // If block is valid, the blocking index is returned.
  // ===================================================================================

  // Largest steps alpha <= 1 that keep xl, xu, zl, zu nonnegative, in this
  // order, and the indices that block them, or -1
  struct BoundarySteps {
    static constexpr Int kCount = 4;
    std::array<double, kCount> alpha{{1.0, 1.0, 1.0, 1.0}};
    std::array<Int, kCount> block{{-1, -1, -1, -1}};
    double primal() const { return std::min(alpha[0], alpha[1]); }
    double dual() const { return std::min(alpha[2], alpha[3]); }
  };

  // steps to boundary for the directions delta + w * cor, for each weight w,
  // or for delta if cor is null
  void stepsToBoundary(const NewtonDir& delta, const NewtonDir* cor,
                       const std::vector<double>& weights,
                       std::vector<BoundarySteps>& steps) const;

  // primal and dual steps to boundary for a single direction
  void stepsToBoundary(double& alpha_primal, double& alpha_dual,
                       const NewtonDir& delta) const;

  // ===================================================================================
  // Find stepsizes using Mehrotra heuristic.
  // Given the steps to the boundary for xl, xu, zl, zu, and the blocking
  // indices, find stepsizes so that the primal (resp dual) blocking variable
  // produces a complementarity product not too far from the mu that would be
  // obtained using the steps to the boundary.
  // ===================================================================================
  void stepSizes();

  // ===================================================================================
  // Make the step in the Newton direction with appropriate stepsizes.
  // ===================================================================================
  void makeStep();

  // ===================================================================================
  // Compute the Mehrotra starting point.
  // This requires to solve two linear systems with matrix A*A^T.
  // ===================================================================================
  isFailure startingPoint();

  // ===================================================================================
  // Compute the sigma to use for affine scaling direction or correctors, based
  // on the smallest stepsize of the previous iteration.
  // If stepsize was large, use small sigma to reduce mu.
  // If stepsize was small, use large sigma to re-centre.
  //
  //  alpha | sigma  |   sigma    |
  //        | affine | correctors |
  //  1.0   |--------|------------|
  //        |        |    0.01    |
  //  0.5   |        |------------|
  //        |  0.01  |    0.10    |
  //  0.2   |        |------------|
  //        |        |    0.25    |
  //  0.1   |--------|------------|
  //        |  0.50  |    0.50    |
  //  0.05  |--------|------------|
  //        |  0.90  |    0.90    |
  //  0.0   |--------|------------|
  //
  // With small steps, the affine direction is re-centred too, so that it is
  // not blocked by aiming at a much smaller mu.
  // ===================================================================================
  void sigmaAffine();
  void sigmaCorrectors();
  double sigmaFromStepsizes() const;

  // ===================================================================================
  // Compute the residuals for the computation of multiple centrality
  // correctors.
  // ===================================================================================
  void residualsMcc();

  // ===================================================================================
  // Iteratively compute correctors, until they improve the stepsizes.
  // Based on Gondzio, "Multiple centrality corrections in a primal-dual method
  // for linear programming" and Colombo, Gondzio, "Further Development of
  // Multiple Centrality Correctors for Interior Point Methods".
  // ===================================================================================
  isFailure centralityCorrectors();

  // ===================================================================================
  // Given the current direction delta and the latest corrector, compute the
  // best primal and dual weights, that maximize the primal and dual stepsize.
  // ===================================================================================
  void bestWeight(const NewtonDir& delta, const NewtonDir& corrector,
                  double& wp, double& wd, double& alpha_p,
                  double& alpha_d) const;

  // ===================================================================================
  // If the current iterate is nan or inf, abort the iterations.
  // ===================================================================================
  shouldTerminate checkIterate();

  // ===================================================================================
  // Run the detectors at the end of an iteration, on its iterate and record,
  // and store the issues and messages in the record. The stagnation and
  // numerical tests run only after the first iteration.
  // ===================================================================================
  void runDiagnostics();

  // ===================================================================================
  // Apply the action chosen by recovery_ for the issues in record, resetting to
  // the best iterate if record says so. Return true if the ipm should terminate
  // (stop).
  // ===================================================================================
  shouldTerminate applyAction(IterationRecord& record);

  // ===================================================================================
  // Give up because of stagnation and set the status: accept the best iterate
  // if it passes the KKT check, otherwise the last one if it passes; if neither
  // passes, keep the best one.
  // ===================================================================================
  void terminateStagnation();

  // ===================================================================================
  // If the iterate or the direction is nan or inf, clear the error, reset to
  // the best iterate and set the status so that IPX takes over, as for stop.
  // The error stays if no best iterate was saved.
  // ===================================================================================
  void resetAfterNan(Int iter);

  // ===================================================================================
  // Check for reasons to stop other than optimality: a proof of
  // primal or dual infeasibility (see handleInfeasible), or the stop chosen by
  // recovery_ (see applyAction), using the report stored by runDiagnostics.
  // Return true if the ipm should terminate.
  // ===================================================================================
  shouldTerminate checkInfeasibilityOrStagnation();

  // True if the dual objective is above the primal one, the gap is open and the
  // primal or dual infeasibility did not halve in the last kStuckWindow
  // iterations: the usual path of a slightly infeasible problem, long before
  // the ipm diverges or stagnates. To be called once per iteration.
  bool stuckInfeasible();

  // ===================================================================================
  // If report has divergence or stagnation issues, look for a proof of primal
  // or dual infeasibility and, if there is one, set the status. Without a
  // proof, stop if the iterates have looked infeasible for long enough.
  // Return true if the ipm should terminate.
  // ===================================================================================
  shouldTerminate handleInfeasible(const IterationReport& report);

  // ===================================================================================
  // Stop as for stagnation, because the problem looks infeasible without a
  // proof. If crossover is allowed, IPX is skipped: the simplex clean-up of
  // HiGHS decides.
  // ===================================================================================
  void stopUnprovenInfeasible();

  // ===================================================================================
  // IPX claims infeasibility from the size of its objectives. Return the
  // status that can be proven from its final point, or no progress.
  // ===================================================================================
  Status proveIpxInfeasible();

  // ===================================================================================
  // Check the termination criterion:
  //  - primal infeasibility < tolerance
  //  - dual infeasiblity    < tolerance
  //  - relative dual gap    < tolerance
  // ===================================================================================
  shouldTerminate checkTermination();
  isSuccess checkTerminationKkt(bool stagnation = false);

  // ===================================================================================
  // Check for user interrupt or time limit
  // ===================================================================================
  shouldTerminate checkInterrupt();

  // ===================================================================================
  // Check and set status
  // ===================================================================================
  bool statusNeedsRefinement() const;
  bool statusAllowsCrossover() const;
  bool refinementIsOn() const;
  bool crossoverIsOn() const;
  bool errorOrInterrupt() const;

  void setStatus1(Status status);
  void setStatus2(Status status);
  void setStatus(Status status);
  Status getStatus1() const;
  Status getStatus2() const;
  Status getStatus() const;
  void finaliseStatus();

  // ===================================================================================
  // Print to screen
  // ===================================================================================
  void printInfo() const;
  void printHeader() const;
  void printOutput(bool reset = false) const;
  void printDiagnostics() const;
  void printSummary() const;

  // memory held by HiPO, in bytes
  Int64 heldBytes() const;
  void updatePeakMemory();

  void resetOptions();
  void reset();
  void resetToBestIter(Int iter, bool print = true);

  isFailure initialiseLinearSolver();
  isSuccess switchToMultifrontal();

  // Create the linear solver of option hipo_ldlt_backend. Returns false if
  // FactorHighs or up-looking are to be used.
  bool initialiseLdltBackend();
  bool usesLdltBackend() const;

  // Option hipo_double_double_retry: replace the native factorisation. Returns
  // false if this is not possible, or was done before.
  isSuccess retryInDoubleDouble();
  isSuccess restartWithMultifrontal();

  void chooseAllowedParallelism(const HighsOptions& highs_options);
};

}  // namespace hipo

#endif
