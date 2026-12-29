/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HEkk.h
 * @brief Primal simplex solver for HiGHS
 */
#ifndef SIMPLEX_HEKK_H_
#define SIMPLEX_HEKK_H_

#include "ipm/InfeasibilityProof.h"
#include "lp_data/HighsCallback.h"
#include "simplex/HSimplexNla.h"
#include "simplex/HighsSimplexAnalysis.h"
#include "util/HSet.h"
#include "util/HighsHash.h"
#include "util/HighsRandom.h"

class HighsLpSolverObject;

class HEkk {
 public:
  HEkk()
      : callback_(nullptr),
        options_(nullptr),
        timer_(nullptr),
        lp_name_(""),
        model_status_(HighsModelStatus::kNotset),
        simplex_in_scaled_space_(false),
        cost_scale_(1.0),
        cost_perturbation_base_(0.0),
        cost_perturbation_max_abs_cost_(0.0),
        iteration_count_(0),
        dual_simplex_cleanup_level_(0),
        dual_simplex_phase1_cleanup_level_(0),
        previous_iteration_cycling_detected(-kHighsIInf),
        solve_bailout_(false),
        called_return_from_solve_(false),
        exit_algorithm_(SimplexAlgorithm::kNone),
        return_primal_solution_status_(0),
        return_dual_solution_status_(0),
        original_num_col_(0),
        original_num_row_(0),
        original_num_nz_(0),
        original_offset_(0.0),
        edge_weight_error_(0.0),
        build_synthetic_tick_(0.0),
        total_synthetic_tick_(0.0),
        debug_solve_call_num_(0),
        debug_basis_id_(0),
        time_report_(false),
        debug_initial_build_synthetic_tick_(0),
        debug_solve_report_(false),
        debug_iteration_report_(false),
        debug_basis_report_(false),
        debug_dual_feasible(false),
        debug_max_relative_dual_steepest_edge_weight_error(0) {
    simplex_stats_.initialise();
  }
  /**
   * @brief Interface to simplex solvers
   */
  void clear();
  void clearEkkLp();
  void clearEkkData();
  void clearEkkDualize();
  void clearEkkDualEdgeWeightData();
  void clearEkkPointers();
  void clearEkkDataInfo();
  void clearEkkControlInfo();
  void clearEkkNlaInfo();
  void clearEkkAllStatus();
  void clearEkkDataStatus();
  void clearNlaStatus();
  void clearNlaInvertStatus();
  void clearRayRecords();

  void invalidate();
  void invalidateBasisMatrix();
  void invalidateBasis();
  void invalidateBasisArtifacts();

  void updateStatus(LpAction action);
  void setNlaPointersForLpAndScale(const HighsLp& lp);
  void setNlaPointersForTrans(const HighsLp& lp);
  void setNlaRefactorInfo();
  void btran(HVector& rhs, const double expected_density);
  void ftran(HVector& rhs, const double expected_density);

  void moveLp(HighsLpSolverObject& solver_object);
  void setPointers(HighsCallback* callback, HighsOptions* options,
                   HighsTimer* timer);
  HighsSparseMatrix* getScaledAMatrixPointer();
  HighsScale* getScalePointer();

  void initialiseEkk();
  HighsStatus dualize();
  HighsStatus undualize();
  HighsStatus permute();
  HighsStatus unpermute();
  HighsStatus solve(const bool force_phase2 = false);
  HighsStatus setBasis();
  HighsStatus setBasis(const HighsBasis& highs_basis);

  void putIterate();
  HighsStatus getIterate();

  // When carry_over_dse_weights is true (and
  // kCarryOverDseWeightsWhenAddingCols is compiled in, dual steepest
  // edge weights are known and the new columns are nonbasic, so that
  // the basis is unchanged), the dual steepest edge weights of the
  // basic variables, supplied in carried_dse_weights in the order that
  // HEkk::setBasis forms the basis (basic columns in column order,
  // then basic rows in row order), are carried over instead of being
  // recomputed at the next dual simplex solve
  void addCols(
      const HighsLp& lp, const HighsSparseMatrix& scaled_a_matrix,
      const bool carry_over_dse_weights = false,
      const std::vector<double>& carried_dse_weights = std::vector<double>());
  // When carry_over_dse_weights is true (and
  // kCarryOverDseWeightsWhenAddingRows is compiled in, dual steepest
  // edge weights are known and the basis is extended with basic slacks
  // for the new rows), the dual steepest edge weights of the original
  // rows, supplied in carried_dse_weights in the order that HEkk::
  // setBasis forms the basis (basic columns in column order, then
  // basic rows in row order), are carried over - extended with unit
  // weights for the new rows - instead of being recomputed at the next
  // dual simplex solve
  void addRows(
      const HighsLp& lp, const HighsSparseMatrix& scaled_ar_matrix,
      const bool carry_over_dse_weights = false,
      const std::vector<double>& carried_dse_weights = std::vector<double>());
  // If dual steepest edge weights are known for the resident basis -
  // whose basic variables are listed in resident_basic_index, a
  // snapshot taken by the caller before the resident basis could be
  // overwritten - and the basic variables of highs_basis are the same
  // set, copy the weights to carried_dse_weights in the order that
  // HEkk::setBasis forms a basis (basic columns in column order, then
  // basic rows in row order) - the weights are identified with the
  // basic variables, not their positions in the resident basis, since
  // the order of the basic variables in the resident basis is changed
  // by INVERT and simplex iterations - returning true; otherwise
  // return false
  bool gatherCarriedDualEdgeWeights(
      const HighsBasis& highs_basis,
      const std::vector<HighsInt>& resident_basic_index,
      std::vector<double>& carried_dse_weights);
  // Restore dual steepest edge weights gathered by
  // gatherCarriedDualEdgeWeights after the basis artifacts were
  // invalidated by setting a basis (see Highs::setBasis), flagging
  // them as carried over with the scaling state of lp that they are
  // norms in
  void setCarriedDualEdgeWeights(const std::vector<double>& carried_dse_weights,
                                 const HighsLp& lp);
  void deleteCols(const HighsIndexCollection& index_collection);
  void deleteRows(const HighsIndexCollection& index_collection);
  void unscaleSimplex(const HighsLp& incumbent_lp);
  double factorSolveError();

  bool proofOfPrimalInfeasibility();
  bool proofOfPrimalInfeasibility(HVector& row_ep, const HighsInt move_out,
                                  const HighsInt row_out);

  double getValueScale(const HighsInt count, const vector<double>& value) const;
  double getMaxAbsRowValue(HighsInt row);

  void unitBtranIterativeRefinement(const HighsInt row_out, HVector& row_ep);
  void unitBtranResidual(const HighsInt row_out, const HVector& row_ep,
                         HVector& residual, double& residual_norm);

  HighsSolution getSolution();
  HighsBasis getHighsBasis(HighsLp& use_lp) const;

  const SimplexBasis& getSimplexBasis() { return basis_; }
  double computeBasisCondition(const HighsLp& lp, const bool exact = false,
                               const bool report = false) const;
  double computeBasisCondition() const {
    return computeBasisCondition(this->lp_, false, false);
  }

  void allowLuBackend(const bool allow) { simplex_nla_.allowLuBackend(allow); }
  bool nativeLuOnly() const { return simplex_nla_.nativeLuOnly(); }
  HighsStatus initialiseSimplexLpBasisAndFactor(
      const bool only_from_known_basis = false);
  void handleRankDeficiency();
  void recordSingularBasisChange(
      const std::vector<HighsInt>& singular_basicIndex);
  void useRepairedBasis();
  bool stopWithRepairedBasis(const HighsInt rank_deficiency);
  void initialisePartitionedRowwiseMatrix();
  bool lpFactorRowCompatible() const;
  bool lpFactorRowCompatible(const HighsInt expectedNumRow) const;
  std::string simplexStrategyToString(const HighsInt simplex_strategy) const;

  void zeroBasicDuals();

  // Interface methods
  void appendColsToVectors(const HighsInt num_new_col,
                           const vector<double>& colCost,
                           const vector<double>& colLower,
                           const vector<double>& colUpper);
  void appendRowsToVectors(const HighsInt num_new_row,
                           const vector<double>& rowLower,
                           const vector<double>& rowUpper);

  const HighsSimplexStats& getSimplexStats() const { return simplex_stats_; }
  void initialiseSimplexStats() { simplex_stats_.initialise(iteration_count_); }
  void reportSimplexStats(FILE* file, const std::string& message = "") const {
    simplex_stats_.report(file, message);
  }

  // Make this private later
  void chooseSimplexStrategyThreads(const HighsOptions& options,
                                    HighsSimplexInfo& info);
  // Debug methods
  void debugInitialise();
  void debugReportInitialBasis();
  void debugReporting(
      const HighsInt save_mod_recover,
      const HighsInt log_dev_level_ = kHighsLogDevLevelDetailed);
  void timeReporting(const HighsInt save_mod_recover);
  HighsDebugStatus debugRetainedDataOk(const HighsLp& lp) const;
  HighsDebugStatus debugNlaCheckInvert(
      const std::string& message, const HighsInt alt_debug_level = -1) const;
  bool debugNlaScalingOk(const HighsLp& lp) const;

  // Data members
  HighsCallback* callback_;
  HighsOptions* options_;
  HighsTimer* timer_;
  HighsSimplexAnalysis analysis_;

  HighsLp lp_;
  std::string lp_name_;
  HighsSimplexStatus status_;
  HighsSimplexInfo info_;
  HighsModelStatus model_status_;
  SimplexBasis basis_;
  HighsHashTable<uint64_t> visited_basis_;
  HighsRandom random_;
  std::vector<double> dual_edge_weight_;
  std::vector<double> scattered_dual_edge_weight_;

  // Carry-over of dual steepest edge weights when rows are added (see
  // HEkk::addRows): true when the weights in dual_edge_weight_ were
  // carried over when rows were added rather than computed by
  // HEkk::computeDualSteepestEdgeWeights, together with the scaling
  // state that they are norms in, so that a change of LP scaling
  // between adding the rows and the next dual simplex solve - which
  // changes the space that the weights are norms in - can be detected
  bool dual_edge_weights_carried_ = false;
  bool dual_edge_weights_carried_scale_has_scaling_ = false;
  HighsInt dual_edge_weights_carried_scale_strategy_ = kSimplexScaleStrategyOff;

  bool simplex_in_scaled_space_;
  HighsSparseMatrix ar_matrix_;
  HighsSparseMatrix scaled_a_matrix_;
  HSimplexNla simplex_nla_;

  // Unused, but retained since there is a const reference to this in
  // a deprecated method
  HotStart hot_start_;

  double cost_scale_;
  double cost_perturbation_base_;
  double cost_perturbation_max_abs_cost_;
  HighsInt iteration_count_;
  HighsInt dual_simplex_cleanup_level_;
  HighsInt dual_simplex_phase1_cleanup_level_;

  HighsInt previous_iteration_cycling_detected;

  bool solve_bailout_;
  bool called_return_from_solve_;
  SimplexAlgorithm exit_algorithm_;
  HighsInt return_primal_solution_status_;
  HighsInt return_dual_solution_status_;

  // Data to be retained after proving primal infeasibility
  vector<HighsInt> proof_index_;
  vector<double> proof_value_;

  // Data to be retained after computing primal or dual ray
  HighsRayRecord dual_ray_record_;
  // A ray, for the unscaled LP, that proved it infeasible but for the rounding
  // of its product with the matrix. For use if the solve ends undecided
  std::vector<double> proof_to_rounding_;
  HighsRayRecord primal_ray_record_;

  // Data to be retained when dualizing
  HighsInt original_num_col_;
  HighsInt original_num_row_;
  HighsInt original_num_nz_;
  double original_offset_;
  vector<double> original_col_cost_;
  vector<double> original_col_lower_;
  vector<double> original_col_upper_;
  vector<double> original_row_lower_;
  vector<double> original_row_upper_;
  //
  // The upper_bound_col vector accumulates the indices of boxed
  // variables, whose upper bounds are treated as additional
  // constraints.
  //
  // The upper_bound_row vector accumulates the indices of boxed
  // constraints, whose upper bounds are treated as additional
  // constraints.
  vector<HighsInt> upper_bound_col_;
  vector<HighsInt> upper_bound_row_;

  double edge_weight_error_;

  double build_synthetic_tick_;
  double total_synthetic_tick_;
  // Limit on the work of a solve, as a multiple of the work to factorize the
  // basis that it starts from, measured in synthetic ticks so that it is
  // reproducible: at the limit, the solve stops with kIterationLimit and
  // solve_work_limit_reached_ is set
  double solve_work_limit_ = kHighsInf;
  bool solve_work_limit_reached_ = false;
  double solveWork() const;
  // Between these calls, the work of successive solves is added up in units of
  // the first factorization, so that a limit holds for all of them: a clean-up
  // can be a long primal simplex solve and a short dual one after unscaling
  void startWorkAccumulation(const double limit);
  void stopWorkAccumulation();
  bool accumulate_solve_work_ = false;
  bool solve_work_started_ = false;
  // Adds the work of the loops of a primal simplex iteration that no
  // synthetic tick counts: CHUZC over all variables, and the loops over the
  // entries of the pivotal column
  void countPrimalLoopWork(const HighsInt num_scan, const HighsInt num_entry);
  // Adds the work of a PRICE from row_ep to solve_untimed_work_
  void countPriceWork(const HVector& row_ep, const bool use_col_price);
  // Work of the solve before the last factorization, and unit of the limit
  double solve_work_ = 0;
  // Work of the solve that the synthetic clock does not count, in synthetic
  // ticks: PRICE (the tableau row) and the BTRANs of the rows that dual
  // CHUZR rejects for an inaccurate edge weight.  Kept out of
  // total_synthetic_tick_ (which times the refactorizations), so only the
  // work limit sees it: on large LPs they are most of an iteration, and the
  // limit missed them
  double solve_untimed_work_ = 0;
  double solve_work_unit_ = 1;
  HighsInt debug_solve_call_num_;
  HighsInt debug_basis_id_;
  bool time_report_;
  HighsInt debug_initial_build_synthetic_tick_;
  bool debug_solve_report_;
  bool debug_iteration_report_;
  bool debug_basis_report_;
  bool debug_dual_feasible;
  double debug_max_relative_dual_steepest_edge_weight_error;

  std::vector<HighsSimplexBadBasisChangeRecord> bad_basis_change_;
  // (Leaving, entering) variables of the basis changes that made the basis with
  // this hash singular. Unlike bad_basis_change_, they are kept by INVERT
  std::vector<std::pair<HighsInt, HighsInt>> singular_basis_change_;
  uint64_t singular_basis_change_hash_ = 0;
  // Bases that backtracking has returned to in this solve, and the number of
  // times that it returned to one of them again: cycling through singular bases
  HighsHashTable<uint64_t> backtracked_basis_;
  HighsInt num_repeated_backtrack_ = 0;
  // Least infeasible basis before a clean-up, or at the end of an attempt to
  // solve the LP: the result if no attempt solves it. The primal infeasibility
  // counts first, but only by its magnitude, so that a basis isn't preferred to
  // a dual feasible one for a slightly smaller primal infeasibility. Then the
  // larger of the primal and dual infeasibilities counts
  SimplexBasis best_basis_;
  using BasisInfeasibility = std::pair<HighsInt, double>;
  BasisInfeasibility basisInfeasibility() const;
  BasisInfeasibility best_basis_infeasibility_;
  bool has_best_basis_ = false;
  // Simplex has gone on after what was a failure, or returns an earlier basis:
  // if it ends without solving the LP, the result is only optimal if it
  // satisfies the tolerances. Set in any solve of a call to Highs::run()
  bool strict_optimality_ = false;
  // Another solve follows if this one doesn't solve the LP: leave it the basis
  // of the last attempt
  bool intermediate_solve_ = false;
  // Whether primal simplex is being tried from the basis of a stalled solve,
  // before a logical one
  bool stalled_basis_attempt_ = false;
  // Whether a singular basis, or a bad basis change, was found in this solve
  bool ill_conditioned_basis_ = false;
  void recordBestBasis();
  HighsStatus returnToBestBasis(const HighsStatus return_status);
  std::vector<double> primal_phase1_dual_;

  HighsSimplexStats simplex_stats_;

 private:
  bool isUnconstrainedLp() const;
  void initialiseForSolve();
  void setSimplexOptions();
  void updateSimplexOptions();
  void initialiseSimplexLpRandomVectors();
  void setNonbasicMove();
  bool getNonsingularInverse(const HighsInt solve_phase = 0);
  bool getBacktrackingBasis();
  void putBacktrackingBasis();
  void putBacktrackingBasis(
      const vector<HighsInt>& basicIndex_before_compute_factor);
  void computePrimalObjectiveValue();
  void computeDualObjectiveValue(const HighsInt phase = 2);
  bool rebuildRefactor(HighsInt rebuild_reason);
  HighsInt computeFactor();
  HighsInt computeFactorWithNativeLu();
  // Compute the dual steepest edge weights, returning how many were computed
  // before reaching the time limit or, for the initial weights, the limit on
  // the work. If not all were computed, unit weights are used
  HighsInt computeDualSteepestEdgeWeights(const bool initial = false);
  // If the dual steepest edge weights were carried over - when rows or
  // columns were added, or when a basis with the same basic variables
  // as the resident basis was set - but the scaling of the LP has
  // changed since - so that they are no longer norms in the space of
  // the current LP - discard them by clearing
  // status_.has_dual_steepest_edge_weights, returning true
  bool discardCarriedDualEdgeWeightsIfScaleChanged();
  double computeDualSteepestEdgeWeight(const HighsInt iRow, HVector& row_ep);
  void updateDualSteepestEdgeWeights(const HighsInt row_out,
                                     const HighsInt variable_in,
                                     const HVector* column,
                                     const double new_pivotal_edge_weight,
                                     const double Kai,
                                     const double* dual_steepest_edge_array);
  void updateDualDevexWeights(const HVector* column,
                              const double new_pivotal_edge_weight);
  void resetSyntheticClock();
  void allocateWorkAndBaseArrays();
  void initialiseCost(const SimplexAlgorithm algorithm,
                      const HighsInt solve_phase, const bool perturb = false);
  void initialiseBound(const SimplexAlgorithm algorithm,
                       const HighsInt solve_phase, const bool perturb = false);
  void initialiseLpColCost();
  void initialiseLpRowCost();
  void initialiseLpColBound();
  void initialiseLpRowBound();
  void initialiseNonbasicValueAndMove();
  void pivotColumnFtran(const HighsInt iCol, HVector& col_aq);
  void unitBtran(const HighsInt iRow, HVector& row_ep);
  void fullBtran(HVector& buffer);
  void choosePriceTechnique(const HighsInt price_strategy,
                            const double row_ep_density, bool& use_col_price,
                            bool& use_row_price_w_switch) const;
  void tableauRowPrice(const bool quad_precision, const HVector& row_ep,
                       HVector& row_ap,
                       const HighsInt debug_report = kDebugReportOff);
  void fullPrice(const HVector& full_col, HVector& full_row);
  void computePrimal();
  void computeDual();
  double computeDualForTableauColumn(const HighsInt iVar,
                                     const HVector& tableau_column) const;
  bool reinvertOnNumericalTrouble(const std::string& method_name,
                                  double& numerical_trouble_measure,
                                  const double alpha_from_col,
                                  const double alpha_from_row,
                                  const double numerical_trouble_tolerance);

  void flipBound(const HighsInt iCol);
  void updateFactor(HVector* column, HVector* row_ep, HighsInt* iRow,
                    HighsInt* hint);

  void transformForUpdate(HVector* column, HVector* row_ep,
                          const HighsInt variable_in, HighsInt* row_out);

  void updatePivots(const HighsInt variable_in, const HighsInt row_out,
                    const HighsInt move_out);
  // Basis changes that dual simplex rejects take the work of an iteration,
  // but aren't counted by any iteration limit. All infeasible rows can be
  // rejected after each basis change, so limit their number per solve
  HighsInt num_rejected_basis_change_ = 0;
  HighsInt stall_iteration_count0_ = 0;
  bool dual_simplex_stalled_ = false;
  void initialiseStallRecord();
  bool dualSimplexStalled();
  HighsStatus solveStalledLp();
  bool proofFromPrimalPhase1();

  // Proof of primal infeasibility with the column bounds implied by the rows,
  // for a ray whose coefficients for infinite column bounds are small only
  // relative to its size. The implied bounds are kept during a solve
  std::shared_ptr<const InfeasibilityProof> implied_bound_proof_;
  HighsInt num_implied_bound_proof_failure_ = 0;
  bool proofWithImpliedBounds(const HVector& row_ep);
  void clearImpliedBoundProof();

  bool isBadBasisChange(const SimplexAlgorithm algorithm,
                        const HighsInt variable_in, const HighsInt row_out,
                        const HighsInt rebuild_reason);
  void updateMatrix(const HighsInt variable_in, const HighsInt variable_out);

  void computeInfeasibilitiesForReporting(
      const SimplexAlgorithm algorithm,
      const HighsInt solve_phase = kSolvePhase2);
  void computeSimplexInfeasible();
  void computeSimplexPrimalInfeasible();
  void computeSimplexDualInfeasible();
  void computeSimplexLpDualInfeasible();

  void invalidatePrimalInfeasibilityRecord();
  void invalidatePrimalMaxSumInfeasibilityRecord();
  void invalidateDualInfeasibilityRecord();
  void invalidateDualMaxSumInfeasibilityRecord();
  bool bailout();
  bool bailoutWithinIteration();
  HighsStatus returnFromEkkSolve(const HighsStatus return_status);
  HighsStatus returnFromSolve(const HighsStatus return_status);

  void initialiseAnalysis();
  std::string rebuildReason(const HighsInt rebuild_reason) const;

  void clearBadBasisChange(
      const BadBasisChangeReason reason = BadBasisChangeReason::kAll);
  void updateBadBasisChange(const HVector& col_aq, double theta_primal);

  HighsInt addBadBasisChange(const HighsInt row_out,
                             const HighsInt variable_out,
                             const HighsInt variable_in,
                             const BadBasisChangeReason reason,
                             const bool taboo = false);
  void clearBadBasisChangeTabooFlag();
  bool tabooBadBasisChange() const;
  void applyTabooRowOut(vector<double>& values, const double overwrite_with);
  void unapplyTabooRowOut(vector<double>& values);
  void applyTabooVariableIn(vector<double>& values,
                            const double overwrite_with);
  void unapplyTabooVariableIn(vector<double>& values);
  bool logicalBasis() const;
  // Methods in HEkkControl
  void initialiseControl();
  void assessDSEWeightError(const double computed_edge_weight,
                            const double updated_edge_weight);
  void updateOperationResultDensity(const double local_density,
                                    double& density) const;
  bool switchToDevex();

  // private debug methods
  HighsDebugStatus debugSimplex(const std::string& message,
                                const SimplexAlgorithm algorithm,
                                const HighsInt phase,
                                const bool initialise = false) const;
  void debugReportReinvertOnNumericalTrouble(
      const std::string& method_name, const double numerical_trouble_measure,
      const double alpha_from_col, const double alpha_from_row,
      const double numerical_trouble_tolerance, const bool reinvert) const;

  HighsDebugStatus debugUpdatedDual(const double updated_dual,
                                    const double computed_dual) const;

  HighsDebugStatus debugBasisCorrect(const HighsLp* lp = NULL) const;
  HighsDebugStatus debugBasisConsistent() const;
  HighsDebugStatus debugNonbasicFlagConsistent() const;
  HighsDebugStatus debugNonbasicMove(const HighsLp* lp = NULL) const;
  HighsDebugStatus debugOkForSolve(const SimplexAlgorithm algorithm,
                                   const HighsInt phase) const;
  bool debugWorkArraysOk(const SimplexAlgorithm algorithm,
                         const HighsInt phase) const;
  bool debugOneNonbasicMoveVsWorkArraysOk(const HighsInt var) const;

  HighsDebugStatus debugNonbasicFreeColumnSet(
      const HighsInt num_free_col, const HSet& nonbasic_free_col_set) const;
  HighsDebugStatus debugRowMatrix() const;
  HighsDebugStatus devDebugDualSteepestEdgeWeights(const std::string& message);
  HighsDebugStatus debugDualSteepestEdgeWeights(
      const HighsInt alt_debug_level = -1);
  HighsDebugStatus debugSimplexDualInfeasible(const std::string& message,
                                              const bool force_report = false);
  HighsDebugStatus debugComputeDual(const bool initialise = false) const;
  bool debugNoShiftsOrPerturbations() const;
  friend class HEkkPrimal;
  friend class HEkkDual;
  friend class HEkkDualRow;
  friend class HEkkDualRHS;  // For  HEkkDualRHS::assessOptimality
};

#endif /* SIMPLEX_HEKK_H_ */
