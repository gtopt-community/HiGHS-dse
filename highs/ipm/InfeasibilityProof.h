/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/InfeasibilityProof.h
 * @brief Proofs of primal or dual infeasibility from the iterates of an IPM,
 * shared by the HiPO engines
 */
#ifndef IPM_INFEASIBILITY_PROOF_H_
#define IPM_INFEASIBILITY_PROOF_H_

#include <memory>
#include <vector>

#include "lp_data/HStruct.h"
#include "lp_data/HighsLp.h"
#include "model/HighsHessian.h"

// What a candidate ray shows about the points of row_lower <= A * x <=
// row_upper, col_lower <= x <= col_upper
struct RayEvidence {
  // There is none, whatever its size
  bool proven = false;
  // As proven, but with a stricter limit for the entries of unbounded columns,
  // the rounding of their terms, and none for the relative size of the gap
  bool proven_to_rounding = false;
  // There is none within some factor of the current point. This says nothing
  // about the LP, which may have solutions that are much larger
  bool local = false;
};

// The constraints whose infeasibility is to be proved: those of an LP, or
// those of its dual
class InfeasibilityProof {
 public:
  // The constraints of the LP
  static InfeasibilityProof primal(const HighsLp& lp, double tolerance);
  // The constraints of the dual of the LP or QP. The columns are the row duals,
  // followed, for a QP, by the primal variables
  static InfeasibilityProof dual(const HighsLp& lp, const HighsHessian* Q,
                                 double tolerance);

  // Try ray, with an entry for each row, as a proof. Any feasible x satisfies
  //  ray^T * (A * x) = (A^T * ray)^T * x,
  // so there is none if the least value of the left-hand side over the row
  // bounds is larger than the largest value of the right-hand side over the
  // column bounds. A column without a finite bound on the side that matters,
  // neither its own nor one implied by the rows, must not appear in A^T * ray:
  // otherwise the proof fails, unless the entry is negligible relative to its
  // terms.
  // point is the current value of the columns, used for local evidence only.
  // Removing such entries by changing the ray can leave others, so it is tried
  // up to max_repair times
  RayEvidence check(const std::vector<double>& ray,
                    const std::vector<double>& point,
                    HighsInt max_repair = 1) const;

  // Whether a single row is a proof: within the implied bounds of the columns
  // its activity cannot meet its bounds. Costs one sweep over the matrix
  bool provenByRow() const;

  // Column bounds satisfied by any feasible point
  const std::vector<double>& impliedLower() const { return implied_lower_; }
  const std::vector<double>& impliedUpper() const { return implied_upper_; }

 private:
  void computeImpliedBounds();
  RayEvidence checkSigned(const std::vector<double>& ray, double sign,
                          const std::vector<double>& point,
                          HighsInt max_repair) const;
  // Evaluate y, whose entries have a bound on their side. open_cols are the
  // columns in A^T * y without the bound that they need, and open_size the
  // largest size of their entries relative to that of their terms
  RayEvidence evaluate(const std::vector<double>& y,
                       const std::vector<double>& point,
                       std::vector<HighsInt>& open_cols,
                       double& open_size) const;
  // Change y a little so that cols are not in A^T * y
  void clearColumns(const std::vector<HighsInt>& cols,
                    std::vector<double>& y) const;

  HighsInt num_col_ = 0;
  HighsInt num_row_ = 0;
  double tolerance_ = 0;
  // The matrix, by rows
  std::vector<HighsInt> start_;
  std::vector<HighsInt> index_;
  std::vector<double> value_;
  std::vector<double> row_lower_, row_upper_;
  std::vector<double> implied_lower_, implied_upper_;
};

// Looks for proofs of infeasibility along the iterations of an IPM
class InfeasibilityMonitor {
 public:
  enum class Verdict {
    kNone,
    kPrimalInfeasible,  // proven
    kDualInfeasible,    // proven
    // The iterates have looked like those of an infeasible problem for
    // several iterations and do not improve, but there is no proof: the IPM
    // should stop without a claim
    kStalled,
  };

  // To be called in each iteration in which infeasibility is suspected.
  // Candidate rays are point and its displacement from the previous call.
  // primal_infeas and dual_infeas are the infeasibilities of the iterate.
  // suspect_primal (resp suspect_dual) counts as local evidence of primal
  // (resp dual) infeasibility.
  Verdict check(const HighsLp& lp, const HighsHessian* Q,
                double primal_tolerance, double dual_tolerance,
                const HighsSolution& point, double primal_infeas,
                double dual_infeas, bool suspect_primal = false,
                bool suspect_dual = false);

  // To be called in the other iterations
  void notSuspected();

  // The iterate jumps, so the next displacement is meaningless
  void forgetPoint() { have_previous_ = false; }

 private:
  // Consecutive infeasibilities with local evidence
  struct Stall {
    std::vector<double> infeas;
    bool update(bool local, double value);
  };

  std::unique_ptr<InfeasibilityProof> primal_, dual_;
  std::vector<double> previous_col_value_, previous_row_dual_;
  bool have_previous_ = false;
  Stall primal_stall_, dual_stall_;
};

#endif
