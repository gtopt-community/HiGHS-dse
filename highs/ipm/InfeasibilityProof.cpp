/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file ipm/InfeasibilityProof.cpp
 * @brief
 */
#include "ipm/InfeasibilityProof.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#include "lp_data/HConst.h"
#include "util/HighsCDouble.h"

namespace {

// Guard for the entries that are taken as zero although they exceed rounding,
// relative to the sum of the sizes of the terms in the two sides of a proof
const double kProofTol = 1e-6;
// An entry of A^T * ray is zero if it is at most this times the sum of the
// sizes of its terms. It's then zero for a matrix with relative changes of
// this size, like the changes from dropping entries of size
// small_matrix_value. The test is relative because the entries of a ray may
// have very different sizes.
const double kRayZeroTol = 1e-9;
// Entries of A^T * ray up to this size, relative as above, may be removed by a
// change of the ray, found with at most this number of iterations
const double kRepairMaxSize = 1e-2;
const HighsInt kRepairMaxIter = 200;
// Entries of the ray up to these sizes, relative to the largest, are dropped
const double kRepairDrop[] = {0.0, 1e-9, 1e-7, 1e-5, 1e-3};
// Local evidence considers points up to this many times the current one
const double kLocalBox = 1e3;
// Sweeps over the rows to find implied bounds, and their relative margin
const HighsInt kImpliedMaxSweeps = 20;
const double kImpliedMargin = 1e-9;
// The iterates stall if local evidence lasts for this many iterations, with
// an infeasibility that does not fall below this fraction of the first one
const size_t kStallWindow = 10;
const double kStallFactor = 0.9;

}  // namespace

InfeasibilityProof InfeasibilityProof::primal(const HighsLp& lp,
                                              const double tolerance) {
  InfeasibilityProof proof;
  proof.num_col_ = lp.num_col_;
  proof.num_row_ = lp.num_row_;
  proof.tolerance_ = tolerance;
  HighsSparseMatrix matrix = lp.a_matrix_;
  matrix.ensureRowwise();
  proof.start_ = std::move(matrix.start_);
  proof.index_ = std::move(matrix.index_);
  proof.value_ = std::move(matrix.value_);
  proof.row_lower_ = lp.row_lower_;
  proof.row_upper_ = lp.row_upper_;
  proof.implied_lower_ = lp.col_lower_;
  proof.implied_upper_ = lp.col_upper_;
  proof.computeImpliedBounds();
  return proof;
}

InfeasibilityProof InfeasibilityProof::dual(const HighsLp& lp,
                                            const HighsHessian* Q,
                                            const double tolerance) {
  // For a minimisation, any dual feasible point satisfies
  //  A^T * y - Q * x = c - z,
  // with z >= 0 (resp <= 0) if only the lower (resp upper) column bound is
  // finite, z = 0 if neither is, and z free if both are. Similarly for y and
  // the row bounds.
  const bool qp = Q && Q->dim_ > 0;
  const double sense = static_cast<double>(static_cast<HighsInt>(lp.sense_));
  InfeasibilityProof proof;
  proof.num_col_ = lp.num_row_ + (qp ? lp.num_col_ : 0);
  proof.num_row_ = lp.num_col_;
  proof.tolerance_ = tolerance;

  // The rows are the columns of A and, for a QP, those of -Q
  std::vector<std::vector<std::pair<HighsInt, double>>> hessian;
  if (qp) {
    hessian.resize(lp.num_col_);
    for (HighsInt j = 0; j < Q->dim_; j++) {
      for (HighsInt el = Q->start_[j]; el < Q->start_[j + 1]; el++) {
        const HighsInt i = Q->index_[el];
        const double v = -sense * Q->value_[el];
        hessian[j].emplace_back(lp.num_row_ + i, v);
        if (i != j && Q->format_ == HessianFormat::kTriangular)
          hessian[i].emplace_back(lp.num_row_ + j, v);
      }
    }
  }
  HighsSparseMatrix matrix = lp.a_matrix_;
  matrix.ensureColwise();
  if (!qp) {
    proof.start_ = std::move(matrix.start_);
    proof.index_ = std::move(matrix.index_);
    proof.value_ = std::move(matrix.value_);
  } else {
    proof.start_.push_back(0);
    for (HighsInt j = 0; j < lp.num_col_; j++) {
      for (HighsInt el = matrix.start_[j]; el < matrix.start_[j + 1]; el++) {
        proof.index_.push_back(matrix.index_[el]);
        proof.value_.push_back(matrix.value_[el]);
      }
      for (const auto& entry : hessian[j]) {
        proof.index_.push_back(entry.first);
        proof.value_.push_back(entry.second);
      }
      proof.start_.push_back(static_cast<HighsInt>(proof.index_.size()));
    }
  }

  proof.row_lower_.resize(lp.num_col_);
  proof.row_upper_.resize(lp.num_col_);
  for (HighsInt j = 0; j < lp.num_col_; j++) {
    const double cost = sense * lp.col_cost_[j];
    const bool has_lower = lp.col_lower_[j] > -kHighsInf;
    const bool has_upper = lp.col_upper_[j] < kHighsInf;
    proof.row_lower_[j] = has_lower ? -kHighsInf : cost;
    proof.row_upper_[j] = has_upper ? kHighsInf : cost;
  }
  proof.implied_lower_.assign(proof.num_col_, -kHighsInf);
  proof.implied_upper_.assign(proof.num_col_, kHighsInf);
  for (HighsInt i = 0; i < lp.num_row_; i++) {
    if (lp.row_upper_[i] >= kHighsInf) proof.implied_lower_[i] = 0;
    if (lp.row_lower_[i] <= -kHighsInf) proof.implied_upper_[i] = 0;
  }
  proof.computeImpliedBounds();
  return proof;
}

void InfeasibilityProof::computeImpliedBounds() {
  // Each row bounds each of its columns by the extreme values of the others.
  // The bounds hold for any point that satisfies all the bounds within the
  // tolerance. The sweeps alternate their direction, to follow chains of rows
  std::vector<double>& lower = implied_lower_;
  std::vector<double>& upper = implied_upper_;
  // Smaller changes are ignored, since they may go on for ever
  auto improves = [](const double change, const double bound) {
    return change > 0.5 * std::max(1.0, std::fabs(bound));
  };
  for (HighsInt sweep = 0; sweep < kImpliedMaxSweeps; sweep++) {
    bool changed = false;
    for (HighsInt k = 0; k < num_row_; k++) {
      const HighsInt i = sweep % 2 ? num_row_ - 1 - k : k;
      if (row_lower_[i] <= -kHighsInf && row_upper_[i] >= kHighsInf) continue;
      double min_sum = 0, max_sum = 0, magnitude = 0, norm = 0;
      HighsInt min_inf = 0, max_inf = 0;
      auto extremes = [&](const HighsInt el, double& lo, double& up) {
        const double a = value_[el];
        const HighsInt j = index_[el];
        lo = a > 0 ? a * lower[j] : a * upper[j];
        up = a > 0 ? a * upper[j] : a * lower[j];
      };
      for (HighsInt el = start_[i]; el < start_[i + 1]; el++) {
        if (value_[el] == 0) continue;
        double lo, up;
        extremes(el, lo, up);
        if (std::isfinite(lo)) {
          min_sum += lo;
          magnitude += std::fabs(lo);
        } else {
          min_inf++;
        }
        if (std::isfinite(up)) {
          max_sum += up;
          magnitude += std::fabs(up);
        } else {
          max_inf++;
        }
        norm += std::fabs(value_[el]);
      }
      if (min_inf > 1 && max_inf > 1) continue;
      auto margin = [&](const double bound) {
        return tolerance_ * (1.0 + norm) +
               kImpliedMargin * (magnitude + std::fabs(bound));
      };
      // The extreme values include the bounds before this row changes them
      std::vector<std::pair<HighsInt, std::pair<double, double>>> updates;
      for (HighsInt el = start_[i]; el < start_[i + 1]; el++) {
        const double a = value_[el];
        if (a == 0) continue;
        const HighsInt j = index_[el];
        double lo, up;
        extremes(el, lo, up);
        double term_upper = kHighsInf;
        double term_lower = -kHighsInf;
        const bool lo_finite = std::isfinite(lo);
        const bool up_finite = std::isfinite(up);
        if (row_upper_[i] < kHighsInf && min_inf == (lo_finite ? 0 : 1))
          term_upper = row_upper_[i] + margin(row_upper_[i]) -
                       (min_sum - (lo_finite ? lo : 0));
        if (row_lower_[i] > -kHighsInf && max_inf == (up_finite ? 0 : 1))
          term_lower = row_lower_[i] - margin(row_lower_[i]) -
                       (max_sum - (up_finite ? up : 0));
        double new_upper = a > 0 ? term_upper / a : term_lower / a;
        double new_lower = a > 0 ? term_lower / a : term_upper / a;
        if (std::isnan(new_upper)) new_upper = kHighsInf;
        if (std::isnan(new_lower)) new_lower = -kHighsInf;
        updates.push_back({j, {new_lower, new_upper}});
      }
      for (const auto& update : updates) {
        const HighsInt j = update.first;
        // Bounds that cross are left to the ray
        const double new_lower = std::min(update.second.first, upper[j]);
        if (new_lower > -kHighsInf &&
            (lower[j] <= -kHighsInf ||
             improves(new_lower - lower[j], lower[j]))) {
          lower[j] = new_lower;
          changed = true;
        }
        const double new_upper = std::max(update.second.second, lower[j]);
        if (new_upper < kHighsInf &&
            (upper[j] >= kHighsInf ||
             improves(upper[j] - new_upper, upper[j]))) {
          upper[j] = new_upper;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
}

bool InfeasibilityProof::provenByRow() const {
  for (HighsInt i = 0; i < num_row_; i++) {
    double min_sum = 0, max_sum = 0, scale = 0, norm = 0;
    for (HighsInt el = start_[i]; el < start_[i + 1]; el++) {
      const double a = value_[el];
      if (a == 0) continue;
      const double lower =
          a * (a > 0 ? implied_lower_ : implied_upper_)[index_[el]];
      const double upper =
          a * (a > 0 ? implied_upper_ : implied_lower_)[index_[el]];
      min_sum += lower;
      max_sum += upper;
      if (std::isfinite(lower)) scale += std::fabs(lower);
      if (std::isfinite(upper)) scale += std::fabs(upper);
      norm += std::fabs(a);
    }
    const double slack = tolerance_ * (1.0 + norm);
    if (min_sum > row_upper_[i] + slack +
                      kProofTol * (scale + std::fabs(row_upper_[i])) ||
        max_sum < row_lower_[i] - slack -
                      kProofTol * (scale + std::fabs(row_lower_[i])))
      return true;
  }
  return false;
}

RayEvidence InfeasibilityProof::check(const std::vector<double>& ray,
                                      const std::vector<double>& point,
                                      const HighsInt max_repair) const {
  // The sign convention of the ray is irrelevant, since both signs are tried
  assert(static_cast<HighsInt>(ray.size()) >= num_row_);
  assert(static_cast<HighsInt>(point.size()) >= num_col_);
  double norm = 0;
  for (HighsInt i = 0; i < num_row_; i++) {
    if (!std::isfinite(ray[i])) return {};
    norm = std::max(norm, std::fabs(ray[i]));
  }
  if (norm == 0) return {};
  RayEvidence evidence;
  for (const double sign : {1.0, -1.0}) {
    const RayEvidence signed_evidence =
        checkSigned(ray, sign / norm, point, max_repair);
    evidence.proven = evidence.proven || signed_evidence.proven;
    evidence.proven_to_rounding =
        evidence.proven_to_rounding || signed_evidence.proven_to_rounding;
    evidence.local = evidence.local || signed_evidence.local;
  }
  return evidence;
}

RayEvidence InfeasibilityProof::checkSigned(const std::vector<double>& ray,
                                            const double sign,
                                            const std::vector<double>& point,
                                            const HighsInt max_repair) const {
  // An entry whose row has no bound on its side is dropped: any vector may be
  // tried as a proof
  std::vector<double> y(num_row_, 0.0);
  for (HighsInt i = 0; i < num_row_; i++) {
    const double v = sign * ray[i];
    if (std::isfinite(v > 0 ? row_lower_[i] : row_upper_[i])) y[i] = v;
  }

  std::vector<HighsInt> open_cols;
  double open_size = 0;
  RayEvidence evidence = evaluate(y, point, open_cols, open_size);
  if (evidence.proven || !evidence.local || open_cols.empty()) return evidence;

  // The ray of an IPM is approximate. If it is a proof but for unbounded
  // columns, look for a close ray without them: drop the entries that are
  // negligible, for more and more of them, and change the others a little
  double largest = 0;
  for (const double v : y) largest = std::max(largest, std::fabs(v));
  for (const double drop : kRepairDrop) {
    std::vector<double> repaired = y;
    for (double& v : repaired)
      if (std::fabs(v) <= drop * largest) v = 0;
    evidence.proven = evaluate(repaired, point, open_cols, open_size).proven;
    if (open_size <= kRepairMaxSize) {
      std::vector<HighsInt> cols;
      for (HighsInt k = 0; k < max_repair; k++) {
        if (evidence.proven || open_cols.empty()) break;
        cols.insert(cols.end(), open_cols.begin(), open_cols.end());
        clearColumns(cols, repaired);
        evidence.proven =
            evaluate(repaired, point, open_cols, open_size).proven;
      }
    }
    if (evidence.proven) break;
  }
  return evidence;
}

RayEvidence InfeasibilityProof::evaluate(const std::vector<double>& y,
                                         const std::vector<double>& point,
                                         std::vector<HighsInt>& open_cols,
                                         double& open_size) const {
  // Accumulated in extended precision, so that cancellation is harmless
  HighsCDouble value = 0;
  double scale = 0;
  double slack = 0;
  std::vector<HighsCDouble> w_sum(num_col_, 0.0);
  std::vector<double> w_scale(num_col_, 0.0);
  std::vector<HighsInt> w_count(num_col_, 0);
  for (HighsInt i = 0; i < num_row_; i++) {
    if (y[i] == 0) continue;
    const double bound = y[i] > 0 ? row_lower_[i] : row_upper_[i];
    // Not after clearColumns, unless it changed a sign
    if (!std::isfinite(bound)) return {};
    value += HighsCDouble(y[i]) * bound;
    scale += std::fabs(y[i] * bound);
    slack += std::fabs(y[i]) * tolerance_;
    for (HighsInt el = start_[i]; el < start_[i + 1]; el++) {
      const HighsCDouble term = HighsCDouble(y[i]) * value_[el];
      w_sum[index_[el]] += term;
      w_scale[index_[el]] += std::fabs(double(term));
      w_count[index_[el]]++;
    }
  }

  // The largest value of w^T * x, with and without the local box
  const double eps = std::numeric_limits<double>::epsilon();
  HighsCDouble activity = 0;
  double activity_scale = 0;
  double local_activity = 0, local_scale = 0;
  open_cols.clear();
  open_size = 0;
  // Whether each entry for an unbounded column is no more than the rounding of
  // its terms. Then a point with a value of the column that closes the gap has
  // row activities whose rounding, in double precision, is as large as what is
  // gained, so it can't be found to be feasible
  bool zero_to_rounding = true;
  for (HighsInt j = 0; j < num_col_; j++) {
    if (w_scale[j] == 0) continue;
    const double w = double(w_sum[j]);
    const double lower = implied_lower_[j];
    const double upper = implied_upper_[j];
    slack += std::fabs(w) * tolerance_;

    const double bound = w > 0 ? upper : lower;
    if (std::isfinite(bound)) {
      activity += w_sum[j] * bound;
      activity_scale += std::fabs(w * bound);
      slack += (w_count[j] + 1) * eps * w_scale[j] * std::fabs(bound);
    } else {
      if (std::fabs(w) > kRayZeroTol * w_scale[j]) {
        open_cols.push_back(j);
        open_size = std::max(open_size, std::fabs(w) / w_scale[j]);
      }
      if (std::fabs(w) > (w_count[j] + 1) * eps * w_scale[j])
        zero_to_rounding = false;
    }

    if (w == 0) continue;
    const double size = std::isfinite(point[j])
                            ? kLocalBox * (1.0 + std::fabs(point[j]))
                            : kHighsInf;
    const double local_bound =
        w > 0 ? std::min(upper, size) : std::max(lower, -size);
    local_activity += w * local_bound;
    local_scale += std::fabs(w * local_bound);
  }

  RayEvidence evidence;
  const double gap = double(value - activity) - slack;
  const double margin = gap - kProofTol * (scale + activity_scale);
  const double local_margin = double(value) - local_activity - slack -
                              kProofTol * (scale + local_scale);
  evidence.proven = open_cols.empty() && margin > 0;
  evidence.proven_to_rounding =
      zero_to_rounding && gap > eps * (scale + activity_scale);
  evidence.local = evidence.proven || local_margin > 0;
  return evidence;
}

void InfeasibilityProof::clearColumns(const std::vector<HighsInt>& cols,
                                      std::vector<double>& y) const {
  // Let F be all the columns without any bound and those in cols. Find the y
  // with (A^T * y)_F = 0 with the least relative change, in 2-norm: it is
  //  y - D^2 * A_F * u, with A_F^T * D^2 * A_F * u = A_F^T * y, D = diag(y).
  // Entries that are zero stay so, and small relative changes keep the signs.
  // Solve by conjugate gradients with diagonal scaling.
  std::vector<char> in_set(num_col_, 0);
  for (HighsInt j = 0; j < num_col_; j++)
    in_set[j] =
        !std::isfinite(implied_lower_[j]) && !std::isfinite(implied_upper_[j]);
  for (const HighsInt j : cols) in_set[j] = 1;

  std::vector<double> residual(num_col_, 0.0), diagonal(num_col_, 0.0);
  std::vector<double> size(num_col_, 0.0);
  for (HighsInt i = 0; i < num_row_; i++) {
    if (y[i] == 0) continue;
    for (HighsInt el = start_[i]; el < start_[i + 1]; el++) {
      const HighsInt j = index_[el];
      if (!in_set[j]) continue;
      const double term = y[i] * value_[el];
      residual[j] += term;
      size[j] += std::fabs(term);
      diagonal[j] += term * term;
    }
  }

  std::vector<double> u(num_col_, 0.0), direction(num_col_, 0.0);
  std::vector<double> product(num_col_);
  double rho_old = 0;
  for (HighsInt iter = 0; iter < kRepairMaxIter; iter++) {
    double rho = 0;
    bool done = true;
    for (HighsInt j = 0; j < num_col_; j++) {
      if (diagonal[j] == 0) continue;
      rho += residual[j] * residual[j] / diagonal[j];
      done = done && std::fabs(residual[j]) <= 0.1 * kRayZeroTol * size[j];
    }
    if (done || !(rho > 0) || !std::isfinite(rho)) break;
    const double beta = iter > 0 ? rho / rho_old : 0;
    rho_old = rho;
    for (HighsInt j = 0; j < num_col_; j++)
      if (diagonal[j] > 0)
        direction[j] = residual[j] / diagonal[j] + beta * direction[j];

    std::fill(product.begin(), product.end(), 0.0);
    double curvature = 0;
    for (HighsInt i = 0; i < num_row_; i++) {
      if (y[i] == 0) continue;
      double sum = 0;
      for (HighsInt el = start_[i]; el < start_[i + 1]; el++)
        if (in_set[index_[el]]) sum += value_[el] * direction[index_[el]];
      sum *= y[i];
      curvature += sum * sum;
      sum *= y[i];
      for (HighsInt el = start_[i]; el < start_[i + 1]; el++)
        if (in_set[index_[el]]) product[index_[el]] += value_[el] * sum;
    }
    if (!(curvature > 0)) break;
    const double alpha = rho / curvature;
    for (HighsInt j = 0; j < num_col_; j++) {
      if (diagonal[j] == 0) continue;
      u[j] += alpha * direction[j];
      residual[j] -= alpha * product[j];
    }
  }

  for (HighsInt i = 0; i < num_row_; i++) {
    if (y[i] == 0) continue;
    double sum = 0;
    for (HighsInt el = start_[i]; el < start_[i + 1]; el++)
      if (in_set[index_[el]]) sum += value_[el] * u[index_[el]];
    const double change = y[i] * sum;
    // A change that is not small would change the sign
    y[i] = std::isfinite(change) && change < 1 ? y[i] * (1 - change) : 0.0;
  }
}

bool InfeasibilityMonitor::Stall::update(const bool local, const double value) {
  if (!local) {
    infeas.clear();
    return false;
  }
  infeas.push_back(value);
  if (infeas.size() > kStallWindow) infeas.erase(infeas.begin());
  if (infeas.size() < kStallWindow) return false;
  return *std::min_element(infeas.begin() + 1, infeas.end()) >
         kStallFactor * infeas.front();
}

void InfeasibilityMonitor::notSuspected() {
  primal_stall_.infeas.clear();
  dual_stall_.infeas.clear();
}

InfeasibilityMonitor::Verdict InfeasibilityMonitor::check(
    const HighsLp& lp, const HighsHessian* Q, const double primal_tolerance,
    const double dual_tolerance, const HighsSolution& point,
    const double primal_infeas, const double dual_infeas,
    const bool suspect_primal, const bool suspect_dual) {
  auto tryRays = [&](const InfeasibilityProof& proof,
                     const std::vector<double>& ray,
                     const std::vector<double>& previous,
                     const std::vector<double>& columns) {
    RayEvidence evidence = proof.check(ray, columns);
    if (have_previous_ && !evidence.proven) {
      std::vector<double> displacement(ray.size());
      for (size_t i = 0; i < ray.size(); i++)
        displacement[i] = ray[i] - previous[i];
      const RayEvidence other = proof.check(displacement, columns);
      evidence.proven = other.proven;
      evidence.local = evidence.local || other.local;
    }
    return evidence;
  };

  // The problem does not change along the iterations
  if (!dual_)
    dual_.reset(new InfeasibilityProof(
        InfeasibilityProof::dual(lp, Q, dual_tolerance)));
  if (!primal_)
    primal_.reset(new InfeasibilityProof(
        InfeasibilityProof::primal(lp, primal_tolerance)));

  std::vector<double> dual_columns = point.row_dual;
  if (Q && Q->dim_ > 0)
    dual_columns.insert(dual_columns.end(), point.col_value.begin(),
                        point.col_value.end());
  const RayEvidence dual =
      tryRays(*dual_, point.col_value, previous_col_value_, dual_columns);
  const RayEvidence primal = dual.proven
                                 ? RayEvidence{}
                                 : tryRays(*primal_, point.row_dual,
                                           previous_row_dual_, point.col_value);

  previous_col_value_ = point.col_value;
  previous_row_dual_ = point.row_dual;
  have_previous_ = true;

  if (dual.proven) return Verdict::kDualInfeasible;
  if (primal.proven) return Verdict::kPrimalInfeasible;
  const bool primal_stall =
      primal_stall_.update(primal.local || suspect_primal, primal_infeas);
  const bool dual_stall =
      dual_stall_.update(dual.local || suspect_dual, dual_infeas);
  return primal_stall || dual_stall ? Verdict::kStalled : Verdict::kNone;
}
