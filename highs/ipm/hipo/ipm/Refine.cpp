#include <array>

#include "Solver.h"

// Iterative refinement on the 6x6 system

namespace hipo {

void Solver::refine(NewtonDir& delta) {
  Clock clock;

  // Refinement is driven by the blockwise error; the componentwise error of
  // the final direction is computed at the end, as a check.

  NewtonDir& correction = correction_;
  NewtonDir& temp = refined_;
  if (static_cast<Int>(temp.x.size()) != n_ ||
      static_cast<Int>(temp.y.size()) != m_) {
    correction = NewtonDir(m_, n_);
    temp = NewtonDir(m_, n_);
  }

  // compute the residuals of the linear system in it_->ires
  clock.start();
  ResidualNorms res_norms = it_->residuals6x6(delta, false);
  info_.times[kRefinementResTime] += clock.stop();

  clock.start();
  const RefineNorms norms = refineNorms();
  double error = computeBlockwiseError(res_norms, norms);
  info_.times[kRefinementErrorTime] += clock.stop();

  double old_error{};

  for (Int iter = 0; iter < controls_.refine_max_iter; ++iter) {
    if (error < controls_.refine_tol) break;

    // every component is overwritten, unless the solve fails
    solve6x6(correction, it_->ires);
    if (info_.error) correction.clear();

    temp.setSum(delta, correction);

    clock.start();
    res_norms = it_->residuals6x6(temp, false);
    info_.times[kRefinementResTime] += clock.stop();

    old_error = error;

    clock.start();
    error = computeBlockwiseError(res_norms, norms);
    info_.times[kRefinementErrorTime] += clock.stop();

    // accept the correction if the error decreased
    if (error < old_error) {
      delta.swap(temp);
    } else {
      error = old_error;
      break;
    }

    // stop if the error did not decrease enough
    if (error > kRefineMinDecrease * old_error) break;
  }

  // The residuals in it_->ires may belong to a rejected correction, so they
  // are recomputed for the final direction, with |6x6 matrix| * |delta|.
  clock.start();
  res_norms = it_->residuals6x6(delta, true);
  info_.times[kRefinementResTime] += clock.stop();
  clock.start();
  const double cw_error = computeComponentwiseError(res_norms);
  info_.times[kRefinementErrorTime] += clock.stop();

  // save worst errors seen in this ipm iteration
  IterationRecord& record = it_->history.back();
  record.bw_error = std::max(record.bw_error, error);
  record.cw_error = std::max(record.cw_error, cw_error);
}

static double safeRatio(double num, double den) {
  // 0/0 is 0, num/0 is inf
  if (num == 0.0) return 0.0;
  if (den == 0.0) return kHighsInf;
  return num / den;
}

Solver::RefineNorms Solver::refineNorms() const {
  assert((Int)it_->Rp.size() == n_ && (Int)it_->Rd.size() == m_);
  const Residuals& res = it_->res;

  const std::array<double, 2> rows =
      infNorms<2>(m_, {{it_->Rd.data(), res.r1.data()}});
  const std::array<double, 6> cols =
      infNorms<6>(n_, {{it_->Rp.data(), res.r2.data(), res.r3.data(),
                        res.r4.data(), res.r5.data(), res.r6.data()}});

  // only the entries with a bound count
  const std::array<double, 4> bounds = reduceVector<std::array<double, 4>>(
      n_,
      [&](Int start, Int end) {
        std::array<double, 4> local{};
        for (Int i = start; i < end; ++i) {
          if (model_.hasLb(i)) {
            local[0] = std::max(local[0], std::abs(it_->xl[i]));
            local[2] = std::max(local[2], std::abs(it_->zl[i]));
          }
          if (model_.hasUb(i)) {
            local[1] = std::max(local[1], std::abs(it_->xu[i]));
            local[3] = std::max(local[3], std::abs(it_->zu[i]));
          }
        }
        return local;
      },
      keepMax<4>);

  RefineNorms norms;
  norms.Rd = rows[0];
  norms.Rp = cols[0];
  norms.xl = bounds[0];
  norms.xu = bounds[1];
  norms.zl = bounds[2];
  norms.zu = bounds[3];
  norms.res[0] = rows[1];
  for (Int k = 1; k < 6; ++k) norms.res[k] = cols[k];
  return norms;
}

double Solver::computeBlockwiseError(const ResidualNorms& res_norms,
                                     const RefineNorms& norms) const {
  // Normwise backward error of each block k of the 6x6 system:
  //  eta_k = ||r_k|| / (||M_k|| * ||delta|| + ||rhs_k||),
  // where r_k, M_k and rhs_k are the residual, matrix and rhs of block k, and
  // all norms are infinity norms. ||M_k|| * ||delta|| is replaced by
  // sum_j ||M_kj|| * ||delta_j||, where M_kj is the sub-block that multiplies
  // component delta_j, so that components of different size are not mixed.
  // Returns max_k eta_k.
  //
  // It does not require |A| * |dx| and similar products, so it costs O(m + n)
  // once the residual is known.

  // norms of the rhs, in it_->res, and of the diagonal blocks are in norms
  // norms of the direction and of the residuals are in res_norms
  const std::array<double, 2>& rows = res_norms.rows;
  const std::array<double, 10>& cols = res_norms.cols;
  const double norm_dy = rows[0];
  const double norm_dx = cols[0];
  const double norm_dxl = cols[1];
  const double norm_dxu = cols[2];
  const double norm_dzl = cols[3];
  const double norm_dzu = cols[4];

  double eta{};

  // First block: A * dx + Rd * dy
  eta =
      std::max(eta, safeRatio(rows[1], model_.normA() * norm_dx +
                                           norms.Rd * norm_dy + norms.res[0]));

  // Second block: dx - dxl
  eta = std::max(eta, safeRatio(cols[5], norm_dx + norm_dxl + norms.res[1]));

  // Third block: dx + dxu
  eta = std::max(eta, safeRatio(cols[6], norm_dx + norm_dxu + norms.res[2]));

  // Fourth block: A^T * dy + dzl - dzu - (Q + Rp) * dx
  eta = std::max(
      eta, safeRatio(cols[7], model_.normAt() * norm_dy + norm_dzl + norm_dzu +
                                  (model_.normQ() + norms.Rp) * norm_dx +
                                  norms.res[3]));

  // Fifth block: zl * dxl + xl * dzl
  eta =
      std::max(eta, safeRatio(cols[8], norms.zl * norm_dxl +
                                           norms.xl * norm_dzl + norms.res[4]));

  // Sixth block: zu * dxu + xu * dzu
  eta =
      std::max(eta, safeRatio(cols[9], norms.zu * norm_dxu +
                                           norms.xu * norm_dzu + norms.res[5]));

  return eta;
}

static void updateOmega(double tau_const, double& omega1, double& omega2,
                        double num, double den1, double den2, double den3) {
  // den1 = (|A| * |x|)_i
  // den2 = |b_i|
  // den3 = (|A| * e)_i * ||x||_inf
  // tau_i = tau_const * ((|A| * e)_i * ||x||_inf + |b_i|)
  const double tau = tau_const * (den3 + den2);
  if (den1 + den2 > tau) {
    double omega = num / (den1 + den2);
    omega1 = std::max(omega1, omega);
  } else {
    double omega = num / (den1 + den3);
    omega2 = std::max(omega2, omega);
  }
}

double Solver::computeComponentwiseError(const ResidualNorms& res_norms) const {
  // Evaluate iterative refinement progress, following the algorithms in
  // "Solving sparse linear systems with sparse backward error", Arioli, Demmel,
  // Duff.

  // |6x6 matrix| * |delta| is in it_->iabs, computed together with the
  // residuals in it_->residuals6x6(delta, true).

  double inf_norm_delta = res_norms.rows[0];
  for (Int k = 0; k < 5; ++k)
    inf_norm_delta = std::max(inf_norm_delta, res_norms.cols[k]);

  // rhs is in it_->res
  // residual of linear system is in it_->ires

  // tau_i =
  // tau_const * (one_norm_rows(big 6x6 matrix)_i * inf_norm_delta + |rhs_i|)

  const double tau_const = 1000.0 * (5 * n_ + m_) * 1e-16;

  assert((Int)it_->Rp.size() == n_ && (Int)it_->Rd.size() == m_);

  struct Omega {
    double omega_1 = 0.0;
    double omega_2 = 0.0;
  };
  auto combine = [](Omega& a, const Omega& b) {
    a.omega_1 = std::max(a.omega_1, b.omega_1);
    a.omega_2 = std::max(a.omega_2, b.omega_2);
  };
  const Residuals& res = it_->res;
  const Residuals& ires = it_->ires;
  const Residuals& iabs = it_->iabs;
  const bool qp = model_.qp();

  // First block
  const Omega rows = reduceVector<Omega>(
      m_,
      [&](Int start, Int end) {
        Omega w;
        for (Int i = start; i < end; ++i)
          updateOmega(
              tau_const, w.omega_1, w.omega_2, std::abs(ires.r1[i]), iabs.r1[i],
              std::abs(res.r1[i]),
              (model_.oneNormRows(i) + std::abs(it_->Rd[i])) * inf_norm_delta);
        return w;
      },
      combine);

  // Other blocks
  Omega omega = reduceVector<Omega>(
      n_,
      [&](Int start, Int end) {
        Omega w;
        for (Int i = start; i < end; ++i) {
          // Second and fifth block
          if (model_.hasLb(i)) {
            updateOmega(tau_const, w.omega_1, w.omega_2, std::abs(ires.r2[i]),
                        iabs.r2[i], std::abs(res.r2[i]), 2 * inf_norm_delta);
            updateOmega(
                tau_const, w.omega_1, w.omega_2, std::abs(ires.r5[i]),
                iabs.r5[i], std::abs(res.r5[i]),
                (std::abs(it_->zl[i]) + std::abs(it_->xl[i])) * inf_norm_delta);
          }

          // Third and sixth block
          if (model_.hasUb(i)) {
            updateOmega(tau_const, w.omega_1, w.omega_2, std::abs(ires.r3[i]),
                        iabs.r3[i], std::abs(res.r3[i]), 2 * inf_norm_delta);
            updateOmega(
                tau_const, w.omega_1, w.omega_2, std::abs(ires.r6[i]),
                iabs.r6[i], std::abs(res.r6[i]),
                (std::abs(it_->zu[i]) + std::abs(it_->xu[i])) * inf_norm_delta);
          }

          // Fourth block
          double one_norm_row =
              model_.oneNormCols(i) + 2 + std::abs(it_->Rp[i]);
          if (qp) one_norm_row += model_.oneNormQ(i);
          updateOmega(tau_const, w.omega_1, w.omega_2, std::abs(ires.r4[i]),
                      iabs.r4[i], std::abs(res.r4[i]),
                      one_norm_row * inf_norm_delta);
        }
        return w;
      },
      combine);
  combine(omega, rows);

  return omega.omega_1 + omega.omega_2;
}

}  // namespace hipo
