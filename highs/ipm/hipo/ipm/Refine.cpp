#include <functional>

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
  it_->residuals6x6(delta, false);
  info_.times[kRefinementResTime] += clock.stop();

  clock.start();
  double error = computeBlockwiseError(delta);
  info_.times[kRefinementErrorTime] += clock.stop();

  double old_error{};

  for (Int iter = 0; iter < controls_.refine_max_iter; ++iter) {
    if (error < controls_.refine_tol) break;

    correction.clear();
    solve6x6(correction, it_->ires);

    temp.setSum(delta, correction);

    clock.start();
    it_->residuals6x6(temp, false);
    info_.times[kRefinementResTime] += clock.stop();

    old_error = error;

    clock.start();
    error = computeBlockwiseError(temp);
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
  it_->residuals6x6(delta, true);
  info_.times[kRefinementResTime] += clock.stop();
  clock.start();
  const double cw_error = computeComponentwiseError(delta);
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

double Solver::computeBlockwiseError(const NewtonDir& delta) const {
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

  // rhs is in it_->res
  // residual of linear system is in it_->ires

  const double norm_dx = infNorm(delta.x);
  const double norm_dy = infNorm(delta.y);
  const double norm_dxl = infNorm(delta.xl);
  const double norm_dxu = infNorm(delta.xu);
  const double norm_dzl = infNorm(delta.zl);
  const double norm_dzu = infNorm(delta.zu);

  // norms of diagonal blocks
  double norm_Rd{}, norm_Rp{}, norm_xl{}, norm_xu{}, norm_zl{}, norm_zu{};
  assert((Int)it_->Rp.size() == n_ && (Int)it_->Rd.size() == m_);
  norm_Rd = infNorm(it_->Rd);
  norm_Rp = infNorm(it_->Rp);
  auto normIfBound = [&](const std::vector<double>& v, bool lower) {
    return maxVector(n_, [&](Int start, Int end) {
      double norm{};
      for (Int i = start; i < end; ++i)
        if (lower ? model_.hasLb(i) : model_.hasUb(i))
          norm = std::max(norm, std::abs(v[i]));
      return norm;
    });
  };
  norm_xl = normIfBound(it_->xl, true);
  norm_zl = normIfBound(it_->zl, true);
  norm_xu = normIfBound(it_->xu, false);
  norm_zu = normIfBound(it_->zu, false);

  double eta{};

  // First block: A * dx + Rd * dy
  eta = std::max(eta, safeRatio(infNorm(it_->ires.r1),
                                model_.normA() * norm_dx + norm_Rd * norm_dy +
                                    infNorm(it_->res.r1)));

  // Second block: dx - dxl
  eta = std::max(eta, safeRatio(infNorm(it_->ires.r2),
                                norm_dx + norm_dxl + infNorm(it_->res.r2)));

  // Third block: dx + dxu
  eta = std::max(eta, safeRatio(infNorm(it_->ires.r3),
                                norm_dx + norm_dxu + infNorm(it_->res.r3)));

  // Fourth block: A^T * dy + dzl - dzu - (Q + Rp) * dx
  eta =
      std::max(eta, safeRatio(infNorm(it_->ires.r4),
                              model_.normAt() * norm_dy + norm_dzl + norm_dzu +
                                  (model_.normQ() + norm_Rp) * norm_dx +
                                  infNorm(it_->res.r4)));

  // Fifth block: zl * dxl + xl * dzl
  eta = std::max(eta, safeRatio(infNorm(it_->ires.r5),
                                norm_zl * norm_dxl + norm_xl * norm_dzl +
                                    infNorm(it_->res.r5)));

  // Sixth block: zu * dxu + xu * dzu
  eta = std::max(eta, safeRatio(infNorm(it_->ires.r6),
                                norm_zu * norm_dxu + norm_xu * norm_dzu +
                                    infNorm(it_->res.r6)));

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

double Solver::computeComponentwiseError(const NewtonDir& delta) const {
  // Evaluate iterative refinement progress, following the algorithms in
  // "Solving sparse linear systems with sparse backward error", Arioli, Demmel,
  // Duff.

  // |6x6 matrix| * |delta| is in it_->iabs, computed together with the
  // residuals in it_->residuals6x6(delta, true).

  double inf_norm_delta{};
  inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.x));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.xl));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.xu));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.y));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.zl));
  inf_norm_delta = std::max(inf_norm_delta, infNorm(delta.zu));

  // rhs is in it_->res
  // residual of linear system is in it_->ires

  // tau_i =
  // tau_const * (one_norm_rows(big 6x6 matrix)_i * inf_norm_delta + |rhs_i|)

  const double tau_const = 1000.0 * (5 * n_ + m_) * 1e-16;
  double omega_1{}, omega_2{};

  assert((Int)it_->Rp.size() == n_ && (Int)it_->Rd.size() == m_);

  // add the contribution of the rows of a block to omega_1 and omega_2
  auto forBlock =
      [&](Int size, const std::function<void(Int, Int, double&, double&)>& f) {
        const Int chunks = size > 0 ? (size - 1) / kVectorChunk + 1 : 0;
        std::vector<double> w1(chunks), w2(chunks);
        auto run = [&](Int first, Int last) {
          for (Int c = first; c < last; ++c)
            f(c * kVectorChunk, std::min(size, (c + 1) * kVectorChunk), w1[c],
              w2[c]);
        };
        if (parallelVector(size))
          highs::parallel::for_each(0, chunks, run);
        else
          run(0, chunks);
        for (Int c = 0; c < chunks; ++c) {
          omega_1 = std::max(omega_1, w1[c]);
          omega_2 = std::max(omega_2, w2[c]);
        }
      };

  // First block
  forBlock(m_, [&](Int start, Int end, double& omega_1, double& omega_2) {
    for (Int i = start; i < end; ++i) {
      updateOmega(
          tau_const, omega_1, omega_2,
          // numerator
          std::abs(it_->ires.r1[i]),
          // denominators
          it_->iabs.r1[i], std::abs(it_->res.r1[i]),
          (model_.oneNormRows(i) + std::abs(it_->Rd[i])) * inf_norm_delta);
    }
  });

  // Second block
  forBlock(n_, [&](Int start, Int end, double& omega_1, double& omega_2) {
    for (Int i = start; i < end; ++i) {
      if (model_.hasLb(i)) {
        updateOmega(tau_const, omega_1, omega_2,
                    // numerator
                    std::abs(it_->ires.r2[i]),
                    // denominators
                    it_->iabs.r2[i], std::abs(it_->res.r2[i]),
                    2 * inf_norm_delta);
      }
    }
  });

  // Third block
  forBlock(n_, [&](Int start, Int end, double& omega_1, double& omega_2) {
    for (Int i = start; i < end; ++i) {
      if (model_.hasUb(i)) {
        updateOmega(tau_const, omega_1, omega_2,
                    // numerator
                    std::abs(it_->ires.r3[i]),
                    // denominators
                    it_->iabs.r3[i], std::abs(it_->res.r3[i]),
                    2 * inf_norm_delta);
      }
    }
  });

  // Fourth block
  forBlock(n_, [&](Int start, Int end, double& omega_1, double& omega_2) {
    for (Int i = start; i < end; ++i) {
      double one_norm_row = model_.oneNormCols(i) + 2 + std::abs(it_->Rp[i]);
      if (model_.qp()) one_norm_row += model_.oneNormQ(i);

      updateOmega(tau_const, omega_1, omega_2,
                  // numerator
                  std::abs(it_->ires.r4[i]),
                  // denominators
                  it_->iabs.r4[i], std::abs(it_->res.r4[i]),
                  one_norm_row * inf_norm_delta);
    }
  });

  // Fifth block
  forBlock(n_, [&](Int start, Int end, double& omega_1, double& omega_2) {
    for (Int i = start; i < end; ++i) {
      if (model_.hasLb(i)) {
        updateOmega(
            tau_const, omega_1, omega_2,
            // numerator
            std::abs(it_->ires.r5[i]),
            // denominators
            it_->iabs.r5[i], std::abs(it_->res.r5[i]),
            (std::abs(it_->zl[i]) + std::abs(it_->xl[i])) * inf_norm_delta);
      }
    }
  });

  // Sixth block
  forBlock(n_, [&](Int start, Int end, double& omega_1, double& omega_2) {
    for (Int i = start; i < end; ++i) {
      if (model_.hasUb(i)) {
        updateOmega(
            tau_const, omega_1, omega_2,
            // numerator
            std::abs(it_->ires.r6[i]),
            // denominators
            it_->iabs.r6[i], std::abs(it_->res.r6[i]),
            (std::abs(it_->zu[i]) + std::abs(it_->xu[i])) * inf_norm_delta);
      }
    }
  });

  return omega_1 + omega_2;
}

}  // namespace hipo