#include "Iterate.h"

#include <array>
#include <cmath>

#include "Parameters.h"
#include "ipm/IpxWrapper.h"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/VectorOperations.h"
#include "ipm/hipo/factorhighs/FactorHighsSettings.h"
#include "model/HighsHessianUtils.h"

namespace hipo {

static Int64 residualsBytes(const Residuals& r) {
  return vectorBytes(r.r1) + vectorBytes(r.r2) + vectorBytes(r.r3) +
         vectorBytes(r.r4) + vectorBytes(r.r5) + vectorBytes(r.r6);
}

Int64 Iterate::heldBytes() const {
  return vectorBytes(x) + vectorBytes(xl) + vectorBytes(xu) + vectorBytes(y) +
         vectorBytes(zl) + vectorBytes(zu) + residualsBytes(res) +
         residualsBytes(ires) + residualsBytes(iabs) + vectorBytes(delta.x) +
         vectorBytes(delta.y) + vectorBytes(delta.xl) + vectorBytes(delta.xu) +
         vectorBytes(delta.zl) + vectorBytes(delta.zu) + vectorBytes(scaling) +
         vectorBytes(Rp) + vectorBytes(Rd) + vectorBytes(best_x) +
         vectorBytes(best_xl) + vectorBytes(best_xu) + vectorBytes(best_y) +
         vectorBytes(best_zl) + vectorBytes(best_zu) +
         vectorBytes(history.records);
}

NewtonDir::NewtonDir(Int m, Int n)
    : x(n, 0.0), y(m, 0.0), xl(n, 0.0), xu(n, 0.0), zl(n, 0.0), zu(n, 0.0) {}

// Vectors of a direction with one entry per column; y has one per row
static const std::array<std::vector<double> NewtonDir::*, 5> kColumnVectors = {
    {&NewtonDir::x, &NewtonDir::xl, &NewtonDir::xu, &NewtonDir::zl,
     &NewtonDir::zu}};

void NewtonDir::clear() {
  forVector(static_cast<Int>(y.size()), [&](Int start, Int end) {
    std::fill(y.begin() + start, y.begin() + end, 0.0);
  });
  forVector(static_cast<Int>(x.size()), [&](Int start, Int end) {
    for (auto v : kColumnVectors)
      std::fill((this->*v).begin() + start, (this->*v).begin() + end, 0.0);
  });
}

void NewtonDir::setSum(const NewtonDir& a, const NewtonDir& b) {
  auto sum = [](std::vector<double>& v, const std::vector<double>& va,
                const std::vector<double>& vb, Int start, Int end) {
    for (Int i = start; i < end; ++i) v[i] = va[i] + vb[i];
  };
  forVector(static_cast<Int>(y.size()),
            [&](Int start, Int end) { sum(y, a.y, b.y, start, end); });
  forVector(static_cast<Int>(x.size()), [&](Int start, Int end) {
    for (auto v : kColumnVectors) sum(this->*v, a.*v, b.*v, start, end);
  });
}

void NewtonDir::swap(NewtonDir& d) {
  x.swap(d.x);
  y.swap(d.y);
  xl.swap(d.xl);
  xu.swap(d.xu);
  zl.swap(d.zl);
  zu.swap(d.zu);
}

Iterate::Iterate(Model& model_input, Info& info_input, const SolverControls& c)
    : model{model_input},
      info{info_input},
      delta(model.m(), model.n()),
      controls{c},
      diagnostics(model) {
  clearIter();
  clearRes();
  clearIres();
  min_mu = 0;
}

bool Iterate::isNan() const {
  return (isNanVector(x) || isNanVector(xl) || isNanVector(xu) ||
          isNanVector(y) || isNanVector(zl) || isNanVector(zu));
}
bool Iterate::isInf() const {
  return (isInfVector(x) || isInfVector(xl) || isInfVector(xu) ||
          isInfVector(y) || isInfVector(zl) || isInfVector(zu));
}
bool Iterate::isIterFinite() const {
  return allFinite<1>(model.m(), {{y.data()}}) &&
         allFinite<5>(model.n(),
                      {{x.data(), xl.data(), xu.data(), zl.data(), zu.data()}});
}
bool Iterate::isDirFinite(const NewtonDir& d) const {
  return allFinite<1>(model.m(), {{d.y.data()}}) &&
         allFinite<5>(model.n(), {{d.x.data(), d.xl.data(), d.xu.data(),
                                   d.zl.data(), d.zu.data()}});
}
bool Iterate::isResNan() const {
  return (isNanVector(res.r1) || isNanVector(res.r2) || isNanVector(res.r3) ||
          isNanVector(res.r4) || isNanVector(res.r5) || isNanVector(res.r6));
}
bool Iterate::isResInf() const {
  return (isInfVector(res.r1) || isInfVector(res.r2) || isInfVector(res.r3) ||
          isInfVector(res.r4) || isInfVector(res.r5) || isInfVector(res.r6));
}
bool Iterate::isDirNan(const NewtonDir& d) const {
  return (isNanVector(d.x) || isNanVector(d.xl) || isNanVector(d.xu) ||
          isNanVector(d.y) || isNanVector(d.zl) || isNanVector(d.zu));
}
bool Iterate::isDirInf(const NewtonDir& d) const {
  return (isInfVector(d.x) || isInfVector(d.xl) || isInfVector(d.xu) ||
          isInfVector(d.y) || isInfVector(d.zl) || isInfVector(d.zu));
}

void Iterate::computeMu() {
  compl_sum = 0.0;
  Int number_finite_bounds{};
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) {
      compl_sum += xl[i] * zl[i];
      ++number_finite_bounds;
    }
    if (model.hasUb(i)) {
      compl_sum += xu[i] * zu[i];
      ++number_finite_bounds;
    }
  }
  mu = compl_sum / number_finite_bounds;

  if (min_mu > 0.0)
    min_mu = std::min(min_mu, mu);
  else
    min_mu = mu;
}
void Iterate::computeScaling() {
  scaling.resize(model.n());

  // extremes of theta
  struct Extremes {
    double min = kHighsInf;
    double max = 0.0;
  };
  const Extremes theta = reduceVector<Extremes>(
      model.n(),
      [&](Int start, Int end) {
        Extremes local;
        for (Int i = start; i < end; ++i) {
          double d = 0.0;
          if (model.hasLb(i)) d += zl[i] / xl[i];
          if (model.hasUb(i)) d += zu[i] / xu[i];

          // slow down the growth of theta
          if (d < 1e-12) d = sqrt(1e-12 * d);
          scaling[i] = d;

          if (d != 0.0) {
            local.min = std::min(local.min, 1.0 / d);
            local.max = std::max(local.max, 1.0 / d);
          }
        }
        return local;
      },
      [](Extremes& a, const Extremes& b) {
        a.min = std::min(a.min, b.min);
        a.max = std::max(a.max, b.max);
      });
  history.back().min_theta = theta.min;
  history.back().max_theta = theta.max;
}
void Iterate::products() {
  struct Products {
    double min = kHighsInf;
    double max = 0.0;
    Int small = 0;
    Int large = 0;
    void add(double prod) {
      min = std::min(min, prod);
      max = std::max(max, prod);
      if (prod < kSmallProduct) ++small;
      if (prod > kLargeProduct) ++large;
    }
  };
  const Products products = reduceVector<Products>(
      model.n(),
      [&](Int start, Int end) {
        Products local;
        for (Int i = start; i < end; ++i) {
          if (model.hasLb(i)) local.add(xl[i] * zl[i] / mu);
          if (model.hasUb(i)) local.add(xu[i] * zu[i] / mu);
        }
        return local;
      },
      [](Products& a, const Products& b) {
        a.min = std::min(a.min, b.min);
        a.max = std::max(a.max, b.max);
        a.small += b.small;
        a.large += b.large;
      });
  IterationRecord& record = history.back();
  record.min_prod = products.min;
  record.max_prod = products.max;
  record.num_small_prod = products.small;
  record.num_large_prod = products.large;
}

void Iterate::indicators() {
  primalObj();
  dualObj();
  primalInfeasUnscaled();
  dualInfeasUnscaled();
  pdGap();
  products();
}

void Iterate::primalObj() {
  pobj = model.offset() + dotProd(x, model.c());
  if (model.qp()) pobj += model.Q().objectiveValue(x);
}
void Iterate::dualObj() {
  dobj = model.offset() + dotProd(y, model.b());
  for (Int i = 0; i < model.n(); ++i) {
    if (model.hasLb(i)) dobj += model.lb(i) * zl[i];
    if (model.hasUb(i)) dobj -= model.ub(i) * zu[i];
  }
  if (model.qp()) dobj -= model.Q().objectiveValue(x);
}
void Iterate::pdGap() {
  // relative primal-dual gap
  // Uses the offset-free objectives.
  // Assume pobj = offset + p, dobj = offset + d.
  // If |offset| >> |p|,|d| then |pobj+dobj| ~ 2*offset and the gap gets small
  // much earlier than it should.
  // If offset ~ -p, -d, then |pobj+dobj| ~ 0, so the gap gets small much later
  // than it should.
  const double denom = 1.0 + 0.5 * std::abs(pobj + dobj - 2 * model.offset());
  pdgap = std::abs(pobj - dobj) / denom;

  compl_gap = compl_sum / denom;
}

void Iterate::primalInfeas() {
  // relative infinity norm of scaled primal residuals
  pinf = infNorm(res.r1);
  for (double norm : infNorms<2>(model.n(), {{res.r2.data(), res.r3.data()}}))
    pinf = std::max(pinf, norm);
  pinf /= (1.0 + model.normScaledRhs());
}
void Iterate::dualInfeas() {
  // relative infinity norm of scaled dual residual
  dinf = infNorm(res.r4) / (1.0 + model.normScaledObj());
}
void Iterate::primalInfeasUnscaled() {
  // relative infinity norm of unscaled primal residuals
  const bool scaled = model.scaled();
  const double row_norm = maxVector(model.m(), [&](Int start, Int end) {
    double norm = 0.0;
    for (Int i = start; i < end; ++i) {
      double val = std::abs(res.r1[i]);
      if (scaled) val /= model.rowScale(i);
      norm = std::max(norm, val);
    }
    return norm;
  });
  const double col_norm = maxVector(model.n(), [&](Int start, Int end) {
    double norm = 0.0;
    for (Int i = start; i < end; ++i) {
      double val = std::abs(res.r2[i]);
      if (scaled) val *= model.colScale(i);
      norm = std::max(norm, val);

      val = std::abs(res.r3[i]);
      if (scaled) val *= model.colScale(i);
      norm = std::max(norm, val);
    }
    return norm;
  });
  pinf = std::max(row_norm, col_norm) / (1.0 + model.normUnscaledRhs());
}
void Iterate::dualInfeasUnscaled() {
  // relative infinity norm of unscaled dual residual
  const bool scaled = model.scaled();
  dinf = maxVector(model.n(), [&](Int start, Int end) {
    double norm = 0.0;
    for (Int i = start; i < end; ++i) {
      double val = std::abs(res.r4[i]);
      if (scaled) val /= model.colScale(i);
      norm = std::max(norm, val);
    }
    return norm;
  });
  dinf /= (1.0 + model.normUnscaledObj());
}

void Iterate::residual1234() {
  Clock clock;
  const HighsSparseMatrix& A = model.A();

  // res1
  if (model.hasARowwise() && parallelVector(model.m())) {
    // each entry is computed by one task, in the order of the product by
    // columns, so the result is the same
    const HighsSparseMatrix& AR = model.ARowwise();
    forVector(model.m(), [&](Int start, Int end) {
      for (Int row = start; row < end; ++row) {
        double sum = model.b()[row];
        for (Int el = AR.start_[row]; el < AR.start_[row + 1]; ++el)
          sum -= AR.value_[el] * x[AR.index_[el]];
        res.r1[row] = sum;
      }
    });
  } else {
    res.r1 = model.b();
    A.alphaProductPlusY(-1.0, x, res.r1);
  }

  forVector(model.n(), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) {
      const bool lb = model.hasLb(i);
      const bool ub = model.hasUb(i);

      // res2
      res.r2[i] = lb ? model.lb(i) - x[i] + xl[i] : 0.0;

      // res3
      res.r3[i] = ub ? model.ub(i) - x[i] - xu[i] : 0.0;

      // res4
      double sum = model.c()[i];
      for (Int el = A.start_[i]; el < A.start_[i + 1]; ++el)
        sum -= A.value_[el] * y[A.index_[el]];
      if (lb) sum -= zl[i];
      if (ub) sum += zu[i];
      res.r4[i] = sum;
    }
  });
  if (model.qp()) model.Q().alphaProductPlusY(1.0, x, res.r4);

  info.times[kResidualsTime] += clock.stop();
}
void Iterate::residual56(double sigma) {
  Clock clock;

  forVector(model.n(), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) {
      res.r5[i] = model.hasLb(i) ? sigma * mu - xl[i] * zl[i] : 0.0;
      res.r6[i] = model.hasUb(i) ? sigma * mu - xu[i] * zu[i] : 0.0;
    }
  });

  info.times[kResidualsTime] += clock.stop();
}

void Iterate::residual7(const Residuals& r, std::vector<double>& res7) const {
  res7.resize(model.n());
  forVector(model.n(), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) {
      res7[i] = r.r4[i];
      if (model.hasLb(i)) res7[i] -= ((r.r5[i] + zl[i] * r.r2[i]) / xl[i]);
      if (model.hasUb(i)) res7[i] += ((r.r6[i] - zu[i] * r.r3[i]) / xu[i]);
    }
  });
}
std::vector<double> Iterate::residual8(const Residuals& r,
                                       const std::vector<double>& res7) const {
  std::vector<double> res8(r.r1);
  std::vector<double> temp(res7);

  // temp = (Theta^-1+Rp+Q)^-1 * res7
  for (Int i = 0; i < model.n(); ++i) {
    double denom = scaling[i] + controls.regP(i);
    if (model.qp()) denom += model.Q().diag(i);
    temp[i] /= denom;
  }

  // res8 += A * temp
  model.A().alphaProductPlusY(1.0, temp, res8);

  return res8;
}

void Iterate::clearIter() {
  x.assign(model.n(), 0.0);
  xl.assign(model.n(), 0.0);
  xu.assign(model.n(), 0.0);
  y.assign(model.m(), 0.0);
  zl.assign(model.n(), 0.0);
  zu.assign(model.n(), 0.0);
}
void Iterate::clearRes() {
  res.r1.assign(model.m(), 0.0);
  res.r2.assign(model.n(), 0.0);
  res.r3.assign(model.n(), 0.0);
  res.r4.assign(model.n(), 0.0);
  res.r5.assign(model.n(), 0.0);
  res.r6.assign(model.n(), 0.0);
}
void Iterate::clearIres() {
  ires.r1.assign(model.m(), 0.0);
  ires.r2.assign(model.n(), 0.0);
  ires.r3.assign(model.n(), 0.0);
  ires.r4.assign(model.n(), 0.0);
  ires.r5.assign(model.n(), 0.0);
  ires.r6.assign(model.n(), 0.0);
  iabs.r1.assign(model.m(), 0.0);
  iabs.r2.assign(model.n(), 0.0);
  iabs.r3.assign(model.n(), 0.0);
  iabs.r4.assign(model.n(), 0.0);
  iabs.r5.assign(model.n(), 0.0);
  iabs.r6.assign(model.n(), 0.0);
}

void Iterate::dropToComplementarity(std::vector<double>& x_cmp,
                                    std::vector<double>& y_cmp,
                                    std::vector<double>& z_cmp) const {
  x_cmp.assign(model.n(), 0.0);
  z_cmp.assign(model.n(), 0.0);
  y_cmp = y;

  for (Int j = 0; j < model.n(); ++j) {
    // value of x_[j] within bounds
    double xj = std::max(x[j], model.lb(j));
    xj = std::min(xj, model.ub(j));

    // FIXED VARIABLE
    if (model.lb(j) == model.ub(j)) {
      x_cmp[j] = model.lb(j);
      z_cmp[j] = zl[j] - zu[j];
    }

    // BOTH BOUNDS FINITE
    else if (model.hasLb(j) && model.hasUb(j)) {
      if (zl[j] * xu[j] >= zu[j] * xl[j]) {
        // xlj/zlj <= xuj/zuj
        // Primal lower is smaller than primal upper, wrt respective duals
        if (zl[j] >= xl[j]) {
          // drop x to lower bound, set z positive
          x_cmp[j] = model.lb(j);
          z_cmp[j] = std::max(0.0, zl[j] - zu[j]);
        } else {
          // drop z to zero, set x within bounds
          x_cmp[j] = xj;
          z_cmp[j] = 0.0;
        }
      } else {
        // xuj/zuj < xlj/zlj
        // Primal upper is smaller than primal lower, wrt respective duals
        if (zu[j] >= xu[j]) {
          // drop x to upper bound, set z negative
          x_cmp[j] = model.ub(j);
          z_cmp[j] = std::min(0.0, zl[j] - zu[j]);
        } else {
          // drop z to zero, set x within bounds
          x_cmp[j] = xj;
          z_cmp[j] = 0.0;
        }
      }
    }

    // LOWER BOUND FINITE
    else if (model.hasLb(j)) {
      if (zl[j] >= xl[j]) {
        // drop x to lower bound, set z positive
        x_cmp[j] = model.lb(j);
        z_cmp[j] = std::max(0.0, zl[j] - zu[j]);
      } else {
        // drop z to zero, set x within bounds
        x_cmp[j] = xj;
        z_cmp[j] = 0.0;
      }
    }

    // UPPER BOUND FINITE
    else if (model.hasUb(j)) {
      if (zu[j] >= xu[j]) {
        // drop x to upper bound, set z negative
        x_cmp[j] = model.ub(j);
        z_cmp[j] = std::min(0.0, zl[j] - zu[j]);
      } else {
        // drop z to zero, set x within bounds
        x_cmp[j] = xj;
        z_cmp[j] = 0.0;
      }
    }

    // NO BOUNDS
    else {
      x_cmp[j] = xj;
      z_cmp[j] = 0.0;
    }
  }
}

double Iterate::infeasAfterDropping() const {
  // Compute estimate of residuals after dropping to complementarity (taken from
  // ipx).

  double pinf_max = 0.0;
  double dinf_max = 0.0;

  for (Int j = 0; j < model.n(); ++j) {
    double xdrop = 0.0;
    double zdrop = 0.0;

    if (model.hasLb(j) && model.hasUb(j)) {
      // BOTH BOUNDS FINITE
      if (zl[j] * xu[j] >= zu[j] * xl[j]) {
        if (zl[j] >= xl[j])
          xdrop = x[j] - model.lb(j);
        else
          zdrop = zl[j] - zu[j];
      } else {
        if (zu[j] >= xu[j])
          xdrop = x[j] - model.ub(j);
        else
          zdrop = zl[j] - zu[j];
      }
    }

    // LOWER BOUND FINITE
    else if (model.hasLb(j)) {
      if (zl[j] >= xl[j])
        xdrop = x[j] - model.lb(j);
      else {
        // zu[j] is zero
        zdrop = zl[j];
      }
    }

    // UPPER BOUND FINITE
    else if (model.hasUb(j)) {
      if (zu[j] >= xu[j])
        xdrop = x[j] - model.ub(j);
      else {
        // zl[j] is zero
        zdrop = -zu[j];
      }
    }

    // largest entry in column j of A
    double Amax = 0.0;
    for (Int el = model.A().start_[j]; el < model.A().start_[j + 1]; ++el)
      Amax = std::max(Amax, std::abs(model.A().value_[el]));

    pinf_max = std::max(pinf_max, std::abs(xdrop) * Amax);
    dinf_max = std::max(dinf_max, std::abs(zdrop));
  }

  pinf_max /= (1.0 + model.normScaledRhs());
  dinf_max /= (1.0 + model.normScaledObj());

  return std::max(pinf_max, dinf_max);
}

void Iterate::finalResiduals() const {
  // If ipx has been used, the information is already available, otherwise,
  // compute it.

  if (!info.ipx_used) {
    info.p_obj = pobj;
    info.d_obj = dobj;
    info.pd_gap = pdgap;

    double& pinf = info.p_res_abs;
    for (Int i = 0; i < model.m(); ++i) {
      double val = std::abs(res.r1[i]);
      if (model.scaled()) val /= model.rowScale(i);
      pinf = std::max(pinf, val);
    }
    for (Int i = 0; i < model.n(); ++i) {
      double val = std::abs(res.r2[i]);
      if (model.scaled()) val *= model.colScale(i);
      pinf = std::max(pinf, val);

      val = std::abs(res.r3[i]);
      if (model.scaled()) val *= model.colScale(i);
      pinf = std::max(pinf, val);
    }
    info.p_res_rel = pinf / (1.0 + model.normUnscaledRhs());

    double& dinf = info.d_res_abs;
    for (Int i = 0; i < model.n(); ++i) {
      double val = std::abs(res.r4[i]);
      if (model.scaled()) val /= model.colScale(i);
      dinf = std::max(dinf, val);
    }
    info.d_res_rel = dinf / (1.0 + model.normUnscaledObj());

  } else {
    info.p_res_abs = info.ipx_info.abs_presidual;
    info.p_res_rel = info.ipx_info.rel_presidual;
    info.d_res_abs = info.ipx_info.abs_dresidual;
    info.d_res_rel = info.ipx_info.rel_dresidual;
    info.p_obj = info.ipx_info.pobjval;
    info.d_obj = info.ipx_info.dobjval;
    info.pd_gap = std::abs(info.ipx_info.rel_objgap);
  }
}

ResidualNorms Iterate::residuals6x6(const NewtonDir& d, bool compute_abs) {
  const std::vector<double>& dx = d.x;
  const std::vector<double>& dy = d.y;
  const std::vector<double>& dxl = d.xl;
  const std::vector<double>& dxu = d.xu;
  const std::vector<double>& dzl = d.zl;
  const std::vector<double>& dzu = d.zu;
  const Int m = model.m();
  const Int n = model.n();
  assert((Int)Rp.size() == n && (Int)Rd.size() == m);
  const bool qp = model.qp();

  // Residuals of the blocks with one row per column of A: r2, r3, r5, r6, and
  // the part of r4 that does not depend on A and Q, already in ires.r4 and
  // iabs.r4, computed in the same loop as A^T * dy, to go through the vectors
  // only once. ires2 = res2 - dx + dxl iabs2 = |dx| + |dxl| ires3 = res3 - dx -
  // dxu iabs3 = |dx| + |dxu| ires5 = res5 - zl * dxl - xl * dzl iabs5 = |zl| *
  // |dxl| + |xl| * |dzl| ires6 = res6 - zu * dxu - xu * dzu iabs6 = |zu| *
  // |dxu| + |xu| * |dzu|
  auto columnBlocks = [&](Int i, bool abs) {
    double r4 = ires.r4[i];
    double abs4 = abs ? iabs.r4[i] : 0.0;
    if (model.hasLb(i)) {
      r4 -= dzl[i];
      ires.r2[i] = res.r2[i] - dx[i] + dxl[i];
      ires.r5[i] = res.r5[i] - zl[i] * dxl[i] - xl[i] * dzl[i];
      if (abs) {
        abs4 += std::abs(dzl[i]);
        iabs.r2[i] = std::abs(dx[i]) + std::abs(dxl[i]);
        iabs.r5[i] = std::abs(zl[i]) * std::abs(dxl[i]) +
                     std::abs(xl[i]) * std::abs(dzl[i]);
      }
    } else {
      ires.r2[i] = 0.0;
      ires.r5[i] = 0.0;
      if (abs) {
        iabs.r2[i] = 0.0;
        iabs.r5[i] = 0.0;
      }
    }
    if (model.hasUb(i)) {
      r4 += dzu[i];
      ires.r3[i] = res.r3[i] - dx[i] - dxu[i];
      ires.r6[i] = res.r6[i] - zu[i] * dxu[i] - xu[i] * dzu[i];
      if (abs) {
        abs4 += std::abs(dzu[i]);
        iabs.r3[i] = std::abs(dx[i]) + std::abs(dxu[i]);
        iabs.r6[i] = std::abs(zu[i]) * std::abs(dxu[i]) +
                     std::abs(xu[i]) * std::abs(dzu[i]);
      }
    } else {
      ires.r3[i] = 0.0;
      ires.r6[i] = 0.0;
      if (abs) {
        iabs.r3[i] = 0.0;
        iabs.r6[i] = 0.0;
      }
    }
    ires.r4[i] = r4 + Rp[i] * dx[i];
    if (abs) iabs.r4[i] = abs4 + std::abs(Rp[i]) * std::abs(dx[i]);
  };

  // vectors in the order of ResidualNorms
  ResidualNorms norms;
  const std::array<const double*, 2> row_vectors = {
      {dy.data(), ires.r1.data()}};
  const std::array<const double*, 10> col_vectors = {
      {dx.data(), dxl.data(), dxu.data(), dzl.data(), dzu.data(),
       ires.r2.data(), ires.r3.data(), ires.r4.data(), ires.r5.data(),
       ires.r6.data()}};

  // res1,2,3,4,5,6 contain the rhs of the linear system

  // ires1 = res1 - A * dx - Rd * dy
  // iabs1 = |A| * |dx| + |Rd| * |dy|
  // ires4 = res4 - A^T * dy - dzl + dzu + Q * dx + Rp * dx
  // iabs4 = |A^T| * |dy| + |dzl| + |dzu| + |Q| * |dx| + |Rp| * |dx|
  // A is accessed column-wise, so that A * dx and A^T * dy are computed with
  // a single pass over A. The loops over A and Q are duplicated, to avoid
  // checking compute_abs in the inner loops.

  const HighsSparseMatrix& A = model.A();
  assert(A.isColwise());

  if (model.hasARowwise() && parallelVector(m) && parallelVector(n)) {
    // Each entry is computed by one task, in the order of the loops below, so
    // the result is the same.
    // The norms are computed on short blocks, while they are in cache.
    const HighsSparseMatrix& AR = model.ARowwise();
    const Int kBlock = 1 << 10;

    auto rowBlock = [&](Int start, Int end) {
      for (Int row = start; row < end; ++row) {
        double sum = res.r1[row] - Rd[row] * dy[row];
        for (Int el = AR.start_[row]; el < AR.start_[row + 1]; ++el)
          sum -= AR.value_[el] * dx[AR.index_[el]];
        ires.r1[row] = sum;
        if (!compute_abs) continue;
        double abs_sum = std::abs(Rd[row]) * std::abs(dy[row]);
        for (Int el = AR.start_[row]; el < AR.start_[row + 1]; ++el)
          abs_sum += std::abs(AR.value_[el]) * std::abs(dx[AR.index_[el]]);
        iabs.r1[row] = abs_sum;
      }
    };
    auto colBlock = [&](Int start, Int end) {
      for (Int col = start; col < end; ++col) {
        double prod = 0.0;
        for (Int el = A.start_[col]; el < A.start_[col + 1]; ++el)
          prod += A.value_[el] * dy[A.index_[el]];
        ires.r4[col] = res.r4[col] - prod;
        if (compute_abs) {
          double abs_prod = 0.0;
          for (Int el = A.start_[col]; el < A.start_[col + 1]; ++el)
            abs_prod += std::abs(A.value_[el]) * std::abs(dy[A.index_[el]]);
          iabs.r4[col] = abs_prod;
        }
        columnBlocks(col, compute_abs);
      }
    };

    norms.rows = reduceVector<std::array<double, 2>>(
        m,
        [&](Int start, Int end) {
          std::array<double, 2> local{};
          for (Int i = start; i < end; i += kBlock) {
            const Int last = std::min(end, i + kBlock);
            rowBlock(i, last);
            for (size_t k = 0; k < local.size(); ++k)
              local[k] = std::max(local[k], maxAbs(row_vectors[k], i, last));
          }
          return local;
        },
        keepMax<2>);
    norms.cols = reduceVector<std::array<double, 10>>(
        n,
        [&](Int start, Int end) {
          std::array<double, 10> local{};
          for (Int i = start; i < end; i += kBlock) {
            const Int last = std::min(end, i + kBlock);
            colBlock(i, last);
            for (size_t k = 0; k < local.size(); ++k)
              local[k] = std::max(local[k], maxAbs(col_vectors[k], i, last));
          }
          return local;
        },
        keepMax<10>);
    if (!qp) return norms;
  } else {
    for (Int i = 0; i < m; ++i) ires.r1[i] = res.r1[i] - Rd[i] * dy[i];

    if (compute_abs) {
      for (Int i = 0; i < m; ++i)
        iabs.r1[i] = std::abs(Rd[i]) * std::abs(dy[i]);

      for (Int col = 0; col < n; ++col) {
        const double dx_col = dx[col];
        const double abs_dx_col = std::abs(dx_col);
        double prod = 0.0;
        double abs_prod = 0.0;
        for (Int el = A.start_[col]; el < A.start_[col + 1]; ++el) {
          const Int row = A.index_[el];
          const double val = A.value_[el];
          const double abs_val = std::abs(val);
          ires.r1[row] -= val * dx_col;
          iabs.r1[row] += abs_val * abs_dx_col;
          prod += val * dy[row];
          abs_prod += abs_val * std::abs(dy[row]);
        }
        ires.r4[col] = res.r4[col] - prod;
        iabs.r4[col] = abs_prod;
      }
    } else {
      for (Int col = 0; col < n; ++col) {
        const double dx_col = dx[col];
        double prod = 0.0;
        for (Int el = A.start_[col]; el < A.start_[col + 1]; ++el) {
          const Int row = A.index_[el];
          const double val = A.value_[el];
          ires.r1[row] -= val * dx_col;
          prod += val * dy[row];
        }
        ires.r4[col] = res.r4[col] - prod;
      }
    }

    for (Int col = 0; col < n; ++col) columnBlocks(col, compute_abs);
  }

  if (qp) {
    // Q is stored as lower triangle
    const HighsHessian& Q = model.Q();
    assert(Q.format_ == HessianFormat::kTriangular);
    if (compute_abs) {
      for (Int col = 0; col < n; ++col) {
        for (Int el = Q.start_[col]; el < Q.start_[col + 1]; ++el) {
          const Int row = Q.index_[el];
          const double val = Q.value_[el];
          const double abs_val = std::abs(val);
          ires.r4[row] += val * dx[col];
          iabs.r4[row] += abs_val * std::abs(dx[col]);
          if (row != col) {
            ires.r4[col] += val * dx[row];
            iabs.r4[col] += abs_val * std::abs(dx[row]);
          }
        }
      }
    } else {
      for (Int col = 0; col < n; ++col) {
        for (Int el = Q.start_[col]; el < Q.start_[col + 1]; ++el) {
          const Int row = Q.index_[el];
          const double val = Q.value_[el];
          ires.r4[row] += val * dx[col];
          if (row != col) ires.r4[col] += val * dx[row];
        }
      }
    }
  }

  norms.rows = infNorms<2>(m, row_vectors);
  norms.cols = infNorms<10>(n, col_vectors);
  return norms;
}

void Iterate::assertConsistency(Int n, Int m) const {
  assert(static_cast<Int>(x.size()) == n);
  assert(static_cast<Int>(xl.size()) == n);
  assert(static_cast<Int>(xu.size()) == n);
  assert(static_cast<Int>(y.size()) == m);
  assert(static_cast<Int>(zl.size()) == n);
  assert(static_cast<Int>(zu.size()) == n);
}

void Iterate::makeStep(double alpha_primal, double alpha_dual) {
  auto step = [](std::vector<double>& v, const std::vector<double>& dv,
                 double alpha, Int start, Int end) {
    for (Int i = start; i < end; ++i) v[i] = v[i] + alpha * dv[i];
  };
  forVector(model.m(), [&](Int start, Int end) {
    step(y, delta.y, alpha_dual, start, end);
  });
  forVector(model.n(), [&](Int start, Int end) {
    step(x, delta.x, alpha_primal, start, end);
    step(xl, delta.xl, alpha_primal, start, end);
    step(xu, delta.xu, alpha_primal, start, end);
    step(zl, delta.zl, alpha_dual, start, end);
    step(zu, delta.zu, alpha_dual, start, end);
  });
}

void Iterate::saveBest(double feas_tol, double opt_tol, Int iter) {
  const double primal_violation = pinf / feas_tol;
  const double dual_violation = dinf / feas_tol;
  // pdgap alone is not reliable: at an infeasible point, pobj - dobj can
  // change sign and pass close to zero while the point is far from optimal.
  // Such a point would be saved as best, even if later iterates are much
  // better. compl_gap is used as well, because it cannot have false minima.
  const double gap_violation = std::max(pdgap, compl_gap) / opt_tol;

  double violation = std::max(primal_violation, dual_violation);
  violation = std::max(violation, gap_violation);

  // Rank by the orders of magnitude of violation. Ties are broken by the
  // largest violation.
  const double violation_magnitude =
      std::log10(std::max(primal_violation, 1.0)) +
      std::log10(std::max(dual_violation, 1.0)) +
      std::log10(std::max(gap_violation, 1.0));

  if (violation_magnitude < best_violation_magnitude ||
      (violation_magnitude == best_violation_magnitude &&
       violation < best_violation)) {
    vectorCopy(best_x, x);
    vectorCopy(best_xl, xl);
    vectorCopy(best_xu, xu);
    vectorCopy(best_y, y);
    vectorCopy(best_zl, zl);
    vectorCopy(best_zu, zu);
    best_violation = violation;
    best_violation_magnitude = violation_magnitude;
    best_iter = iter;
    best_mu = min_mu;
    model.saveBounds();
  }
}

bool Iterate::resetBest(Int iter) {
  // Nothing to reset to if no best iterate has been saved
  if (best_iter < 0 || iter == best_iter) return false;

  x = best_x;
  xl = best_xl;
  xu = best_xu;
  y = best_y;
  zl = best_zl;
  zu = best_zu;
  min_mu = best_mu;
  model.resetBounds();

  computeMu();
  residual1234();
  indicators();

  return true;
}

bool Iterate::swapBest() {
  if (best_iter < 0) return false;

  x.swap(best_x);
  xl.swap(best_xl);
  xu.swap(best_xu);
  y.swap(best_y);
  zl.swap(best_zl);
  zu.swap(best_zu);
  model.swapBounds();

  computeMu();
  residual1234();
  indicators();

  return true;
}

void Iterate::computeInfeasDrop(bool crossover_on, double feas_tol,
                                double opt_tol) {
  const bool feasible_optimal =
      pinf < feas_tol && dinf < feas_tol && pdgap < opt_tol;
  infeas_drop = crossover_on && feasible_optimal ? infeasAfterDropping() : 0.0;
}

}  // namespace hipo