#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "HCheckConfig.h"
#include "Highs.h"
#include "PerturbedLp.h"
#include "catch.hpp"
#include "ipm/GtluLuUpdate.h"
#include "ipm/ipx/control.h"
#include "lp_data/HighsLuCApi.h"
#include "simplex/HEkkDualRow.h"
#include "simplex/HighsGtluBackend.h"
#include "simplex/HighsGtluBasisBackend.h"
#include "simplex/HighsLuBackend.h"

namespace {

const bool kDevRun = false;

// Builds a guaranteed-nonsingular n x n CSC matrix (cyclic permutation plus a
// small off-diagonal coupling) whose diagonal is structurally zero in natural
// order, so natural ordering faces a zero diagonal while BTF recovers the
// permutation with minimal fill.
void makeAdverseBasis(const HighsInt n, std::vector<HighsInt>& start,
                      std::vector<HighsInt>& index,
                      std::vector<double>& value) {
  start.assign(n + 1, 0);
  index.clear();
  value.clear();
  for (HighsInt j = 0; j < n; j++) {
    const HighsInt r1 = (j + 1) % n;
    const HighsInt r2 = (j + n / 2) % n;
    if (r1 < r2) {
      index.push_back(r1);
      value.push_back(1.0 + 0.01 * (j % 7));
      index.push_back(r2);
      value.push_back(-0.02 - 0.001 * (j % 5));
    } else {
      index.push_back(r2);
      value.push_back(-0.02 - 0.001 * (j % 5));
      index.push_back(r1);
      value.push_back(1.0 + 0.01 * (j % 7));
    }
    start[j + 1] = static_cast<HighsInt>(index.size());
  }
}

double solveResidual(const HighsInt n, const std::vector<HighsInt>& start,
                     const std::vector<HighsInt>& index,
                     const std::vector<double>& value,
                     const std::vector<double>& x,
                     const std::vector<double>& b, const bool transpose) {
  std::vector<double> ax(n, 0.0);
  std::vector<double> den(n, std::fabs(b[0]) * 0.0);
  for (HighsInt j = 0; j < n; j++) {
    for (HighsInt k = start[j]; k < start[j + 1]; k++) {
      const HighsInt i = index[k];
      if (!transpose) {
        ax[i] += value[k] * x[j];
        den[i] += std::fabs(value[k] * x[j]);
      } else {
        ax[j] += value[k] * x[i];
        den[j] += std::fabs(value[k] * x[i]);
      }
    }
  }
  double berr = 0.0;
  for (HighsInt i = 0; i < n; i++) {
    const double d = den[i] + std::fabs(b[i]);
    if (d > 0.0) berr = std::max(berr, std::fabs(b[i] - ax[i]) / d);
  }
  return berr;
}

HighsLp makeDegenerateMaxLp() {
  // Degenerate maximization LP with equalities and adverse column order:
  //   max 3 x0 + 2 x1 + 4 x2 + x3
  //   s.t. x0 + x1 + x2 + x3 = 10   (equality)
  //        2 x0 + x1        + x3 <= 12
  //             x1 + 2 x2 + x3 <= 10 (degenerate vertex at optimum)
  //        x0, x1, x2, x3 >= 0
  // Optimal objective = 35 (x0 = 5, x1 = 0, x2 = 5, x3 = 0).
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.sense_ = ObjSense::kMaximize;
  lp.col_cost_ = {3.0, 2.0, 4.0, 1.0};
  lp.col_lower_ = {0.0, 0.0, 0.0, 0.0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {10.0, -kHighsInf, -kHighsInf};
  lp.row_upper_ = {10.0, 12.0, 10.0};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = 4;
  lp.a_matrix_.num_row_ = 3;
  lp.a_matrix_.start_ = {0, 2, 5, 7, 10};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 2, 0, 2, 0, 1, 2};
  lp.a_matrix_.value_ = {1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0};
  return lp;
}

// LP over the adverse zero-diagonal cyclic matrix: min c^T x s.t. B x = B*1,
// 0 <= x <= 2, forcing Phase 1 and pivots among columns in adverse order.
HighsLp makeAdverseNetworkLp(const HighsInt n = 48) {
  std::vector<HighsInt> start, index;
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  HighsLp lp;
  lp.num_col_ = n;
  lp.num_row_ = n;
  lp.sense_ = ObjSense::kMinimize;
  lp.col_cost_.resize(n);
  lp.col_lower_.assign(n, 0.0);
  lp.col_upper_.assign(n, 2.0);
  lp.row_lower_.assign(n, 0.0);
  lp.row_upper_.assign(n, 0.0);
  for (HighsInt j = 0; j < n; j++) {
    lp.col_cost_[j] = j < 8 ? -1.0 - 0.1 * j : 0.5 + 0.01 * j;
    for (HighsInt k = start[j]; k < start[j + 1]; k++) {
      lp.row_lower_[index[k]] += value[k];
      lp.row_upper_[index[k]] += value[k];
    }
  }
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = n;
  lp.a_matrix_.num_row_ = n;
  lp.a_matrix_.start_ = start;
  lp.a_matrix_.index_ = index;
  lp.a_matrix_.value_ = value;
  return lp;
}

void checkKkt(const HighsLp& lp, const HighsSolution& sol,
              const double tol = 1e-7) {
  const HighsInt n = lp.num_col_;
  const HighsInt m = lp.num_row_;
  const double sense = static_cast<double>(lp.sense_);
  std::vector<double> activity(m, 0.0);
  for (HighsInt j = 0; j < n; j++) {
    const double x = sol.col_value[j];
    REQUIRE(std::isfinite(x));
    REQUIRE(x >= lp.col_lower_[j] - tol);
    if (lp.col_upper_[j] < kHighsInf) REQUIRE(x <= lp.col_upper_[j] + tol);
    for (HighsInt k = lp.a_matrix_.start_[j]; k < lp.a_matrix_.start_[j + 1];
         k++) {
      activity[lp.a_matrix_.index_[k]] += lp.a_matrix_.value_[k] * x;
    }
  }
  // HiGHS dual convention (HighsSolution.cpp): reduced cost is
  // (c_j - sum_i row_dual[i] * A_ij) * sense, >= 0 at LB and <= 0 at UB.
  for (HighsInt i = 0; i < m; i++) {
    REQUIRE(activity[i] >= lp.row_lower_[i] - tol);
    if (lp.row_upper_[i] < kHighsInf) REQUIRE(activity[i] <= lp.row_upper_[i] + tol);
    const double y = sol.row_dual[i];
    if (lp.row_lower_[i] == lp.row_upper_[i]) {
      // Equality dual is free
    } else if (activity[i] <= lp.row_lower_[i] + tol &&
               activity[i] >= lp.row_upper_[i] - tol) {
      REQUIRE(std::fabs(y) <= tol);
    } else {
      // HiGHS checks row_dual[i] * sense like a variable dual on activity Ax:
      // >= 0 at row lower bound, <= 0 at row upper bound (HighsSolution.cpp).
      const double yd = y * sense;
      const bool at_row_lb = activity[i] <= lp.row_lower_[i] + tol;
      const bool at_row_ub =
          lp.row_upper_[i] < kHighsInf && activity[i] >= lp.row_upper_[i] - tol;
      if (at_row_lb && at_row_ub) {
        // Boxed row at a fixed point: sign unrestricted
      } else if (at_row_lb) {
        REQUIRE(yd >= -tol);
      } else if (at_row_ub) {
        REQUIRE(yd <= tol);
      } else {
        REQUIRE(std::fabs(yd) <= tol);
      }
    }
  }
  for (HighsInt j = 0; j < n; j++) {
    double red = lp.col_cost_[j];
    for (HighsInt k = lp.a_matrix_.start_[j]; k < lp.a_matrix_.start_[j + 1];
         k++) {
      red -= sol.row_dual[lp.a_matrix_.index_[k]] * lp.a_matrix_.value_[k];
    }
    red *= sense;
    const double x = sol.col_value[j];
    const bool at_lb = x <= lp.col_lower_[j] + tol;
    const bool at_ub = lp.col_upper_[j] < kHighsInf && x >= lp.col_upper_[j] - tol;
    if (at_lb && at_ub) {
      // Fixed variable: reduced cost sign is unrestricted
    } else if (at_lb) {
      REQUIRE(red >= -tol);
    } else if (at_ub) {
      REQUIRE(red <= tol);
    } else {
      REQUIRE(std::fabs(red) <= tol);
    }
  }
}

void compareBackendsOnLp(const HighsLp& lp, const std::string& presolve,
                         const HighsInt simplex_strategy,
                         const HighsInt scale_strategy) {
  Highs ref;
  ref.setOptionValue("output_flag", kDevRun);
  ref.setOptionValue(kPresolveString, presolve);
  ref.setOptionValue("simplex_strategy", simplex_strategy);
  ref.setOptionValue("simplex_scale_strategy", scale_strategy);
  ref.setOptionValue("simplex_lu_backend", "highs");
  REQUIRE(ref.passModel(lp) == HighsStatus::kOk);
  REQUIRE(ref.run() == HighsStatus::kOk);
  REQUIRE(ref.getModelStatus() == HighsModelStatus::kOptimal);
  const double ref_obj = ref.getObjectiveValue();
  const HighsSolution ref_sol = ref.getSolution();
  checkKkt(lp, ref_sol);

#ifdef HIGHS_WITH_GTLU
  for (const char* backend : {"gtlu", "gtlu_basis"}) {
    const bool is_basis = std::string(backend) == "gtlu_basis";
    for (const char* update_mode :
         is_basis ? std::vector<const char*>{"auto", "ft", "pf", "refactor"}
                  : std::vector<const char*>{"pf", "refactor"}) {
      Highs test;
      test.setOptionValue("output_flag", kDevRun);
      test.setOptionValue(kPresolveString, presolve);
      test.setOptionValue("simplex_strategy", simplex_strategy);
      test.setOptionValue("simplex_scale_strategy", scale_strategy);
      test.setOptionValue("simplex_lu_backend", backend);
      test.setOptionValue("gtlu_update_mode", update_mode);
      REQUIRE(test.passModel(lp) == HighsStatus::kOk);
      REQUIRE(test.run() == HighsStatus::kOk);
      REQUIRE(test.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(test.getObjectiveValue() - ref_obj) <=
              1e-9 * (1.0 + std::fabs(ref_obj)));
      checkKkt(lp, test.getSolution());
      const HighsBasis basis = test.getBasis();
      REQUIRE(basis.valid);
      test.resetThreadScheduler(true);
    }
  }
#endif
  ref.resetThreadScheduler(true);
}

}  // namespace

TEST_CASE("LuBackend-direct-adverse-order", "[highs_lu_backend]") {
  const HighsInt n = 64;
  std::vector<HighsInt> start, index, basic_index(n);
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  std::iota(basic_index.begin(), basic_index.end(), HighsInt{0});

  HighsRandom random;
  std::vector<double> b(n), x_ref(n), x_gtlu(n);
  for (HighsInt i = 0; i < n; i++) b[i] = random.fraction() - 0.5;

  HighsNativeLuBackend native_backend;
  native_backend.setup(n, n, n, start.data(), index.data(), value.data(),
                       basic_index.data(), 0.1, 1e-10, nullptr);
  REQUIRE(native_backend.build() == 0);
  x_ref = b;
  REQUIRE(native_backend.solveOriginal(false, x_ref.data()) == 0);
  REQUIRE(solveResidual(n, start, index, value, x_ref, b, false) < 1e-12);

#ifdef HIGHS_WITH_GTLU
  for (const HighsGtluOrdering ordering :
       {HighsGtluOrdering::kNatural, HighsGtluOrdering::kBtf,
        HighsGtluOrdering::kBtfMd, HighsGtluOrdering::kBtfAmd}) {
    HighsLuConfig config;
    config.backend = HighsLuBackendType::kGtlu;
    config.ordering = ordering;
    INFO(std::string("ordering = ") + highsGtluOrderingName(ordering));
    HighsGtluBackend backend(config, nullptr);
    std::vector<HighsInt> bi(n);
    std::iota(bi.begin(), bi.end(), HighsInt{0});
    backend.setup(n, n, n, start.data(), index.data(), value.data(), bi.data(),
                  0.1, 1e-10, nullptr);
    REQUIRE(backend.build() == 0);
    x_gtlu = b;
    REQUIRE(backend.solveOriginal(false, x_gtlu.data()) == 0);
    REQUIRE(solveResidual(n, start, index, value, x_gtlu, b, false) < 1e-12);
    x_gtlu = b;
    REQUIRE(backend.solveOriginal(true, x_gtlu.data()) == 0);
    REQUIRE(solveResidual(n, start, index, value, x_gtlu, b, true) < 1e-12);
    REQUIRE(backend.condest() >= 1.0);

    // Sparse HVector FTRAN/BTRAN
    HVector rhs;
    rhs.setup(n);
    rhs.index[0] = 3;
    rhs.array[3] = 1.0;
    rhs.count = 1;
    backend.ftran(rhs, 0.0, nullptr);
    REQUIRE(rhs.count >= 1);
    std::vector<double> full_b(n, 0.0), full_x(n, 0.0);
    full_b[3] = 1.0;
    // HVector FTRAN solves in basis-slot coordinates: unpermute by bi.
    for (HighsInt i = 0; i < n; i++) full_x[bi[i]] = rhs.array[i];
    // For b = e_3, measure the normwise backward error (componentwise berr
    // hits the rounding floor on zero-RHS rows with tiny cancelling terms).
    {
      std::vector<double> ax(n, 0.0);
      double norm_a = 0.0, norm_x = 0.0, res_max = 0.0;
      for (HighsInt j = 0; j < n; j++) {
        double cn = 0.0;
        for (HighsInt k = start[j]; k < start[j + 1]; k++) {
          ax[index[k]] += value[k] * full_x[j];
          cn += std::fabs(value[k]);
        }
        norm_a = std::max(norm_a, cn);
        norm_x = std::max(norm_x, std::fabs(full_x[j]));
      }
      for (HighsInt i = 0; i < n; i++)
        res_max = std::max(res_max, std::fabs(full_b[i] - ax[i]));
      REQUIRE(res_max / (norm_a * norm_x + 1.0) < 1e-14);
    }

    // Product-form update: replace column 7 by 2*A[:,7] + 0.25*A[:,9]
    // (det scales by 2, so the new basis stays nonsingular) and verify
    // solves against the explicit new CSC.
    HVector aq;
    aq.setup(n);
    std::vector<HighsInt> col7_idx;
    std::vector<double> col7_val;
    for (HighsInt k = start[7]; k < start[8]; k++) {
      aq.array[index[k]] += 2.0 * value[k];
      col7_idx.push_back(index[k]);
      col7_val.push_back(2.0 * value[k]);
    }
    for (HighsInt k = start[9]; k < start[10]; k++) {
      aq.array[index[k]] += 0.25 * value[k];
      col7_idx.push_back(index[k]);
      col7_val.push_back(0.25 * value[k]);
    }
    for (HighsInt k = 0; k < static_cast<HighsInt>(col7_idx.size()); k++) {
      aq.index[aq.count++] = col7_idx[k];
      aq.array[col7_idx[k]] = col7_val[k];
    }
    backend.ftran(aq, 0.0, nullptr);
    aq.packFlag = true;
    aq.pack();
    HighsInt irow = 7;
    HighsInt hint = 0;
    backend.update(&aq, nullptr, &irow, &hint);
    REQUIRE(hint == 0);

    std::vector<HighsInt> new_start = start, new_index = index;
    std::vector<double> new_value = value;
    new_index.resize(start[7]);
    new_value.resize(start[7]);
    std::vector<std::pair<HighsInt, double>> merged(col7_idx.size());
    for (size_t k = 0; k < col7_idx.size(); k++)
      merged[k] = {col7_idx[k], col7_val[k]};
    std::sort(merged.begin(), merged.end(),
              [](const std::pair<HighsInt, double>& a,
                 const std::pair<HighsInt, double>& b) {
                return a.first < b.first;
              });
    for (size_t k = 0; k < merged.size();) {
      const HighsInt r = merged[k].first;
      double v = 0.0;
      while (k < merged.size() && merged[k].first == r) {
        v += merged[k].second;
        k++;
      }
      new_index.push_back(r);
      new_value.push_back(v);
    }
    const HighsInt delta = static_cast<HighsInt>(new_index.size()) - start[8];
    new_index.insert(new_index.end(), index.begin() + start[8], index.end());
    new_value.insert(new_value.end(), value.begin() + start[8], value.end());
    for (HighsInt j = 7; j < n; j++) new_start[j + 1] = start[j + 1] + delta;

    x_gtlu = b;
    REQUIRE(backend.solveOriginal(false, x_gtlu.data()) == 0);
    REQUIRE(solveResidual(n, new_start, new_index, new_value, x_gtlu, b, false) <
            1e-11);
    x_gtlu = b;
    REQUIRE(backend.solveOriginal(true, x_gtlu.data()) == 0);
    REQUIRE(solveResidual(n, new_start, new_index, new_value, x_gtlu, b, true) <
            1e-11);
  }

  {
    HighsLuConfig config;
    config.backend = HighsLuBackendType::kGtluBasis;
    config.update_mode = HighsGtluUpdateMode::kForrestTomlin;
    HighsGtluBasisBackend backend(config, nullptr);
    std::vector<HighsInt> bi(n);
    std::iota(bi.begin(), bi.end(), HighsInt{0});
    backend.setup(n, n, n, start.data(), index.data(), value.data(), bi.data(),
                  0.1, 1e-10, nullptr);
    REQUIRE(backend.build() == 0);

    std::vector<HighsInt> cur_start = start, cur_index = index;
    std::vector<double> cur_value = value;
    for (HighsInt col : {7, 15, 23}) {
      HVector aq;
      aq.setup(n);
      const HighsInt other = (col + 2) % n;
      std::vector<std::pair<HighsInt, double>> merged;
      for (HighsInt k = start[col]; k < start[col + 1]; k++)
        merged.emplace_back(index[k], 2.0 * value[k]);
      for (HighsInt k = start[other]; k < start[other + 1]; k++)
        merged.emplace_back(index[k], 0.25 * value[k]);
      std::sort(merged.begin(), merged.end(),
                [](const std::pair<HighsInt, double>& a,
                   const std::pair<HighsInt, double>& b) {
                  return a.first < b.first;
                });
      for (const std::pair<HighsInt, double>& kv : merged) {
        if (aq.array[kv.first] == 0.0) aq.index[aq.count++] = kv.first;
        aq.array[kv.first] += kv.second;
      }
      // HEkk marks the entering column (packFlag) as for HFactor
      aq.packFlag = true;
      backend.ftran(aq, 0.0, nullptr);
      // the dual simplex runs the DSE FTRAN after col_aq: it must not
      // replace the spike or the column the update records
      HVector dse;
      dse.setup(n);
      dse.index[dse.count++] = (col + 5) % n;
      dse.array[(col + 5) % n] = 1.0;
      backend.ftran(dse, 0.0, nullptr);
      HighsInt irow = col;
      HighsInt hint = -1;
      backend.update(&aq, nullptr, &irow, &hint);
      REQUIRE(hint == 0);

      std::vector<HighsInt> ns = cur_start, ni(cur_index.begin(),
                                               cur_index.begin() + cur_start[col]);
      std::vector<double> nv(cur_value.begin(),
                             cur_value.begin() + cur_start[col]);
      std::vector<std::pair<HighsInt, double>> summed;
      for (size_t k = 0; k < merged.size();) {
        const HighsInt r = merged[k].first;
        double v = 0.0;
        while (k < merged.size() && merged[k].first == r) {
          v += merged[k].second;
          k++;
        }
        summed.emplace_back(r, v);
      }
      for (const std::pair<HighsInt, double>& kv : summed) {
        ni.push_back(kv.first);
        nv.push_back(kv.second);
      }
      const HighsInt delta = static_cast<HighsInt>(ni.size()) - cur_start[col + 1];
      ni.insert(ni.end(), cur_index.begin() + cur_start[col + 1],
                cur_index.end());
      nv.insert(nv.end(), cur_value.begin() + cur_start[col + 1],
                cur_value.end());
      for (HighsInt j = col; j < n; j++) ns[j + 1] = cur_start[j + 1] + delta;
      cur_start = std::move(ns);
      cur_index = std::move(ni);
      cur_value = std::move(nv);

      x_gtlu = b;
      REQUIRE(backend.solveOriginal(false, x_gtlu.data()) == 0);
      REQUIRE(solveResidual(n, cur_start, cur_index, cur_value, x_gtlu, b,
                            false) < 1e-11);
      x_gtlu = b;
      REQUIRE(backend.solveOriginal(true, x_gtlu.data()) == 0);
      REQUIRE(solveResidual(n, cur_start, cur_index, cur_value, x_gtlu, b,
                            true) < 1e-11);
    }
    // getInvert / setInvert restore the factor with its updates
    const InvertibleRepresentation inv = backend.getInvert();
    REQUIRE(backend.build() == 0);
    REQUIRE(backend.setInvert(inv));
    x_gtlu = b;
    REQUIRE(backend.solveOriginal(false, x_gtlu.data()) == 0);
    REQUIRE(solveResidual(n, cur_start, cur_index, cur_value, x_gtlu, b,
                          false) < 1e-11);
  }
#endif
}

#ifdef HIGHS_WITH_GTLU
// The sparse solves of the gtlu backend (64 rows or more) after updates
TEST_CASE("LuBackend-gtlu-sparse-solve-after-updates", "[highs_lu_backend]") {
  const HighsInt n = 80;
  std::vector<HighsInt> start{0}, index;
  std::vector<double> value;
  for (HighsInt j = 0; j < n; j++) {
    index.push_back(j);
    value.push_back(3.0 + j % 4);
    index.push_back((j + 1) % n);
    value.push_back(-1.0);
    index.push_back((j + 7) % n);
    value.push_back(0.5);
    start.push_back(static_cast<HighsInt>(index.size()));
  }
  for (const bool refine : {false, true}) {
    HighsLuConfig config;
    config.backend = HighsLuBackendType::kGtlu;
    config.update_mode = HighsGtluUpdateMode::kProductForm;
    config.refine = refine;
    HighsGtluBackend backend(config, nullptr);
    std::vector<HighsInt> basic(n);
    std::iota(basic.begin(), basic.end(), HighsInt{0});
    backend.setup(n, n, n, start.data(), index.data(), value.data(),
                  basic.data(), 0.1, 1e-10, nullptr);
    REQUIRE(backend.build() == 0);
    std::vector<double> current = value;
    for (const HighsInt col : {5, 40, 6, 70}) {
      // The new column has the rows of the old one and other values
      HVector aq;
      aq.setup(n);
      for (HighsInt k = start[col]; k < start[col + 1]; k++) {
        current[k] = value[k] + 1.0 + 0.5 * (k - start[col]);
        aq.index[aq.count++] = index[k];
        aq.array[index[k]] = current[k];
      }
      aq.packFlag = true;
      backend.ftran(aq, 0.0, nullptr);
      HighsInt row = col;
      HighsInt hint = -1;
      backend.update(&aq, nullptr, &row, &hint);
      REQUIRE(hint == 0);
      for (const bool transpose : {false, true}) {
        for (HighsInt i = 0; i < n; i++) {
          INFO("refine = " << refine << ", transpose = " << transpose
                           << ", column = " << col << ", unit vector = " << i);
          std::vector<double> b(n, 0.0);
          b[i] = 1.0;
          HVector x;
          x.setup(n);
          x.count = 1;
          x.index[0] = i;
          x.array[i] = 1.0;
          if (transpose)
            backend.btran(x, 0.0, nullptr);
          else
            backend.ftran(x, 0.0, nullptr);
          std::vector<double> dense(x.array.begin(), x.array.begin() + n);
          REQUIRE(solveResidual(n, start, index, current, dense, b,
                                transpose) < 1e-11);
          HighsInt num_nz = 0;
          for (const double v : dense) num_nz += v != 0.0;
          REQUIRE(x.count == num_nz);
        }
      }
    }
  }
}
#endif

TEST_CASE("LuBackend-solve-original-permuted-basis", "[highs_lu_backend]") {
  // solveOriginal solves with the matrix in the order of its columns, the
  // variables, whatever the order of the basic variables in basic_index:
  // the slots of the factor are mapped back through basic_index
  const HighsInt n = 64;
  std::vector<HighsInt> start, index;
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  HighsRandom random;
  std::vector<double> b(n);
  for (HighsInt i = 0; i < n; i++) b[i] = random.fraction() - 0.5;

  std::vector<HighsLuBackendType> backends = {HighsLuBackendType::kHighs};
  for (const HighsLuBackendType backend :
       {HighsLuBackendType::kGtlu, HighsLuBackendType::kGtluBasis})
    if (isHighsLuBackendCompiled(backend)) backends.push_back(backend);
  for (const HighsLuBackendType backend : backends) {
    CAPTURE(static_cast<int>(backend));
    HighsLuConfig config;
    config.backend = backend;
    std::unique_ptr<HighsLuBackend> lu = createHighsLuBackend(config);
    REQUIRE(lu != nullptr);
    // basic variable of slot i: a permutation far from the identity
    std::vector<HighsInt> basic_index(n);
    for (HighsInt i = 0; i < n; i++) basic_index[i] = (37 * i + 5) % n;
    lu->setup(n, n, n, start.data(), index.data(), value.data(),
              basic_index.data(), 0.1, 1e-10, nullptr);
    REQUIRE(lu->build() == 0);
    for (const bool transpose : {false, true}) {
      CAPTURE(transpose);
      std::vector<double> x = b;
      REQUIRE(lu->solveOriginal(transpose, x.data()) == 0);
      REQUIRE(solveResidual(n, start, index, value, x, b, transpose) < 1e-12);
    }
  }
}

TEST_CASE("LuBackend-condest-lp-basis", "[highs_lu_backend]") {
  // The condition estimate of a basis of an LP, with structural and
  // logical (identity) columns, is a lower bound of kappa_1(B) = |B|_1
  // |B^{-1}|_1 within a factor of n, computed here from the dense B
  const HighsInt num_row = 6;
  const HighsInt num_col = 6;
  // column j of A: 2 + j on row j, -1 on row (j + 1) % num_row, and 0.5 on
  // row (j + 3) % num_row
  std::vector<HighsInt> start = {0}, index;
  std::vector<double> value;
  for (HighsInt j = 0; j < num_col; j++) {
    std::vector<std::pair<HighsInt, double>> entries = {
        {j, 2.0 + j}, {(j + 1) % num_row, -1.0}, {(j + 3) % num_row, 0.5}};
    std::sort(entries.begin(), entries.end());
    for (const auto& e : entries) {
      index.push_back(e.first);
      value.push_back(e.second);
    }
    start.push_back(static_cast<HighsInt>(index.size()));
  }
  // structural columns 0, 2, 4 and the logicals of rows 1, 3, 5
  const std::vector<HighsInt> basis = {0, num_col + 1, 2, num_col + 3, 4,
                                       num_col + 5};
  std::vector<double> dense(num_row * num_row, 0.0);  // dense[i * n + k]
  for (HighsInt k = 0; k < num_row; k++) {
    const HighsInt var = basis[k];
    if (var >= num_col) {
      dense[(var - num_col) * num_row + k] = 1.0;
    } else {
      for (HighsInt el = start[var]; el < start[var + 1]; el++)
        dense[index[el] * num_row + k] = value[el];
    }
  }
  double norm_b = 0.0;
  for (HighsInt k = 0; k < num_row; k++) {
    double s = 0.0;
    for (HighsInt i = 0; i < num_row; i++) s += std::fabs(dense[i * num_row + k]);
    norm_b = std::max(norm_b, s);
  }
  // |B^{-1}|_1 by Gauss-Jordan with partial pivoting
  std::vector<double> a = dense, inv(num_row * num_row, 0.0);
  for (HighsInt i = 0; i < num_row; i++) inv[i * num_row + i] = 1.0;
  for (HighsInt c = 0; c < num_row; c++) {
    HighsInt p = c;
    for (HighsInt r = c + 1; r < num_row; r++)
      if (std::fabs(a[r * num_row + c]) > std::fabs(a[p * num_row + c])) p = r;
    REQUIRE(std::fabs(a[p * num_row + c]) > 1e-12);
    for (HighsInt k = 0; k < num_row; k++) {
      std::swap(a[c * num_row + k], a[p * num_row + k]);
      std::swap(inv[c * num_row + k], inv[p * num_row + k]);
    }
    const double pivot = a[c * num_row + c];
    for (HighsInt k = 0; k < num_row; k++) {
      a[c * num_row + k] /= pivot;
      inv[c * num_row + k] /= pivot;
    }
    for (HighsInt r = 0; r < num_row; r++) {
      if (r == c) continue;
      const double f = a[r * num_row + c];
      for (HighsInt k = 0; k < num_row; k++) {
        a[r * num_row + k] -= f * a[c * num_row + k];
        inv[r * num_row + k] -= f * inv[c * num_row + k];
      }
    }
  }
  double norm_inv = 0.0;
  for (HighsInt k = 0; k < num_row; k++) {
    double s = 0.0;
    for (HighsInt i = 0; i < num_row; i++) s += std::fabs(inv[i * num_row + k]);
    norm_inv = std::max(norm_inv, s);
  }
  const double kappa = norm_b * norm_inv;

  std::vector<HighsLuBackendType> backends = {HighsLuBackendType::kHighs};
  for (const HighsLuBackendType backend :
       {HighsLuBackendType::kGtlu, HighsLuBackendType::kGtluBasis})
    if (isHighsLuBackendCompiled(backend)) backends.push_back(backend);
  for (const HighsLuBackendType backend : backends) {
    CAPTURE(static_cast<int>(backend));
    HighsLuConfig config;
    config.backend = backend;
    std::unique_ptr<HighsLuBackend> lu = createHighsLuBackend(config);
    REQUIRE(lu != nullptr);
    std::vector<HighsInt> basic_index = basis;
    lu->setup(num_col, num_row, num_row, start.data(), index.data(),
              value.data(), basic_index.data(), 0.1, 1e-10, nullptr);
    REQUIRE(lu->build() == 0);
    const double estimate = lu->condest();
    CAPTURE(estimate, kappa);
    REQUIRE(estimate >= 1.0);
    REQUIRE(estimate <= kappa * (1 + 1e-9));
    REQUIRE(estimate >= kappa / num_row);
  }
}

TEST_CASE("LuBackend-gtlu-basis-reuse-pivots", "[highs_lu_backend]") {
  // gtlu_reuse_pivots: a later INVERT of gtlu_basis refactors in the
  // previous pivot order rather than factoring afresh
  if (!isHighsLuBackendCompiled(HighsLuBackendType::kGtluBasis)) return;
  const HighsInt n = 64;
  std::vector<HighsInt> start, index;
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  HighsRandom random;
  std::vector<double> b(n);
  for (HighsInt i = 0; i < n; i++) b[i] = random.fraction() - 0.5;
  for (const bool reuse : {false, true}) {
    CAPTURE(reuse);
    HighsOptions options;
    options.simplex_lu_backend = "gtlu_basis";
    options.gtlu_reuse_pivots = reuse;
    HighsLuConfig config;
    std::string error_message;
    REQUIRE(resolveHighsLuConfig(options, false, config, error_message));
    REQUIRE(config.backend == HighsLuBackendType::kGtluBasis);
    REQUIRE(config.reuse_pivots == reuse);
    std::unique_ptr<HighsLuBackend> lu = createHighsLuBackend(config);
    REQUIRE(lu != nullptr);
    std::vector<HighsInt> basic_index(n);
    std::iota(basic_index.begin(), basic_index.end(), HighsInt{0});
    lu->setup(n, n, n, start.data(), index.data(), value.data(),
              basic_index.data(), 0.1, 1e-10, nullptr);
    for (HighsInt k = 0; k < 3; k++) {
      REQUIRE(lu->build() == 0);
      std::vector<double> x = b;
      REQUIRE(lu->solveOriginal(false, x.data()) == 0);
      REQUIRE(solveResidual(n, start, index, value, x, b, false) < 1e-12);
    }
    const HighsLuDiagnostics& diagnostics = lu->diagnostics();
    REQUIRE(diagnostics.num_refactorizations == (reuse ? 2 : 0));
    REQUIRE(diagnostics.num_factorizations == (reuse ? 1 : 3));
  }
}

TEST_CASE("LuBackend-c-api", "[highs_lu_backend]") {
  REQUIRE(highs_lu_abi_version() == 1u);
  REQUIRE(highs_lu_create(-1, 0, 0.1, 2) == nullptr);
  REQUIRE(highs_lu_create(4, 99, 0.1, 2) == nullptr);
  REQUIRE(highs_lu_create(4, 0, 0.1, 99) == nullptr);
  REQUIRE(highs_lu_solve(nullptr, 0, nullptr) < 0);
  REQUIRE(highs_lu_condest(nullptr) == -1.0);
  highs_lu_destroy(nullptr);

  const int32_t n = 4;
  // A = [[0, 1, 0, 0], [2, 0, 1, 0], [0, 3, 0, 1], [1, 0, 4, 0]] in CSC
  const int32_t start[] = {0, 2, 4, 6, 8};
  const int32_t index[] = {1, 3, 0, 2, 1, 3, 0, 2};
  const double value[] = {2, 1, 1, 3, 1, 4, 1, 1};

  for (int32_t backend : {HIGHS_LU_BACKEND_HIGHS, HIGHS_LU_BACKEND_GTLU,
                          HIGHS_LU_BACKEND_GTLU_BASIS}) {
    void* h = highs_lu_create(n, backend, 0.1, HIGHS_LU_ORDERING_BTF_MD);
    if (backend != HIGHS_LU_BACKEND_HIGHS &&
        !isHighsLuBackendCompiled(static_cast<HighsLuBackendType>(backend))) {
      REQUIRE(h == nullptr);
      continue;
    }
    REQUIRE(h != nullptr);
    double dummy = 1.0;
    REQUIRE(highs_lu_solve(h, 0, &dummy) < 0);
    REQUIRE(highs_lu_factor(h, n, start, index, value) == 0);
    for (int32_t transpose : {0, 1}) {
      double x[] = {1.0, -2.0, 3.0, 0.5};
      const double b[] = {1.0, -2.0, 3.0, 0.5};
      REQUIRE(highs_lu_solve(h, transpose, x) == 0);
      std::vector<HighsInt> s(start, start + 5), idx(index, index + 8);
      std::vector<double> v(value, value + 8), xv(x, x + 4), bv(b, b + 4);
      REQUIRE(solveResidual(n, s, idx, v, xv, bv, transpose != 0) < 1e-12);
    }
    REQUIRE(highs_lu_condest(h) >= 1.0);
    highs_lu_destroy(h);
  }

  // Structurally singular matrix: column 3 equals column 0 -> repaired (> 0)
  const int32_t sing_index[] = {0, 1, 1, 2, 0, 2, 0, 1};
  void* hs = highs_lu_create(n, HIGHS_LU_BACKEND_HIGHS, 0.1, 2);
  REQUIRE(hs != nullptr);
  REQUIRE(highs_lu_factor(hs, n, start, sing_index, value) > 0);
  highs_lu_destroy(hs);
#ifdef HIGHS_WITH_GTLU
  hs = highs_lu_create(n, HIGHS_LU_BACKEND_GTLU, 0.1, 2);
  REQUIRE(hs != nullptr);
  REQUIRE(highs_lu_factor(hs, n, start, sing_index, value) > 0);
  highs_lu_destroy(hs);
  hs = highs_lu_create(n, HIGHS_LU_BACKEND_GTLU_BASIS, 0.1, 2);
  REQUIRE(hs != nullptr);
  REQUIRE(highs_lu_factor(hs, n, start, sing_index, value) > 0);
  highs_lu_destroy(hs);
#endif
}

TEST_CASE("LuBackend-lp-equivalence", "[highs_lu_backend]") {
  const HighsLp deg_lp = makeDegenerateMaxLp();
  for (const std::string presolve : {kHighsOffString, kHighsOnString}) {
    for (const HighsInt strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      for (const HighsInt scale_strategy : {0, 1, 2, 3}) {
        compareBackendsOnLp(deg_lp, presolve, strategy, scale_strategy);
      }
    }
  }

#ifdef HIGHS_WITH_GTLU
  // The debug checks do not take the data of HFactor for that of the backend
  for (const std::string backend : {"gtlu", "gtlu_basis"}) {
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_lu_backend", backend);
    h.setOptionValue("highs_debug_level", 2);
    REQUIRE(h.passModel(deg_lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    h.resetThreadScheduler(true);
  }
#endif

  const HighsLp adv_lp = makeAdverseNetworkLp();
  compareBackendsOnLp(adv_lp, kHighsOffString, kSimplexStrategyDual, 1);
  compareBackendsOnLp(adv_lp, kHighsOnString, kSimplexStrategyPrimal, 2);
#ifdef HIGHS_WITH_GTLU
  {
    Highs nat;
    nat.setOptionValue("output_flag", kDevRun);
    nat.setOptionValue(kPresolveString, kHighsOffString);
    nat.setOptionValue("simplex_strategy", kSimplexStrategyDual);
    nat.setOptionValue("simplex_lu_backend", "gtlu");
    nat.setOptionValue("gtlu_ordering", "natural");
    REQUIRE(nat.passModel(adv_lp) == HighsStatus::kOk);
    REQUIRE(nat.run() == HighsStatus::kOk);
    REQUIRE(nat.getModelStatus() == HighsModelStatus::kOptimal);
    checkKkt(adv_lp, nat.getSolution());
    nat.resetThreadScheduler(true);
  }
#endif

  for (const std::string model : {"adlittle", "avgas", "shell"}) {
    HighsLp lp;
    Highs loader;
    loader.setOptionValue("output_flag", false);
    REQUIRE(loader.readModel(std::string(HIGHS_DIR) + "/check/instances/" +
                             model + ".mps") == HighsStatus::kOk);
    lp = loader.getLp();
    for (const HighsInt strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      compareBackendsOnLp(lp, kHighsOffString, strategy, 1);
      compareBackendsOnLp(lp, kHighsOnString, strategy, 2);
    }
    loader.resetThreadScheduler(true);
  }
}

TEST_CASE("LuBackend-gtlu-density-modes", "[highs_lu_backend]") {
  // gtlu_density_mode only changes how BasisLu predicts the density of a
  // solve (shared average / HiGHS expected density / one average per kind
  // of solve): the hypersparse and dense paths give the same vectors, so
  // every mode must reach the HFactor optimum
  for (const std::string model : {"adlittle", "avgas", "shell"}) {
    const std::string path =
        std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
    Highs ref;
    ref.setOptionValue("output_flag", kDevRun);
    ref.setOptionValue("simplex_lu_backend", "highs");
    REQUIRE(ref.readModel(path) == HighsStatus::kOk);
    REQUIRE(ref.run() == HighsStatus::kOk);
    REQUIRE(ref.getModelStatus() == HighsModelStatus::kOptimal);
    const double ref_obj = ref.getObjectiveValue();
#ifdef HIGHS_WITH_GTLU
    for (const HighsInt mode : {0, 1, 2}) {
      Highs test;
      test.setOptionValue("output_flag", kDevRun);
      test.setOptionValue("simplex_lu_backend", "gtlu_basis");
      REQUIRE(test.setOptionValue("gtlu_density_mode", mode) ==
              HighsStatus::kOk);
      REQUIRE(test.readModel(path) == HighsStatus::kOk);
      REQUIRE(test.run() == HighsStatus::kOk);
      REQUIRE(test.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(test.getObjectiveValue() - ref_obj) <=
              1e-9 * (1.0 + std::fabs(ref_obj)));
      checkKkt(test.getLp(), test.getSolution());
      test.resetThreadScheduler(true);
    }
    Highs bad;
    bad.setOptionValue("output_flag", false);
    REQUIRE(bad.setOptionValue("gtlu_density_mode", 3) ==
            HighsStatus::kError);
#endif
    ref.resetThreadScheduler(true);
  }
}

TEST_CASE("LuBackend-singular-basis-repair", "[highs_lu_backend]") {
  // Basis with duplicate structural columns (rank deficient) must be repaired
  // by both backends to reach the same optimum.
  HighsLp lp = makeDegenerateMaxLp();
  double ref_obj = 0.0;
  for (const char* backend : {"highs", "gtlu", "gtlu_basis"}) {
    if (std::string(backend) != "highs" &&
        !isHighsLuBackendCompiled(HighsLuBackendType::kGtlu)) {
      continue;
    }
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    h.setOptionValue(kPresolveString, kHighsOffString);
    h.setOptionValue("simplex_lu_backend", backend);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    HighsBasis singular_basis;
    singular_basis.col_status = {HighsBasisStatus::kBasic,
                                 HighsBasisStatus::kNonbasic,
                                 HighsBasisStatus::kNonbasic,
                                 HighsBasisStatus::kNonbasic};
    singular_basis.row_status = {HighsBasisStatus::kBasic,
                                 HighsBasisStatus::kBasic,
                                 HighsBasisStatus::kNonbasic};
    singular_basis.alien = false;
    REQUIRE(h.setBasis(singular_basis) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    if (std::string(backend) == "highs") ref_obj = h.getObjectiveValue();
    REQUIRE(std::fabs(ref_obj - 35.0) < 1e-9);
    REQUIRE(std::fabs(h.getObjectiveValue() - ref_obj) < 1e-9);
    checkKkt(lp, h.getSolution());
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("LuBackend-crossover", "[highs_lu_backend]") {
  Highs ref;
  ref.setOptionValue("output_flag", kDevRun);
  ref.setOptionValue(kPresolveString, kHighsOffString);
  ref.setOptionValue(kSolverString, kSimplexString);
  const std::string path =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(ref.readModel(path) == HighsStatus::kOk);
  REQUIRE(ref.run() == HighsStatus::kOk);
  REQUIRE(ref.getModelStatus() == HighsModelStatus::kOptimal);
  const double ref_obj = ref.getObjectiveValue();
  const HighsLp lp = ref.getLp();

  Highs interior;
  interior.setOptionValue("output_flag", kDevRun);
  REQUIRE(interior.readModel(path) == HighsStatus::kOk);
  interior.setOptionValue(kPresolveString, kHighsOffString);
  interior.setOptionValue(kSolverString, kIpxString);
  interior.setOptionValue("run_crossover", kHighsOffString);
  REQUIRE(interior.run() == HighsStatus::kOk);
  const HighsSolution ipm_sol = interior.getSolution();

  for (const char* backend : {"highs", "gtlu", "gtlu_basis"}) {
    if (std::string(backend) != "highs" &&
        !isHighsLuBackendCompiled(HighsLuBackendType::kGtlu)) {
      continue;
    }
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    INFO(std::string("crossover backend = ") + backend);
    h.setOptionValue(kPresolveString, kHighsOffString);
    h.setOptionValue(kSolverString, kIpxString);
    h.setOptionValue("run_crossover", kHighsOnString);
    h.setOptionValue("crossover_lu_backend", backend);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getObjectiveValue() - ref_obj) <=
            1e-9 * (1.0 + std::fabs(ref_obj)));
    REQUIRE(h.getBasis().valid);
    checkKkt(lp, h.getSolution());

    // Crossover from the interior point with the selected crossover backend
    Highs h2;
    h2.setOptionValue("output_flag", kDevRun);
    h2.setOptionValue(kPresolveString, kHighsOffString);
    h2.setOptionValue("crossover_lu_backend", backend);
    REQUIRE(h2.passModel(lp) == HighsStatus::kOk);
    HighsSolution start_sol = ipm_sol;
    REQUIRE(h2.crossover(start_sol) == HighsStatus::kOk);
    REQUIRE(h2.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h2.getObjectiveValue() - ref_obj) <=
            1e-8 * (1.0 + std::fabs(ref_obj)));
    REQUIRE(h2.getBasis().valid);
    h.resetThreadScheduler(true);
    h2.resetThreadScheduler(true);
  }
  interior.resetThreadScheduler(true);
  ref.resetThreadScheduler(true);
}

#ifdef HIGHS_WITH_GTLU
TEST_CASE("LuBackend-gtlu-basis-invert-after-updates", "[highs_lu_backend]") {
  // MIP strong branching (HighsLpRelaxation::Playground) saves the
  // INVERT with HEkk::putIterate and restores it with getIterate.
  // gtlu_basis saved the basic variables of its last build, not of the
  // updated basis, and setInvert wrote them into HEkk's basicIndex_:
  // basicIndex_ then disagreed with nonbasicFlag_, and
  // HighsSparseMatrix::update corrupted the heap (SIGSEGV / gtlu assert /
  // a dual objective of 1e14 on a unit-commitment MIP).
  const HighsInt n = 32;
  std::vector<HighsInt> start, index;
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  // [A | I] with A n x n: variables 0..n-1 structural, n..2n-1 logical
  std::vector<HighsInt> basic(n);
  std::iota(basic.begin(), basic.end(), n);  // B = I
  HighsLuConfig config;
  config.backend = HighsLuBackendType::kGtluBasis;
  HighsGtluBasisBackend backend(config, nullptr);
  backend.setup(n, n, n, start.data(), index.data(), value.data(), basic.data(),
                0.1, 1e-10, nullptr);
  REQUIRE(backend.build() == 0);

  // FTRAN of a column of [A | I], in slot coordinates
  auto ftranColumn = [&](const HighsInt var, const bool entering) {
    HVector v;
    v.setup(n);
    v.clear();
    if (var < n) {
      for (HighsInt k = start[var]; k < start[var + 1]; k++) {
        v.index[v.count++] = index[k];
        v.array[index[k]] = value[k];
      }
    } else {
      v.index[v.count++] = var - n;
      v.array[var - n] = 1.0;
    }
    v.packFlag = entering;
    backend.ftran(v, 0.1, nullptr);
    return v;
  };
  // B^-1 B = I: column of the variable basic in slot j -> e_j
  auto checkFactorOfBasis = [&]() {
    for (HighsInt j = 0; j < n; j++) {
      const HVector v = ftranColumn(basic[j], false);
      for (HighsInt i = 0; i < n; i++)
        REQUIRE(std::fabs(v.array[i] - (i == j ? 1.0 : 0.0)) < 1e-10);
    }
  };

  // A few simplex-like basis changes: structural q enters at the slot
  // of its largest FTRAN entry (as HEkk: update, then basicIndex_[p])
  HighsInt num_updates = 0;
  for (HighsInt q = 0; q < n && num_updates < 6; q += 5) {
    HVector aq = ftranColumn(q, true);
    HighsInt p = -1;
    for (HighsInt i = 0; i < n; i++)
      if (basic[i] >= n && std::fabs(aq.array[i]) > 0.5 &&
          (p < 0 || std::fabs(aq.array[i]) > std::fabs(aq.array[p])))
        p = i;
    if (p < 0) continue;
    HVector ep;
    ep.setup(n);
    HighsInt hint = kRebuildReasonNo;
    backend.update(&aq, &ep, &p, &hint);
    REQUIRE(hint == kRebuildReasonNo);
    basic[p] = q;
    num_updates++;
  }
  REQUIRE(num_updates >= 3);
  checkFactorOfBasis();

  // putIterate: the saved INVERT names the updated basis
  const InvertibleRepresentation inv = backend.getInvert();
  REQUIRE(static_cast<HighsInt>(inv.u_pivot_index.size()) == n);
  for (HighsInt j = 0; j < n; j++) REQUIRE(inv.u_pivot_index[j] == basic[j]);
  const std::vector<HighsInt> saved_basic = basic;

  // ... the search moves on: a different basis is factored
  std::iota(basic.begin(), basic.end(), n);
  REQUIRE(backend.build() == 0);

  // getIterate: HEkk restores the basis, then the INVERT; setInvert must
  // factor that basis and leave basicIndex_ alone
  basic = saved_basic;
  REQUIRE(backend.setInvert(inv));
  REQUIRE(basic == saved_basic);
  checkFactorOfBasis();

  // The factor goes on from the saved one: updates, and a second restore
  {
    HighsInt num_more = 0;
    for (HighsInt q = 1; q < n && num_more < 3; q += 5) {
      HVector aq = ftranColumn(q, true);
      HighsInt p = -1;
      for (HighsInt i = 0; i < n; i++)
        if (basic[i] >= n && std::fabs(aq.array[i]) > 0.5 &&
            (p < 0 || std::fabs(aq.array[i]) > std::fabs(aq.array[p])))
          p = i;
      if (p < 0) continue;
      HVector ep;
      ep.setup(n);
      HighsInt hint = kRebuildReasonNo;
      backend.update(&aq, &ep, &p, &hint);
      REQUIRE(hint == kRebuildReasonNo);
      basic[p] = q;
      num_more++;
    }
    REQUIRE(num_more >= 1);
    checkFactorOfBasis();
    basic = saved_basic;
    REQUIRE(backend.setInvert(inv));
    checkFactorOfBasis();
  }

  // The values of the matrix are not read: HiGHS may have the LP unscaled
  // in place, while the factor is of the scaled matrix
  {
    const std::vector<double> saved_value = value;
    for (double& v : value) v *= 1024.0;
    const InvertibleRepresentation again = backend.getInvert();
    std::iota(basic.begin(), basic.end(), n);
    REQUIRE(backend.build() == 0);
    basic = saved_basic;
    REQUIRE(backend.setInvert(again));
    value = saved_value;
    checkFactorOfBasis();
  }

  // A representation that is not of the restored basis is refused (HEkk
  // then refactors)
  {
    InvertibleRepresentation bad = inv;
    std::swap(bad.u_pivot_index[0], bad.u_pivot_index[1]);
    REQUIRE_FALSE(backend.setInvert(bad));
    REQUIRE(basic == saved_basic);
  }
  {
    InvertibleRepresentation bad = inv;
    bad.u_pivot_index.pop_back();  // another dimension
    REQUIRE_FALSE(backend.setInvert(bad));
  }
  {
    InvertibleRepresentation bad = inv;
    // of another backend, with the same matrix and basis
    HighsGtluBasisBackend other(config, nullptr);
    std::vector<HighsInt> other_basic = saved_basic;
    other.setup(n, n, n, start.data(), index.data(), value.data(),
                other_basic.data(), 0.1, 1e-10, nullptr);
    REQUIRE_FALSE(other.setInvert(bad));
    REQUIRE(other.build() == 0);
    REQUIRE_FALSE(other.setInvert(bad));
  }
  {
    InvertibleRepresentation bad = inv;
    bad.backend_factor.reset();  // no factor
    REQUIRE_FALSE(backend.setInvert(bad));
    // no factor in the backend: nothing to save
    REQUIRE_FALSE(backend.setInvert(backend.getInvert()));
  }
  REQUIRE(basic == saved_basic);
  // ... and the backend recovers with a build of the basis
  REQUIRE(backend.build() == 0);
  checkFactorOfBasis();
  REQUIRE(backend.setInvert(backend.getInvert()));
  checkFactorOfBasis();
}
#endif

namespace {

struct PlaygroundRun {
  std::vector<HighsModelStatus> status;
  std::vector<double> objective;
};

// Imitates HighsLpRelaxation::Playground: putIterate before the first
// branch LP, getIterate before every later one and at the end
PlaygroundRun runPlayground(const std::string& backend, const HighsLp& lp,
                            const std::vector<HighsInt>& cols,
                            const std::vector<double>& upper) {
  PlaygroundRun out;
  Highs h;
  h.setOptionValue("output_flag", kDevRun);
  h.setOptionValue(kPresolveString, kHighsOffString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyDual);
  h.setOptionValue("simplex_lu_backend", backend);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double obj0 = h.getObjectiveValue();
  for (size_t i = 0; i < cols.size(); i++) {
    if (i == 0) {
      REQUIRE(h.putIterate() == HighsStatus::kOk);
    } else {
      const HighsInt prev = cols[i - 1];
      REQUIRE(h.changeColBounds(prev, lp.col_lower_[prev],
                                lp.col_upper_[prev]) == HighsStatus::kOk);
    }
    REQUIRE(h.changeColBounds(cols[i], lp.col_lower_[cols[i]], upper[i]) ==
            HighsStatus::kOk);
    if (i > 0) REQUIRE(h.getIterate() == HighsStatus::kOk);
    h.run();
    out.status.push_back(h.getModelStatus());
    out.objective.push_back(h.getObjectiveValue());
    if (h.getModelStatus() == HighsModelStatus::kOptimal)
      checkKkt(h.getLp(), h.getSolution());
  }
  const HighsInt last = cols.back();
  REQUIRE(h.changeColBounds(last, lp.col_lower_[last], lp.col_upper_[last]) ==
          HighsStatus::kOk);
  REQUIRE(h.getIterate() == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getObjectiveValue() - obj0) <=
          1e-9 * (1.0 + std::fabs(obj0)));

  // Rows added or deleted after putIterate: the iterate is of another
  // LP, getIterate refuses it and the solve goes on from the basis
  REQUIRE(h.putIterate() == HighsStatus::kOk);
  const HighsInt c0 = cols[0];
  const HighsInt c1 = cols[1];
  const HighsInt cut_index[2] = {c0, c1};
  const double cut_value[2] = {1.0, 1.0};
  REQUIRE(h.addRow(-kHighsInf, kHighsInf, 2, cut_index, cut_value) ==
          HighsStatus::kOk);
  REQUIRE(h.getIterate() == HighsStatus::kError);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getObjectiveValue() - obj0) <=
          1e-9 * (1.0 + std::fabs(obj0)));
  // ... deleted again: the same LP as at putIterate.  Highs may have
  // dropped the simplex data with the deletion (kError), else the
  // iterate is restored; either way the solve must be right
  REQUIRE(h.deleteRows(lp.num_row_, lp.num_row_) == HighsStatus::kOk);
  (void)h.getIterate();
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getObjectiveValue() - obj0) <=
          1e-9 * (1.0 + std::fabs(obj0)));
  h.resetThreadScheduler(true);
  return out;
}

}  // namespace

TEST_CASE("LuBackend-put-get-iterate-strong-branching", "[highs_lu_backend]") {
  for (const std::string model : {"25fv47", "adlittle"}) {
    HighsLp lp;
    {
      Highs loader;
      loader.setOptionValue("output_flag", false);
      REQUIRE(loader.readModel(std::string(HIGHS_DIR) + "/check/instances/" +
                               model + ".mps") == HighsStatus::kOk);
      lp = loader.getLp();
      REQUIRE(loader.run() == HighsStatus::kOk);
      // "Branch" down on basic columns strictly inside their bounds
      const HighsSolution sol = loader.getSolution();
      std::vector<HighsInt> cols;
      std::vector<double> upper;
      for (HighsInt j = 0; j < lp.num_col_ && cols.size() < 8; j++) {
        const double x = sol.col_value[j];
        if (x > lp.col_lower_[j] + 1e-3 && x < lp.col_upper_[j] - 1e-3) {
          cols.push_back(j);
          upper.push_back(lp.col_lower_[j] + 0.5 * (x - lp.col_lower_[j]));
        }
      }
      REQUIRE(cols.size() >= 4);
      loader.resetThreadScheduler(true);
      INFO("model = " << model);
      const PlaygroundRun ref = runPlayground("highs", lp, cols, upper);
      for (const char* backend : {"gtlu", "gtlu_basis"}) {
        if (!isHighsLuBackendCompiled(HighsLuBackendType::kGtlu)) continue;
        INFO("backend = " << backend);
        const PlaygroundRun run = runPlayground(backend, lp, cols, upper);
        REQUIRE(run.status == ref.status);
        for (size_t i = 0; i < ref.objective.size(); i++) {
          if (ref.status[i] != HighsModelStatus::kOptimal) continue;
          REQUIRE(std::fabs(run.objective[i] - ref.objective[i]) <=
                  1e-7 * (1.0 + std::fabs(ref.objective[i])));
        }
      }
    }
  }
}

namespace {

// Largest relative residual of B x = b over some right-hand sides, with the
// B of the LP as given (not scaled) and the solves of the current INVERT
double basisSolveError(Highs& h) {
  const HighsLp& lp = h.getLp();
  const HighsInt num_row = lp.num_row_;
  std::vector<HighsInt> basic(num_row);
  REQUIRE(h.getBasicVariables(basic.data()) == HighsStatus::kOk);
  double error = 0.0;
  for (HighsInt r = 0; r < num_row; r += 1 + num_row / 16) {
    std::vector<double> b(num_row, 0.0);
    b[r] = 1.0;
    std::vector<double> x(num_row);
    REQUIRE(h.getBasisSolve(b.data(), x.data()) == HighsStatus::kOk);
    std::vector<double> residual(num_row, 0.0);
    std::vector<double> size(num_row, 0.0);
    residual[r] = -1.0;
    size[r] = 1.0;
    for (HighsInt i = 0; i < num_row; i++) {
      if (basic[i] < 0) {
        const HighsInt row = -(1 + basic[i]);
        residual[row] += x[i];
        size[row] += std::fabs(x[i]);
        continue;
      }
      for (HighsInt k = lp.a_matrix_.start_[basic[i]];
           k < lp.a_matrix_.start_[basic[i] + 1]; k++) {
        const HighsInt row = lp.a_matrix_.index_[k];
        residual[row] += lp.a_matrix_.value_[k] * x[i];
        size[row] += std::fabs(lp.a_matrix_.value_[k] * x[i]);
      }
    }
    for (HighsInt i = 0; i < num_row; i++)
      error = std::max(error, std::fabs(residual[i]) / (1.0 + size[i]));
  }
  return error;
}

}  // namespace

// Between solves HiGHS keeps the LP unscaled, but the INVERT is of the
// scaled basis matrix. gtlu_basis saved the matrix values that it saw at
// putIterate and refactored from them at getIterate: an INVERT of the
// unscaled matrix, used as one of the scaled matrix.
TEST_CASE("LuBackend-put-get-iterate-scaled", "[highs_lu_backend]") {
  const HighsInt scale_strategy =
      GENERATE(HighsInt{kSimplexScaleStrategyOff},
               HighsInt{kSimplexScaleStrategyForcedEquilibration});
  INFO("simplex_scale_strategy = " << scale_strategy);
  for (const std::string model : {"25fv47", "adlittle", "scrs8"}) {
    for (const char* backend : {"highs", "gtlu", "gtlu_basis"}) {
      const bool native = std::string(backend) == "highs";
      if (!native && !isHighsLuBackendCompiled(HighsLuBackendType::kGtlu))
        continue;
      INFO("model = " << model << ", backend = " << backend);
      Highs h;
      h.setOptionValue("output_flag", kDevRun);
      h.setOptionValue(kPresolveString, kHighsOffString);
      h.setOptionValue("simplex_scale_strategy", scale_strategy);
      h.setOptionValue("simplex_lu_backend", backend);
      REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                          ".mps") == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      const HighsLp lp = h.getLp();
      const HighsSolution solution = h.getSolution();
      const double objective = h.getObjectiveValue();
      std::vector<HighsInt> basic(lp.num_row_);
      REQUIRE(h.getBasicVariables(basic.data()) == HighsStatus::kOk);
      REQUIRE(basisSolveError(h) < 1e-8);
      REQUIRE(h.putIterate() == HighsStatus::kOk);
      HighsInt num_branch = 0;
      for (HighsInt j = 0; j < lp.num_col_ && num_branch < 6; j++) {
        const double x = solution.col_value[j];
        if (x < lp.col_lower_[j] + 1e-3 || x > lp.col_upper_[j] - 1e-3)
          continue;
        INFO("column " << j);
        num_branch++;
        REQUIRE(h.changeColBounds(j, lp.col_lower_[j],
                                  0.5 * (lp.col_lower_[j] + x)) ==
                HighsStatus::kOk);
        h.run();
        REQUIRE(h.changeColBounds(j, lp.col_lower_[j], lp.col_upper_[j]) ==
                HighsStatus::kOk);
        REQUIRE(h.getIterate() == HighsStatus::kOk);
        // The saved basis again, and an INVERT of it if there is one
        std::vector<HighsInt> restored(lp.num_row_);
        if (h.getBasicVariables(restored.data()) == HighsStatus::kOk) {
          REQUIRE(restored == basic);
          REQUIRE(basisSolveError(h) < 1e-8);
        }
        // The saved basis is optimal: (almost) no iterations
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(h.getInfo().simplex_iteration_count <= 2);
        REQUIRE(std::fabs(h.getObjectiveValue() - objective) <=
                1e-8 * (1.0 + std::fabs(objective)));
      }
      REQUIRE(num_branch >= 4);
      h.resetThreadScheduler(true);
    }
  }
}

// Strong branching restores the iterate before each trial: a wrong INVERT
// ended this MIP as "optimal" at -883.39
TEST_CASE("LuBackend-mip-strong-branching-scaled", "[highs_lu_backend]") {
  for (const char* backend : {"highs", "gtlu", "gtlu_basis"}) {
    if (std::string(backend) != "highs" &&
        !isHighsLuBackendCompiled(HighsLuBackendType::kGtlu))
      continue;
    for (HighsInt seed = 0; seed < 3; seed++) {
      INFO("backend = " << backend << ", seed = " << seed);
      Highs h;
      h.setOptionValue("output_flag", kDevRun);
      h.setOptionValue("threads", 1);
      h.setOptionValue("random_seed", seed);
      h.setOptionValue(kPresolveString, kHighsOffString);
      h.setOptionValue("mip_rel_gap", 0.0);
      h.setOptionValue("mip_abs_gap", 0.0);
      h.setOptionValue("mip_heuristic_effort", 0.0);
      h.setOptionValue("mip_pscost_minreliable", 20);
      h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyMaxValue);
      h.setOptionValue("simplex_lu_backend", backend);
      REQUIRE(h.readModel(std::string(HIGHS_DIR) +
                          "/check/instances/lu-strong-branching.mps") ==
              HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getObjectiveValue() + 941.345172) < 1e-4);
      h.resetThreadScheduler(true);
    }
  }
}

// The LP or the LU changes between putIterate and getIterate: the saved
// INVERT must not be used, and the next solve must be right. HFactor's saved
// INVERT is used after a change of the matrix or scaling with a solve in
// between, and any LU's after a change of the scaling alone: there only the
// next solve is checked
TEST_CASE("LuBackend-put-get-iterate-changed-lp", "[highs_lu_backend]") {
  const std::vector<std::string> changes = {
      "add row",     "replace row", "replace row, solve", "add column",
      "replace column", "coefficient", "coefficient, solve", "scaling",
      "LU backend"};
  for (const char* backend : {"highs", "gtlu", "gtlu_basis"}) {
    const bool native = std::string(backend) == "highs";
    if (!isHighsLuBackendCompiled(HighsLuBackendType::kGtlu)) continue;
    for (const std::string& change : changes) {
      INFO("backend = " << backend << ", change = " << change);
      Highs h;
      h.setOptionValue("output_flag", kDevRun);
      h.setOptionValue(kPresolveString, kHighsOffString);
      h.setOptionValue("simplex_scale_strategy",
                       kSimplexScaleStrategyForcedEquilibration);
      h.setOptionValue("simplex_lu_backend", backend);
      REQUIRE(h.readModel(std::string(HIGHS_DIR) +
                          "/check/instances/25fv47.mps") == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      const HighsLp lp = h.getLp();
      REQUIRE(h.putIterate() == HighsStatus::kOk);
      const HighsInt last_row = lp.num_row_ - 1;
      const HighsInt last_col = lp.num_col_ - 1;
      const HighsInt two[2] = {0, 1};
      const double coef[2] = {1.0, 3.0};
      if (change.find("replace row") == 0)
        REQUIRE(h.deleteRows(last_row, last_row) == HighsStatus::kOk);
      if (change == "replace column")
        REQUIRE(h.deleteCols(last_col, last_col) == HighsStatus::kOk);
      if (change.find(" row") != std::string::npos)
        REQUIRE(h.addRow(-kHighsInf, 1e6, 2, two, coef) == HighsStatus::kOk);
      if (change.find(" column") != std::string::npos)
        REQUIRE(h.addCol(1.0, 0.0, 1.0, 2, two, coef) == HighsStatus::kOk);
      if (change.find("coefficient") == 0) {
        for (HighsInt j = 0; j < lp.num_col_; j += 3) {
          const HighsInt el = lp.a_matrix_.start_[j];
          if (el == lp.a_matrix_.start_[j + 1]) continue;
          REQUIRE(h.changeCoeff(lp.a_matrix_.index_[el], j,
                                1.01 * lp.a_matrix_.value_[el]) ==
                  HighsStatus::kOk);
        }
      }
      if (change == "scaling") {
        h.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
        h.run();
      }
      if (change == "LU backend") {
        h.setOptionValue("simplex_lu_backend", native ? "gtlu_basis" : "highs");
        h.run();
      }
      if (change.find(", solve") != std::string::npos) h.run();
      const HighsLp changed = h.getLp();
      if (h.getIterate() == HighsStatus::kOk && !native &&
          change != "scaling") {
        std::vector<HighsInt> basic(changed.num_row_);
        if (h.getBasicVariables(basic.data()) == HighsStatus::kOk)
          CHECK(basisSolveError(h) < 1e-8);
      }
      h.run();
      Highs fresh;
      fresh.setOptionValue("output_flag", kDevRun);
      REQUIRE(fresh.passModel(changed) == HighsStatus::kOk);
      REQUIRE(fresh.run() == HighsStatus::kOk);
      CHECK(h.getModelStatus() == fresh.getModelStatus());
      if (fresh.getModelStatus() == HighsModelStatus::kOptimal)
        CHECK(std::fabs(h.getObjectiveValue() - fresh.getObjectiveValue()) <=
              1e-6 * (1.0 + std::fabs(fresh.getObjectiveValue())));
      h.resetThreadScheduler(true);
    }
  }
}

#ifdef HIGHS_WITH_GTLU
// HiGHS keeps some HVectors at their old length after rows (MIP cuts) are
// deleted: HighsLpRelaxation's row_ep only grows, and HFactor solves the
// first num_row entries.  gtlu_basis moved such storage into a gtlu
// SparseVec longer than the basis, which gtlu then did not solve: the
// right-hand side came back as the "solution" (wrong BTRANs, wrong LP
// optima, an invalid MIP dual bound).
TEST_CASE("LuBackend-gtlu-basis-longer-hvector", "[highs_lu_backend]") {
  const HighsInt n = 64;
  const HighsInt extra = 9;
  std::vector<HighsInt> start, index;
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  HighsLuConfig config;
  config.backend = HighsLuBackendType::kGtluBasis;
  config.verify = 1;
  HighsGtluBasisBackend backend(config, nullptr);
  std::vector<HighsInt> bi(n);
  std::iota(bi.begin(), bi.end(), HighsInt{0});
  backend.setup(n, n, n, start.data(), index.data(), value.data(), bi.data(),
                0.1, 1e-10, nullptr);
  REQUIRE(backend.build() == 0);
  for (const bool transpose : {false, true}) {
    for (HighsInt r = 0; r < n; r += 5) {
      INFO("transpose = " << transpose << ", r = " << r);
      HVector ref;
      ref.setup(n);
      ref.clear();
      ref.index[0] = r;
      ref.array[r] = 1.0;
      ref.count = 1;
      HVector big;
      big.setup(n + extra);
      big.clear();
      big.index[0] = r;
      big.array[r] = 1.0;
      big.count = 1;
      if (transpose) {
        backend.btran(ref, 0.0, nullptr);
        backend.btran(big, 0.0, nullptr);
      } else {
        backend.ftran(ref, 0.0, nullptr);
        backend.ftran(big, 0.0, nullptr);
      }
      // the storage keeps its length
      REQUIRE(big.size == n + extra);
      REQUIRE(static_cast<HighsInt>(big.array.size()) == n + extra);
      REQUIRE(big.count == ref.count);
      for (HighsInt i = 0; i < n; i++) REQUIRE(big.array[i] == ref.array[i]);
      for (HighsInt i = n; i < n + extra; i++) REQUIRE(big.array[i] == 0.0);
      // and it is a solve: B x = e_r (B^T y = e_r), normwise backward
      // error (the componentwise one hits the rounding floor on the zero
      // rows of e_r)
      std::vector<double> ax(n, 0.0);
      double norm_a = 0.0, norm_x = 0.0, res = 0.0;
      for (HighsInt j = 0; j < n; j++) {
        double cn = 0.0;
        for (HighsInt k = start[j]; k < start[j + 1]; k++) {
          if (transpose)
            ax[j] += value[k] * big.array[index[k]];
          else
            ax[index[k]] += value[k] * big.array[j];
          cn += std::fabs(value[k]);
        }
        norm_a = std::max(norm_a, cn);
        norm_x = std::max(norm_x, std::fabs(big.array[j]));
      }
      for (HighsInt i = 0; i < n; i++)
        res = std::max(res, std::fabs((i == r ? 1.0 : 0.0) - ax[i]));
      REQUIRE(res / (norm_a * norm_x + 1.0) < 1e-14);
    }
  }
  const HighsLuDiagnostics& d = backend.diagnostics();
  REQUIRE(d.num_fitted_solves > 0);
  REQUIRE(d.num_refused_solves == 0);
  REQUIRE(d.num_verified_solves > 0);
  REQUIRE(d.num_verify_failures == 0);
}

// HSimplexNla solves an LP in its unscaled space with a scaled factor
// (scale_ set, e.g. a MIP's sub-MIP LP): the update then gets the pivot
// of the entering column in the factor's space, which is a scale factor
// times the column of the entering FTRAN.  gtlu_basis used to refactor
// on every such iteration; updateScaled makes the FT update instead.
TEST_CASE("LuBackend-gtlu-basis-update-scaled", "[highs_lu_backend]") {
  const HighsInt n = 64;
  std::vector<HighsInt> start, index;
  std::vector<double> value;
  makeAdverseBasis(n, start, index, value);
  HighsLuConfig config;
  config.backend = HighsLuBackendType::kGtluBasis;
  config.verify = 1;
  HighsGtluBasisBackend backend(config, nullptr);
  std::vector<HighsInt> bi(n);
  std::iota(bi.begin(), bi.end(), HighsInt{0});
  backend.setup(n, n, n, start.data(), index.data(), value.data(), bi.data(),
                0.1, 1e-10, nullptr);
  REQUIRE(backend.build() == 0);
  // B as dense columns, kept current through the updates
  std::vector<std::vector<double>> cols(n, std::vector<double>(n, 0.0));
  for (HighsInt j = 0; j < n; j++)
    for (HighsInt k = start[j]; k < start[j + 1]; k++)
      cols[j][index[k]] = value[k];
  HighsRandom random;
  for (HighsInt step = 0; step < 20; step++) {
    INFO("step = " << step);
    // entering column a: a combination of two current columns, so B
    // stays nonsingular when it replaces one of them
    const HighsInt p = (7 * step + 3) % n;
    const HighsInt q = (p + 5) % n;
    std::vector<double> a(n, 0.0);
    for (HighsInt i = 0; i < n; i++)
      a[i] = 1.5 * cols[p][i] + 0.25 * cols[q][i];
    HVector aq;
    aq.setup(n);
    aq.clear();
    for (HighsInt i = 0; i < n; i++)
      if (a[i] != 0.0) {
        aq.index[aq.count++] = i;
        aq.array[i] = a[i];
      }
    aq.packFlag = true;
    backend.ftran(aq, 0.0, nullptr);
    // the column that enters is s * a; its pivot is s * (B^{-1} a)_p
    const double s = 0.5 + random.fraction();
    aq.array[p] *= s;
    HighsInt row_out = p;
    HighsInt hint = -1;
    HVector ep;
    ep.setup(n);
    backend.updateScaled(&aq, &ep, &row_out, &hint, s);
    REQUIRE(hint == kRebuildReasonNo);
    for (HighsInt i = 0; i < n; i++) cols[p][i] = s * a[i];
    // solves against the explicit updated B
    for (const bool transpose : {false, true}) {
      std::vector<double> b(n);
      for (HighsInt i = 0; i < n; i++) b[i] = random.fraction() - 0.5;
      std::vector<double> x = b;
      if (transpose)
        backend.btran(x);
      else
        backend.ftran(x);
      double res = 0.0, norm_x = 0.0, norm_b = 0.0, norm_a = 0.0;
      for (HighsInt j = 0; j < n; j++) {
        double cn = 0.0;
        for (HighsInt i = 0; i < n; i++) cn += std::fabs(cols[j][i]);
        norm_a = std::max(norm_a, cn);
        norm_x = std::max(norm_x, std::fabs(x[j]));
        norm_b = std::max(norm_b, std::fabs(b[j]));
      }
      for (HighsInt i = 0; i < n; i++) {
        double r = b[i];
        for (HighsInt j = 0; j < n; j++)
          r -= transpose ? cols[i][j] * x[j] : cols[j][i] * x[j];
        res = std::max(res, std::fabs(r));
      }
      REQUIRE(res / (norm_a * norm_x + norm_b) < 1e-13);
    }
  }
  REQUIRE(backend.diagnostics().num_updates == 20);
  REQUIRE(backend.diagnostics().num_verify_failures == 0);
}

// The same through the Highs API, as the MIP does it: an LP whose cut
// rows were added then deleted, BTRANs into a buffer of the old length
TEST_CASE("LuBackend-gtlu-basis-row-ep-after-deleted-rows",
          "[highs_lu_backend]") {
  for (const std::string model : {"adlittle", "avgas", "25fv47"}) {
    INFO("model = " << model);
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    h.setOptionValue(kPresolveString, kHighsOffString);
    h.setOptionValue("simplex_lu_backend", "gtlu_basis");
    h.setOptionValue("gtlu_verify_solves", 1);
    REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                        ".mps") == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    const HighsLp lp0 = h.getLp();
    const HighsInt num_row0 = lp0.num_row_;
    // "cuts": copies of the first rows with their bounds relaxed
    const HighsInt num_cut = std::min(HighsInt{12}, num_row0);
    HighsSparseMatrix ar = lp0.a_matrix_;
    ar.ensureRowwise();
    std::vector<double> lower(num_cut, -kHighsInf), upper(num_cut);
    std::vector<HighsInt> cut_start(num_cut + 1, 0), cut_index;
    std::vector<double> cut_value;
    const std::vector<double>& x = h.getSolution().col_value;
    for (HighsInt c = 0; c < num_cut; c++) {
      double act = 0.0;
      for (HighsInt k = ar.start_[c]; k < ar.start_[c + 1]; k++) {
        cut_index.push_back(ar.index_[k]);
        cut_value.push_back(ar.value_[k]);
        act += ar.value_[k] * x[ar.index_[k]];
      }
      upper[c] = act + 1.0;
      cut_start[c + 1] = static_cast<HighsInt>(cut_index.size());
    }
    REQUIRE(h.addRows(num_cut, lower.data(), upper.data(),
                      static_cast<HighsInt>(cut_index.size()), cut_start.data(),
                      cut_index.data(), cut_value.data()) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    // a buffer sized while the cuts were in, as HighsLpRelaxation's row_ep
    HVector row_ep;
    row_ep.setup(num_row0 + num_cut);
    REQUIRE(h.deleteRows(num_row0, num_row0 + num_cut - 1) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    std::vector<double> dense(num_row0);
    for (HighsInt r = 0; r < num_row0; r++) {
      INFO("row = " << r);
      REQUIRE(h.getBasisInverseRowSparse(r, row_ep) == HighsStatus::kOk);
      REQUIRE(row_ep.size == num_row0 + num_cut);
      REQUIRE(h.getBasisInverseRow(r, dense.data()) == HighsStatus::kOk);
      std::vector<double> sparse(num_row0, 0.0);
      for (HighsInt k = 0; k < row_ep.count; k++) {
        REQUIRE(row_ep.index[k] < num_row0);
        sparse[row_ep.index[k]] = row_ep.array[row_ep.index[k]];
      }
      for (HighsInt i = 0; i < num_row0; i++)
        REQUIRE(std::fabs(sparse[i] - dense[i]) <=
                1e-9 * (1.0 + std::fabs(dense[i])));
    }
    h.resetThreadScheduler(true);
  }
}
#endif

#ifdef HIGHS_WITH_GTLU
// GTLU_EXPECTED_VERSION is the version of the gtopt-lu project that was built
TEST_CASE("LuBackend-gtlu-version", "[highs_lu_backend]") {
  const std::string version = GTLU_EXPECTED_VERSION;
  REQUIRE(!version.empty());
  REQUIRE(highsGtluVersion() == version);
  for (const bool basis : {false, true}) {
    HighsLuConfig config;
    config.backend =
        basis ? HighsLuBackendType::kGtluBasis : HighsLuBackendType::kGtlu;
    const std::string name = (basis ? "gtlu_basis " : "gtlu ") + version;
    const std::unique_ptr<HighsLuBackend> backend =
        basis ? createHighsGtluBasisBackend(config, nullptr)
              : createHighsGtluBackend(config, nullptr);
    REQUIRE(std::string(backend->name()) == name);
    REQUIRE(describeHighsLuBackend(config).rfind(name + " (", 0) == 0);
  }
}
#endif

#ifdef HIGHS_WITH_GTLU
TEST_CASE("LuBackend-continue-with-hfactor", "[highs_lu_backend]") {
  // The two first columns are nearly dependent, and gtlu finds a basis with
  // both singular after one update, so that there is no basis to go back to
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, 0, 0};
  lp.col_lower_ = {0, 0, 0, -kHighsInf};
  lp.col_upper_.assign(4, kHighsInf);
  lp.row_lower_.assign(5, -kHighsInf);
  lp.row_upper_ = {0, 0, 0, 0, -1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 4, 8, 11, 14};
  lp.a_matrix_.index_ = {0, 2, 3, 4, 0, 2, 3, 4, 0, 1, 4, 1, 2, 4};
  lp.a_matrix_.value_ = {2, -1, 3e6, -1, -1e13, 1,    -3000001,
                         1, 1,  1,   -2, 1e7,   -1e7, 1};
  auto count = [](const std::string& log, const std::string& text) {
    int num = 0;
    for (size_t at = log.find(text); at != std::string::npos;
         at = log.find(text, at + 1))
      num++;
    return num;
  };
  const std::string warning = "this solve continues with HFactor";
  for (const std::string backend : {"gtlu", "gtlu_basis"}) {
    CAPTURE(backend);
    std::string log;
    Highs h;
    h.setOptionValue("log_to_console", kDevRun);
    h.setCallback(
        [&log](int, const std::string& message, const HighsCallbackOutput*,
               HighsCallbackInput*, void*) { log += message; },
        nullptr);
    h.startCallback(kCallbackLogging);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_lu_backend", backend);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // The full factorization of gtlu copes with that basis. The environment can
    // replace the backend
    const char* env = std::getenv("HIGHS_SIMPLEX_LU_BACKEND");
    const std::string used = env && *env ? env : backend;
    REQUIRE(count(log, warning) == (used == "gtlu_basis" ? 1 : 0));

    // The next solve uses the backend again, from the basis of the first. That
    // basis is nearly singular, so that optimality isn't certain
    log.clear();
    REQUIRE(h.changeColCost(2, 1) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(count(log, "LU backend summary [gtlu") > 0);

    // As does a solve from a basis for which the factorization is of HFactor
    REQUIRE(h.setOptionValue("simplex_lu_backend", "highs") ==
            HighsStatus::kOk);
    REQUIRE(h.changeColCost(2, 0.5) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    log.clear();
    REQUIRE(h.setOptionValue("simplex_lu_backend", backend) ==
            HighsStatus::kOk);
    REQUIRE(h.changeColCost(2, 0.25) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(count(log, "LU backend summary [gtlu") > 0);

    // And another LP, without such a basis, is solved by the backend
    HighsLp other = lp;
    other.col_cost_ = {1, 1, 1, 0};
    other.col_lower_.assign(4, 0);
    other.row_lower_.assign(5, 1);
    other.row_upper_.assign(5, kHighsInf);
    other.a_matrix_.value_ = {2, 1, 3, 1, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1};
    log.clear();
    REQUIRE(h.passModel(other) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(count(log, "LU backend summary [gtlu") > 0);
    REQUIRE(count(log, warning) == 0);
    REQUIRE(count(log, "ERROR") == 0);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("LuBackend-restart-with-hfactor", "[highs_lu_backend]") {
  // gtlu fails for this LP. Simplex with HFactor from the same basis has to go
  // on after a singular basis, or start again from a logical one
  HighsLp lp;
  lp.num_col_ = 5;
  lp.num_row_ = 5;
  lp.col_cost_ = {0, 0, -0.4, 0, 0};
  lp.col_lower_ = {0, 0, 0, 0, -kHighsInf};
  lp.col_upper_ = {kHighsInf, 0.6, kHighsInf, 0.3, kHighsInf};
  lp.row_lower_ = {0, 20605194.270951152, 0, -kHighsInf, 58160.686111243347};
  lp.row_upper_ = {136447376501.51822, 21000000, 6000, 4222192.9109463831,
                   58160.686111243347};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8, 11};
  lp.a_matrix_.index_ = {1, 4, 1, 3, 2, 4, 0, 3, 0, 1, 3};
  lp.a_matrix_.value_ = {92551.666729387274,
                         92505.105756814504,
                         158242461.60620815,
                         32505259.734545447,
                         10000,
                         -1,
                         -9590000,
                         -0.10878628477346067,
                         9791819680.2805882,
                         0.8,
                         111.05393094671867};
  std::string log;
  Highs h;
  h.setOptionValue("log_to_console", kDevRun);
  h.setCallback(
      [&log](int, const std::string& message, const HighsCallbackOutput*,
             HighsCallbackInput*, void*) { log += message; },
      nullptr);
  h.startCallback(kCallbackLogging);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("simplex_scale_strategy", 4);
  h.setOptionValue("simplex_lu_backend", "gtlu_basis");
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(log.find("cannot factorize the basis matrix") != std::string::npos);
  const double objective = h.getInfo().objective_function_value;

  Highs ref;
  ref.setOptionValue("output_flag", kDevRun);
  ref.setOptionValue("presolve", kHighsOffString);
  ref.setOptionValue("simplex_scale_strategy", 4);
  REQUIRE(ref.passModel(lp) == HighsStatus::kOk);
  REQUIRE(ref.run() == HighsStatus::kOk);
  REQUIRE(ref.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(objective - ref.getInfo().objective_function_value) < 1e-6);
  h.resetThreadScheduler(true);
}

TEST_CASE("LuBackend-restart-after-unknown", "[highs_lu_backend]") {
  // Ill-conditioned LP that simplex doesn't solve after gtlu fails: it ends
  // "Unknown", and is solved again with HFactor from a logical basis
  Highs h;
  h.setOptionValue("log_to_console", kDevRun);
  h.setOptionValue("small_matrix_value", 1e-12);
  REQUIRE(h.readModel(std::string(HIGHS_DIR) +
                      "/check/instances/crossover-failure.lp") !=
          HighsStatus::kError);
  HighsLp lp = h.getLp();
  lp.integrality_.clear();
  std::string log;
  h.setCallback(
      [&log](int, const std::string& message, const HighsCallbackOutput*,
             HighsCallbackInput*, void*) { log += message; },
      nullptr);
  h.startCallback(kCallbackLogging);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_lu_backend", "gtlu_basis");
  HighsInt num_restart = 0;
  for (const unsigned seed : {0, 1, 2, 3}) {
    CAPTURE(seed);
    log.clear();
    REQUIRE(h.passModel(perturbedLp(lp, seed, 1e-9)) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(h.getModelStatus() != HighsModelStatus::kNotset);
    if (log.find("solve again with HFactor from a logical basis") !=
        std::string::npos)
      num_restart++;
  }
  REQUIRE(num_restart > 0);
  h.resetThreadScheduler(true);
}
#endif

#ifndef HIGHS_WITH_GTLU
TEST_CASE("LuBackend-gtlu-unavailable-error", "[highs_lu_backend]") {
  for (const char* backend : {"gtlu", "gtlu_basis"}) {
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    REQUIRE(h.passModel(makeDegenerateMaxLp()) == HighsStatus::kOk);
    for (const std::string option :
         {"simplex_lu_backend", "crossover_lu_backend"}) {
      std::string before, after;
      REQUIRE(h.getOptionValue(option, before) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue(option, backend) == HighsStatus::kError);
      REQUIRE(h.getOptionValue(option, after) == HighsStatus::kOk);
      REQUIRE(after == before);
    }
    HighsOptions options = h.getOptions();
    options.simplex_lu_backend = backend;
    REQUIRE(h.passOptions(options) == HighsStatus::kError);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    h.resetThreadScheduler(true);
  }
}
#endif

#ifdef HIGHS_WITH_GTLU
TEST_CASE("LuBackend-ipx-gtlu-update-sparse-pattern", "[highs_lu_backend]") {
  // The gtlu LU of IPX crossover hands the FTRAN/BTRAN results of a basis
  // update to IPX with their sparsity pattern, so that crossover's pushes
  // work on the nonzeros only. The basis is block diagonal with 2x2 blocks,
  // so every such result has at most two nonzeros
  const ipx::Int dim = 200;
  std::vector<ipx::Int> begin, end, index;
  std::vector<double> value;
  for (ipx::Int j = 0; j < dim; j++) {
    const ipx::Int partner = j % 2 == 0 ? j + 1 : j - 1;
    begin.push_back(static_cast<ipx::Int>(index.size()));
    index.push_back(std::min(j, partner));
    value.push_back(j % 2 == 0 ? 4.0 + j % 7 : 1.0);
    index.push_back(std::max(j, partner));
    value.push_back(j % 2 == 0 ? 1.0 : 3.0 + j % 5);
    end.push_back(static_cast<ipx::Int>(index.size()));
  }
  ipx::Control control;
  ipx::GtluLuUpdate lu(control, dim);
  REQUIRE(lu.Factorize(begin.data(), end.data(), index.data(), value.data(),
                       false) == 0);

  // checks that lhs has a valid pattern, holding exactly its nonzeros, and
  // the values of the dense solve with the same right-hand side
  auto check = [&](const ipx::IndexedVector& lhs, const ipx::Vector& rhs,
                   const char trans) {
    REQUIRE(lhs.nnz() >= 0);
    REQUIRE(lhs.sparse());
    ipx::Vector dense(dim);
    lu.SolveDense(rhs, dense, trans);
    std::vector<char> in_pattern(dim, 0);
    for (ipx::Int k = 0; k < lhs.nnz(); k++) {
      const ipx::Int i = lhs.pattern()[k];
      REQUIRE(i >= 0);
      REQUIRE(i < dim);
      REQUIRE(!in_pattern[i]);
      in_pattern[i] = 1;
    }
    for (ipx::Int i = 0; i < dim; i++) {
      REQUIRE(std::fabs(lhs[i] - dense[i]) <= 1e-12 * (1 + std::fabs(dense[i])));
      if (lhs[i] != 0.0) REQUIRE(in_pattern[i]);
    }
    REQUIRE(lhs.nnz() <= 2);
  };

  for (const ipx::Int p : {ipx::Int{0}, ipx::Int{7}, dim - 1}) {
    CAPTURE(p);
    ipx::IndexedVector lhs(dim);
    ipx::Vector rhs(dim);
    rhs[p] = 1.0;

    const ipx::Int bi[] = {p};
    const double bx[] = {1.0};
    lu.FtranForUpdate(1, bi, bx, lhs);
    check(lhs, rhs, 'n');

    lu.BtranForUpdate(p, lhs);
    check(lhs, rhs, 't');
  }
}
#endif

#if defined(HIGHS_WITH_GTLU) && !defined(_WIN32)
TEST_CASE("LuBackend-refused-update", "[highs_lu_backend]") {
  // The backend refuses the k-th update, so that its factor is of the previous
  // basis. The rebuild must factorize, even if its reason has become one that
  // doesn't need to: adlittle ends phase 1 of the primal simplex with update
  // 36. Count the rebuilds for which the reason was replaced, and
  // those for which the check of the solution error would not have noticed
  const char* name = "HIGHS_GTLU_REFUSE_UPDATE";
  const std::string replaced =
      "LU backend needs a factorization (\"Possibly singular basis\"), but";
  const std::string error_is = "and the solution error is ";
  HighsInt num_solve = 0, num_replaced = 0, num_not_noticed = 0;
  for (const std::string model : {"afiro", "adlittle", "scrs8", "stair"}) {
    const std::string model_file =
        std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
    HighsLp lp;
    {
      Highs h;
      h.setOptionValue("output_flag", kDevRun);
      REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
      lp = h.getLp();
    }
    for (const HighsInt strategy :
         {kSimplexStrategyDualPlain, kSimplexStrategyDualMulti,
          kSimplexStrategyPrimal}) {
      Highs ref;
      ref.setOptionValue("output_flag", kDevRun);
      ref.setOptionValue("presolve", kHighsOffString);
      ref.setOptionValue("simplex_strategy", strategy);
      REQUIRE(ref.passModel(lp) == HighsStatus::kOk);
      REQUIRE(ref.run() == HighsStatus::kOk);
      REQUIRE(ref.getModelStatus() == HighsModelStatus::kOptimal);
      const double objective = ref.getInfo().objective_function_value;
      for (const std::string backend : {"gtlu", "gtlu_basis"}) {
        for (HighsInt k = 1; k <= 40; k++) {
          CAPTURE(model, strategy, backend, k);
          std::string log;
          Highs h;
          h.setOptionValue("log_to_console", kDevRun);
          h.setCallback([&log](int, const std::string& message,
                               const HighsCallbackOutput*, HighsCallbackInput*,
                               void*) { log += message; },
                        nullptr);
          h.startCallback(kCallbackLogging);
          h.setOptionValue("log_dev_level", 1);
          h.setOptionValue("presolve", kHighsOffString);
          h.setOptionValue("simplex_strategy", strategy);
          h.setOptionValue("simplex_lu_backend", backend);
          REQUIRE(h.passModel(lp) == HighsStatus::kOk);
          setenv(name, std::to_string(k).c_str(), 1);
          const HighsStatus status = h.run();
          unsetenv(name);
          REQUIRE(status == HighsStatus::kOk);
          REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
          REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <=
                  1e-6 * (1 + std::fabs(objective)));
          num_solve++;
          for (size_t at = log.find(replaced); at != std::string::npos;
               at = log.find(replaced, at + 1)) {
            num_replaced++;
            const size_t error_at = log.find(error_is, at);
            REQUIRE(error_at != std::string::npos);
            const double error =
                std::strtod(log.c_str() + error_at + error_is.size(), nullptr);
            if (error <=
                h.getOptions().rebuild_refactor_solution_error_tolerance)
              num_not_noticed++;
          }
        }
      }
    }
  }
  if (kDevRun)
    printf("%d solves, reason replaced in %d rebuilds, %d not noticed\n",
           int(num_solve), int(num_replaced), int(num_not_noticed));
  REQUIRE(num_solve > 0);
  REQUIRE(num_replaced > 0);
  Highs::resetThreadScheduler(true);
}
#endif

#ifndef _WIN32
TEST_CASE("LuBackend-mip-unavailable-error", "[highs_lu_backend]") {
  // The environment isn't checked when options are set. A MIP must not start
  // with an LU backend that cannot be used: its nodes would be declared
  // infeasible
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  std::vector<std::string> backends = {"unknown"};
#ifndef HIGHS_WITH_GTLU
  backends.push_back("gtlu");
  backends.push_back("gtlu_basis");
#endif
  for (const char* name :
       {"HIGHS_SIMPLEX_LU_BACKEND", "HIGHS_CROSSOVER_LU_BACKEND"}) {
    const char* value = std::getenv(name);
    const bool was_set = value != nullptr;
    const std::string before = was_set ? value : "";
    for (const std::string& backend : backends) {
      CAPTURE(name, backend);
      Highs h;
      h.setOptionValue("output_flag", kDevRun);
      REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
      setenv(name, backend.c_str(), 1);
      const HighsStatus status = h.run();
      if (was_set) {
        setenv(name, before.c_str(), 1);
      } else {
        unsetenv(name);
      }
      REQUIRE(status == HighsStatus::kError);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kSolveError);
      REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusNone);
      // The same object solves it when the backend can be used
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - 1201500) < 1);
      h.resetThreadScheduler(true);
    }
  }
}
#endif

static std::vector<std::string> simplexLuBackends() {
#ifdef HIGHS_WITH_GTLU
  return {"highs", "gtlu", "gtlu_basis"};
#else
  return {"highs"};
#endif
}

TEST_CASE("LuBackend-small-solve-values", "[highs_lu_backend]") {
  // The solution has one value that is the difference of nearly equal numbers,
  // exact in double precision, and of a few rounding units of them. It must not
  // be dropped as if it were a rounding error
  const double eps = std::numeric_limits<double>::epsilon();
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 3;
  lp.col_cost_ = {0, 0, 0};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {0, 0, 0};
  lp.row_upper_ = {1, 1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 3, 5, 6};
  lp.a_matrix_.index_ = {0, 1, 2, 1, 2, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1};
  HighsBasis basis;
  basis.valid = true;
  basis.col_status.assign(3, HighsBasisStatus::kBasic);
  basis.row_status.assign(3, HighsBasisStatus::kLower);
  for (const std::string& backend : simplexLuBackends()) {
    for (const double num_unit : {16.0, 64.0, 900.0}) {
      CAPTURE(backend, num_unit);
      Highs h;
      h.setOptionValue("output_flag", kDevRun);
      h.setOptionValue("simplex_scale_strategy", 0);
      REQUIRE(h.setOptionValue("simplex_lu_backend", backend) ==
              HighsStatus::kOk);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
      std::vector<HighsInt> basic_variables(3);
      REQUIRE(h.getBasicVariables(basic_variables.data()) == HighsStatus::kOk);
      const double base = 1024;
      const double above = base * (1 + num_unit * eps);
      // x_0 = base, x_1 = above - base, x_2 = 0
      std::vector<double> rhs = {base, above, above};
      std::vector<double> x(3);
      REQUIRE(h.getBasisSolve(rhs.data(), x.data()) == HighsStatus::kOk);
      REQUIRE(x[0] == base);
      REQUIRE(x[1] == above - base);
      REQUIRE(x[2] == 0);
      // y_2 = base, y_1 = 0, y_0 = above - base
      rhs = {above, base, base};
      REQUIRE(h.getBasisTransposeSolve(rhs.data(), x.data()) ==
              HighsStatus::kOk);
      REQUIRE(x[0] == above - base);
      REQUIRE(x[1] == 0);
      REQUIRE(x[2] == base);
    }
  }
}

TEST_CASE("LuBackend-small-solve-values-lp", "[highs_lu_backend]") {
  // Ill-conditioned LP: gtlu_basis dropped a pivot of the ratio test, and the
  // dual simplex stopped with excessive primal values
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/lu-small-solve-values.mps";
  for (const std::string& backend : simplexLuBackends()) {
    CAPTURE(backend);
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    h.setOptionValue("simplex_scale_strategy", 4);
    REQUIRE(h.setOptionValue("simplex_lu_backend", backend) ==
            HighsStatus::kOk);
    REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - 1985.207076) <
            1e-4);
  }
}

TEST_CASE("DualRatio-large-dual", "[highs_lu_backend]") {
  // The tolerance is lost in a dual near 1e9 or larger. The product
  // theta * alpha is then below the dual for some values, but the column
  // attains its own ratio
  const double tolerance = 1e-7;
  HighsInt num_product_fails = 0;
  double dual = 8.4e9;
  for (HighsInt k = 0; k < 1000; k++) {
    dual = std::nextafter(dual, kHighsInf);
    const double alpha = 2731.0 + 0.001 * k;
    const double theta = (dual + tolerance) / alpha;
    if (dual > theta * alpha) num_product_fails++;
    REQUIRE(dualRatioAttained(dual, alpha, tolerance, theta));
    // Not for a column with a larger ratio, or without a valid pivot
    REQUIRE(!dualRatioAttained(1.001 * dual, alpha, tolerance, theta));
    REQUIRE(!dualRatioAttained(dual, 0.999 * alpha, tolerance, theta));
    REQUIRE(!dualRatioAttained(dual, 0, tolerance, theta));
    REQUIRE(!dualRatioAttained(dual, -alpha, tolerance, theta));
  }
  REQUIRE(num_product_fails > 0);
}

TEST_CASE("DualRatio-large-dual-lp", "[highs_lu_backend]") {
  // The only column of the dual ratio test has a dual of 8.4e9, and was
  // rejected by the last bit of a product: solve error for an LP that has an
  // optimal solution (upstream issue 4019)
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/dual-ratio-tie.mps";
  for (const std::string& backend : simplexLuBackends()) {
    CAPTURE(backend);
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
    h.setOptionValue("simplex_scale_strategy", 4);
    REQUIRE(h.setOptionValue("simplex_lu_backend", backend) ==
            HighsStatus::kOk);
    REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(h.getInfo().objective_function_value + 8963637.015) <
            0.1);
  }
}

TEST_CASE("DualRatio-no-column", "[highs_lu_backend]") {
  // Duals as large as in DualRatio-large-dual, but the infeasible row has no
  // column with a pivot of the right sign: the LP must stay infeasible
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {8.4e9, 9.1e9};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {1, 1};
  lp.row_upper_ = {kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {2731, -2731, 1500, -1700};
  for (const std::string& backend : simplexLuBackends()) {
    CAPTURE(backend);
    Highs h;
    h.setOptionValue("output_flag", kDevRun);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("simplex_strategy", kSimplexStrategyDual);
    REQUIRE(h.setOptionValue("simplex_lu_backend", backend) ==
            HighsStatus::kOk);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    h.run();
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}
