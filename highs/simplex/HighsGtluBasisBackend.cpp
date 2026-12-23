/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HighsGtluBasisBackend.cpp
 * @brief gtopt-lu (gtlu::BasisLu) hypersparse basis LU backend for HiGHS
 */
#include "simplex/HighsGtluBasisBackend.h"

#ifdef HIGHS_WITH_GTLU

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <gtlu/basis_lu.hpp>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

double elapsedSeconds(const Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

template <typename T>
std::span<const gtlu::Index> asGtluIndices(const T* ptr, const size_t count,
                                           std::vector<gtlu::Index>& tmp) {
  if constexpr (std::is_same_v<T, gtlu::Index>) {
    return {reinterpret_cast<const gtlu::Index*>(ptr), count};
  } else {
    tmp.clear();
    if (count > 0) tmp.assign(ptr, ptr + count);
    return tmp;
  }
}

void adoptHVector(HVector& rhs, gtlu::SparseVec& sv) {
  if constexpr (std::is_same_v<HighsInt, gtlu::Index>) {
    sv.adopt(gtlu::SparseVec::Storage{
        .index = std::move(rhs.index),
        .array = std::move(rhs.array),
        .count = rhs.count,
    });
  } else {
    sv.resize(rhs.size);
    sv.count = rhs.count;
    for (HighsInt k = 0; k < rhs.count; k++) {
      sv.index[k] = rhs.index[k];
      sv.array[rhs.index[k]] = rhs.array[rhs.index[k]];
    }
    if (rhs.count < 0) {
      for (HighsInt i = 0; i < rhs.size; i++) sv.array[i] = rhs.array[i];
    }
  }
}

void releaseHVector(gtlu::SparseVec& sv, HVector& rhs) {
  if constexpr (std::is_same_v<HighsInt, gtlu::Index>) {
    gtlu::SparseVec::Storage s = sv.release();
    rhs.index = std::move(s.index);
    rhs.array = std::move(s.array);
    rhs.count = s.count;
  } else {
    rhs.count = sv.count;
    for (HighsInt k = 0; k < sv.count; k++) {
      rhs.index[k] = sv.index[k];
      rhs.array[sv.index[k]] = sv.array[sv.index[k]];
    }
  }
}

}  // namespace

struct HighsGtluBasisBackend::Impl {
  HighsLuConfig config_;
  HighsLogOptions log_options_;
  bool output_flag_ = false;
  bool log_to_console_ = true;
  HighsInt log_dev_level_ = 0;

  HighsInt num_col_ = 0;
  HighsInt num_row_ = 0;
  HighsInt num_basic_ = 0;
  const HighsInt* a_start_ = nullptr;
  const HighsInt* a_index_ = nullptr;
  const double* a_value_ = nullptr;
  HighsInt* basic_index_ = nullptr;

  double pivot_threshold_ = kDefaultPivotThreshold;
  double pivot_tolerance_ = kDefaultPivotTolerance;
  double time_limit_ = kHighsInf;
  bool force_repivot_ = true;

  HighsInt rank_deficiency_ = 0;
  std::vector<HighsInt> row_with_no_pivot_;
  std::vector<HighsInt> var_with_no_pivot_;
  RefactorInfo refactor_info_;
  HighsInt basis_matrix_num_el_ = 0;
  HighsInt invert_num_el_ = 0;
  HighsInt kernel_dim_ = 0;
  HighsInt kernel_num_el_ = 0;
  double build_synthetic_tick_ = 0.0;
  mutable HighsLuDiagnostics diag_;

  gtlu::BasisLuOptions basis_opts_;
  mutable gtlu::BasisLu basis_lu_;
  std::vector<HighsInt> basis_order_;

  // An entering-column FTRAN (packFlag) since the last update: BasisLu
  // saved its spike, which the Forrest-Tomlin update consumes
  mutable bool last_in_valid_ = false;
  // Scatter buffer of setInvert's column check (all zero between calls)
  std::vector<double> col_check_;

  // Solves of HVectors longer than the basis (see solveHVector)
  mutable gtlu::SparseVec fit_;

  mutable std::vector<gtlu::Index> col_buf_;
  mutable std::vector<gtlu::Index> row_buf_;
  mutable std::vector<gtlu::Index> basic_buf_;

  // Debug cross-check (HIGHS_GTLU_VERIFY=1): every HVector solve is
  // checked against B formed from basic_index_ and the current matrix
  int verify_ = 0;
  mutable long verify_count_ = 0;
  mutable long verify_fail_ = 0;
  mutable HighsInt updates_since_build_ = 0;
  mutable std::vector<double> verify_rhs_;
  mutable std::vector<double> verify_x_;
  mutable std::vector<double> verify_r_;
  mutable const HighsScale* solve_scale_ = nullptr;
  mutable bool dumped_ = false;
  // Writes B (MatrixMarket, column j = basic slot j, as the factor saw
  // it: matrix pointers of the INVERT) and the right-hand side.
  void dumpCase(const std::vector<double>& b, const bool transpose) const {
    const char* dir = std::getenv("HIGHS_GTLU_VERIFY_DIR");
    const std::string d = dir ? dir : ".";
    const HighsInt n = num_row_;
    const std::string mtx = d + "/gtlu_case_B.mtx";
    FILE* f = std::fopen(mtx.c_str(), "w");
    if (f == nullptr) return;
    HighsInt nnz = 0;
    for (HighsInt j = 0; j < n; j++)
      forBasisColumn(basic_index_[j], [&](HighsInt, double) { nnz++; });
    std::fprintf(f, "%%%%MatrixMarket matrix coordinate real general\n");
    std::fprintf(f, "%d %d %d\n", (int)n, (int)n, (int)nnz);
    for (HighsInt j = 0; j < n; j++)
      forBasisColumn(basic_index_[j], [&](const HighsInt r, const double v) {
        std::fprintf(f, "%d %d %.17g\n", (int)r + 1, (int)j + 1, v);
      });
    std::fclose(f);
    const std::string rhs = d + "/gtlu_case_rhs.txt";
    f = std::fopen(rhs.c_str(), "w");
    if (f == nullptr) return;
    std::fprintf(f, "%s\n", transpose ? "btran" : "ftran");
    for (HighsInt i = 0; i < n; i++)
      if (b[i] != 0.0) std::fprintf(f, "%d %.17g\n", (int)i, b[i]);
    std::fclose(f);
    std::fprintf(stderr, "gtlu_verify DUMP %s %s\n", mtx.c_str(), rhs.c_str());
  }
  double build_sum_ = 0.0;
  const HighsInt* build_a_start_ = nullptr;
  const double* build_a_value_ = nullptr;
  HighsInt build_num_col_ = 0;
  int build_kind_ = 0;  // 1 build, 2 setInvert

  double basisChecksum() const {
    double sum = 0.0;
    for (HighsInt j = 0; j < num_row_; j++) {
      const double w = 1.0 + 0.618 * static_cast<double>(j % 977);
      forBasisColumn(basic_index_[j], [&](const HighsInt r, const double v) {
        sum += w * v * (1.0 + 0.001 * static_cast<double>(r % 1009));
      });
    }
    return sum;
  }

  void verifyAfterFactor(const int kind) {
    if (!verify_) return;
    build_kind_ = kind;
    build_sum_ = basisChecksum();
    build_a_start_ = a_start_;
    build_a_value_ = a_value_;
    build_num_col_ = num_col_;
    const HighsInt n = num_row_;
    std::vector<double> b(n, 0.0);
    for (HighsInt i = 0; i < n; i++) b[i] = 1.0 + static_cast<double>(i % 7);
    for (int t = 0; t < 2; t++) {
      std::vector<double> y(b);
      if (t)
        basis_lu_.btran(std::span<double>(y.data(), n));
      else
        basis_lu_.ftran(std::span<double>(y.data(), n));
      const double res = residual(b, y, t != 0);
      if (!(res < 1e-9))
        std::fprintf(stderr,
                     "gtlu_verify POSTFACTOR kind=%d %s res=%.3e n=%d "
                     "num_col=%d\n",
                     kind, t ? "btran" : "ftran", res, (int)n, (int)num_col_);
    }
  }

  ~Impl() {
    if (verify_ && verify_count_ > 0)
      std::fprintf(stderr,
                   "gtlu_verify: %ld solves checked, %ld failed; %d fitted, "
                   "%d refused\n",
                   verify_count_, verify_fail_, (int)diag_.num_fitted_solves,
                   (int)diag_.num_refused_solves);
  }

  // Updates before BasisLu asks for an INVERT.  Forrest-Tomlin: HiGHS's
  // own simplex_update_limit, so that both backends end a file on the
  // same count; BasisLu checks each update's pivot against the FTRAN
  // determinant and ends earlier on instability or fill.  Product form:
  // gtlu_max_updates.
  HighsInt updateLimit(const bool ft) const {
    return std::max(HighsInt{1}, ft ? std::max(config_.simplex_update_limit,
                                               config_.max_updates)
                                    : config_.max_updates);
  }

  explicit Impl(const HighsLuConfig& config, const HighsLogOptions* log_options)
      : config_(config) {
    basis_opts_.replace_singular = false;
    const bool ft =
        config_.update_mode != HighsGtluUpdateMode::kProductForm;
    basis_opts_.update =
        ft ? gtlu::UpdateMethod::forrest_tomlin
           : gtlu::UpdateMethod::product_form;
    basis_opts_.update_limit = updateLimit(ft);
    basis_opts_.update_fill_limit = ft ? 5.0 : 1.0;
    basis_opts_.drop_tolerance = kHighsTiny;
    setLogOptions(log_options);
    verify_ = static_cast<int>(config_.verify);
  }

  // max_i |(B x - b)_i| / (1 + max|b| + max|B||x|) for ftran,
  // the same with B^T for btran.  x, b dense of size n.
  // With a solve scale the factor's matrix is either the scaled copy
  // or the unscaled one: the smaller residual of the two readings.
  double residual(const std::vector<double>& b, const std::vector<double>& x,
                  const bool transpose) const {
    const double r0 = residualOnce(b, x, transpose);
    if (solve_scale_ == nullptr || !(r0 > 1e-9)) return r0;
    const HighsScale* sc = solve_scale_;
    solve_scale_ = nullptr;
    const double r1 = residualOnce(b, x, transpose);
    solve_scale_ = sc;
    return std::min(r0, r1);
  }

  double residualOnce(const std::vector<double>& b,
                      const std::vector<double>& x,
                      const bool transpose) const {
    const HighsInt n = num_row_;
    double bmax = 0.0, ax = 0.0, rmax = 0.0;
    for (HighsInt i = 0; i < n; i++) bmax = std::max(bmax, std::fabs(b[i]));
    if (!transpose) {
      verify_r_.assign(n, 0.0);
      std::vector<double> absr(n, 0.0);
      for (HighsInt j = 0; j < n; j++) {
        const double xj = x[j];
        if (xj == 0.0) continue;
        forFactorColumn(basic_index_[j], [&](const HighsInt r, const double v) {
          verify_r_[r] += v * xj;
          absr[r] += std::fabs(v * xj);
        });
      }
      for (HighsInt i = 0; i < n; i++) {
        rmax = std::max(rmax, std::fabs(verify_r_[i] - b[i]));
        ax = std::max(ax, absr[i]);
      }
    } else {
      for (HighsInt j = 0; j < n; j++) {
        double s = 0.0, a = 0.0;
        forFactorColumn(basic_index_[j], [&](const HighsInt r, const double v) {
          s += v * x[r];
          a += std::fabs(v * x[r]);
        });
        rmax = std::max(rmax, std::fabs(s - b[j]));
        ax = std::max(ax, a);
      }
    }
    return rmax / (1.0 + bmax + ax);
  }

  void verifySolve(const std::vector<double>& b, const HVector& rhs,
                   const bool transpose) const {
    const HighsInt n = num_row_;
    verify_x_.assign(n, 0.0);
    if (rhs.count >= 0) {
      // the index list must name every nonzero once
      HighsInt dup = 0, bad = 0, missing = 0;
      for (HighsInt k = 0; k < rhs.count; k++) {
        const HighsInt i = rhs.index[k];
        if (i < 0 || i >= n) {
          bad++;
          continue;
        }
        if (verify_x_[i] != 0.0 || std::signbit(verify_x_[i])) dup++;
        verify_x_[i] = rhs.array[i] == 0.0 ? -0.0 : rhs.array[i];
      }
      for (HighsInt i = 0; i < n; i++) {
        if (rhs.array[i] != 0.0 && verify_x_[i] == 0.0 &&
            !std::signbit(verify_x_[i]))
          missing++;
        if (verify_x_[i] == 0.0) verify_x_[i] = 0.0;
      }
      if (dup || bad || missing) {
        verify_fail_++;
        diag_.num_verify_failures++;
        std::fprintf(stderr,
                     "gtlu_verify LIST #%ld/%ld %s dup=%d bad=%d missing=%d "
                     "count=%d n=%d\n",
                     verify_fail_, verify_count_, transpose ? "btran" : "ftran",
                     (int)dup, (int)bad, (int)missing, (int)rhs.count, (int)n);
      }
    } else {
      for (HighsInt i = 0; i < n; i++) verify_x_[i] = rhs.array[i];
    }
    verify_count_++;
    diag_.num_verified_solves++;
    const double res = residual(b, verify_x_, transpose);
    if (!(res > 1e-9)) return;
    verify_fail_++;
    diag_.num_verify_failures++;
    // Fresh factor of the same basis: tells a wrong factor/update state
    // (fresh solve fine) from a gtlu factor/solve error (fresh bad too)
    gtlu::BasisLu fresh(basis_opts_);
    double fres = -1.0;
    double dense_res = -1.0;
    auto fr = fresh.factor(matrixView(), basicView());
    if (fr) {
      std::vector<double> y(b);
      if (transpose)
        fresh.btran(std::span<double>(y.data(), n));
      else
        fresh.ftran(std::span<double>(y.data(), n));
      fres = residual(b, y, transpose);
    }
    if (verify_fail_ < 200) {
      std::vector<double> y(b);
      if (transpose)
        basis_lu_.btran(std::span<double>(y.data(), n));
      else
        basis_lu_.ftran(std::span<double>(y.data(), n));
      dense_res = residual(b, y, transpose);
    }
    if (res > 1e-3 && fres >= 0.0 && fres < 1e-12 && verify_ >= 2 && !dumped_) {
      dumped_ = true;
      dumpCase(b, transpose);
    }
    HighsInt nb = 0;
    for (HighsInt i = 0; i < n; i++) nb += b[i] != 0.0;
    HighsInt same = 0;
    if (static_cast<HighsInt>(basis_order_.size()) == n)
      for (HighsInt i = 0; i < n; i++)
        same += basis_order_[i] == basic_index_[i];
    if (verify_fail_ <= 200 || verify_fail_ % 1000 == 0)
      std::fprintf(
          stderr,
          "gtlu_verify FAIL #%ld/%ld %s res=%.3e dense=%.3e "
          "fresh=%.3e nnz(b)=%d count=%d n=%d upd=%d "
          "slots_as_built=%d factored=%d kind=%d sum_changed=%d "
          "ptr_changed=%d ncol_changed=%d\n",
          verify_fail_, verify_count_, transpose ? "btran" : "ftran", res,
          dense_res, fres, (int)nb, (int)rhs.count, (int)n,
          (int)updates_since_build_, (int)same, (int)basis_lu_.factored(),
          build_kind_, (int)(basisChecksum() != build_sum_),
          (int)(build_a_start_ != a_start_ || build_a_value_ != a_value_),
          (int)(build_num_col_ != num_col_));
  }

  void setLogOptions(const HighsLogOptions* log_options) {
    if (log_options == nullptr) {
      log_options_ = HighsLogOptions();
      log_options_.output_flag = &output_flag_;
      log_options_.log_to_console = &log_to_console_;
      log_options_.log_dev_level = &log_dev_level_;
      return;
    }
    output_flag_ = log_options->output_flag ? *log_options->output_flag : false;
    log_to_console_ =
        log_options->log_to_console ? *log_options->log_to_console : true;
    log_dev_level_ = log_options->log_dev_level ? *log_options->log_dev_level : 0;
    log_options_ = *log_options;
    log_options_.output_flag = &output_flag_;
    log_options_.log_to_console = &log_to_console_;
    log_options_.log_dev_level = &log_dev_level_;
  }

  void logError(const char* fmt, const std::string& msg) const {
    highsLogUser(log_options_, HighsLogType::kError, fmt, msg.c_str());
    if (verify_) {
      std::fprintf(stderr, "gtlu_verify ERROR: ");
      std::fprintf(stderr, fmt, msg.c_str());
      std::fprintf(stderr, "\n");
    }
  }

  bool isRowAvailableForRepair(const HighsInt r) const {
    if (std::find(row_with_no_pivot_.begin(), row_with_no_pivot_.end(), r) !=
        row_with_no_pivot_.end()) {
      return false;
    }
    for (HighsInt j = 0; j < num_row_; j++) {
      if (basic_index_[j] == num_col_ + r) return false;
    }
    return true;
  }

  bool replaceWithLogical(const HighsInt col, const HighsInt row) {
    if (col < 0 || col >= num_row_ || row < 0 || row >= num_row_ ||
        !isRowAvailableForRepair(row)) {
      return false;
    }
    const HighsInt old_var = basic_index_[col];
    basic_index_[col] = num_col_ + row;
    if (col != row) std::swap(basic_index_[col], basic_index_[row]);
    row_with_no_pivot_.push_back(row);
    var_with_no_pivot_.push_back(old_var);
    rank_deficiency_ = static_cast<HighsInt>(row_with_no_pivot_.size());
    return true;
  }

  // Column `var` of [A | I], explicit zeros dropped (as BasisLu::gather).
  template <typename F>
  void forBasisColumn(const HighsInt var, F&& f) const {
    if (var >= num_col_) {
      f(var - num_col_, 1.0);
      return;
    }
    for (HighsInt k = a_start_[var]; k < a_start_[var + 1]; k++)
      if (a_value_[k] != 0.0) f(a_index_[k], a_value_[k]);
  }

  // Column `var` of the factor's [A | I]: scaled when the matrix has
  // been unscaled in place since the INVERT (HSimplexNla::scale_).
  template <typename F>
  void forFactorColumn(const HighsInt var, F&& f) const {
    const HighsScale* sc = solve_scale_;
    if (sc == nullptr || var >= num_col_) {
      forBasisColumn(var, f);
      return;
    }
    const double cs = sc->col[var];
    forBasisColumn(var, [&](const HighsInt r, const double v) {
      f(r, v * cs * sc->row[r]);
    });
  }

  // Starts a new INVERT: the basis entry count.
  void resetBasisColumns() {
    const HighsInt n = num_row_;
    HighsInt num_el = 0;
    for (HighsInt j = 0; j < n; j++) {
      const HighsInt var = basic_index_[j];
      num_el += var >= num_col_ ? 1 : a_start_[var + 1] - a_start_[var];
    }
    basis_matrix_num_el_ = num_el;
  }

  gtlu::CscView matrixView() const {
    const size_t nnz = static_cast<size_t>(a_start_[num_col_]);
    return gtlu::CscView{
        num_row_,
        num_col_,
        asGtluIndices(a_start_, static_cast<size_t>(num_col_) + 1, col_buf_),
        asGtluIndices(a_index_, nnz, row_buf_),
        std::span<const double>(a_value_, nnz),
    };
  }

  std::span<const gtlu::Index> basicView() const {
    return asGtluIndices(basic_index_, static_cast<size_t>(num_row_),
                         basic_buf_);
  }

  void updateFactorStats() {
    const gtlu::BasisLuStats& st = basis_lu_.stats();
    invert_num_el_ = static_cast<HighsInt>(basis_lu_.l_nnz() +
                                           basis_lu_.u_nnz() +
                                           basis_lu_.update_nnz() + num_row_);
    kernel_dim_ = num_row_ - rank_deficiency_;
    kernel_num_el_ = basis_matrix_num_el_;
    diag_.fill_nnz = invert_num_el_;
    diag_.last_growth = st.growth;
    if (st.growth >= 0.0) diag_.max_growth = std::max(diag_.max_growth, st.growth);
    diag_.last_pivot_ratio = st.pivot_ratio;
    // HEkk reinverts once the solve ticks since the INVERT reach the
    // build tick.  gtlu's work units are roughly time-proportional for
    // both; the scale (default 8, gtlu_reinvert_tick_scale) lets that
    // many times the factor work go into solves, measured fastest on
    // the UC, SDDP-phase and distribution LPs (4 and 6 reinvert too
    // often, 12 lets the update file slow the solves).
    build_synthetic_tick_ =
        config_.reinvert_tick_scale * static_cast<double>(st.factor_work);
  }

  HighsInt build() {
    row_with_no_pivot_.clear();
    var_with_no_pivot_.clear();
    rank_deficiency_ = 0;
    refactor_info_.clear();

    const HighsInt n = num_row_;
    if (n <= 0) {
      basis_order_.clear();
      return 0;
    }
    if (num_basic_ < n) {
      logError("gtlu_basis: incomplete basis (%s)",
               std::to_string(num_basic_) + " basic variables for " +
                   std::to_string(num_row_) + " rows");
      return -1;
    }
    for (HighsInt j = n; j < num_basic_; j++) {
      if (basic_index_[j] < num_col_) {
        logError("gtlu_basis: excess basic entry is not logical", "");
        return -1;
      }
    }

    last_in_valid_ = false;
    // A fresh Markowitz + BTF factor runs the cheap triangular phase
    // first; BasisLu::refactor force-eliminates the whole basis in the
    // old pivot order, which is slower on simplex bases (mostly
    // triangular) and keeps the fill of the update moves.
    bool use_refactor =
        config_.reuse_pivots && !force_repivot_ && basis_lu_.factored();
    for (;;) {
      resetBasisColumns();
      // BasisLu gathers B from [A | I] itself: no copy of B here
      const gtlu::CscView a_view = matrixView();
      const std::span<const gtlu::Index> basic = basicView();
      const auto t0 = Clock::now();
      auto res = use_refactor ? basis_lu_.refactor(a_view, basic)
                              : basis_lu_.factor(a_view, basic);
      const double dt = elapsedSeconds(t0);
      if (use_refactor) {
        diag_.refactor_seconds += dt;
        diag_.num_refactorizations++;
      } else {
        diag_.factor_seconds += dt;
        diag_.num_factorizations++;
      }
      force_repivot_ = false;
      if (res) {
        updateFactorStats();
        basis_order_.assign(basic_index_, basic_index_ + n);
        updates_since_build_ = 0;
        verifyAfterFactor(1);
        if (verify_ && rank_deficiency_ > 0)
          std::fprintf(stderr, "gtlu_verify NOTE build rank_deficiency=%d\n",
                       (int)rank_deficiency_);
        if (rank_deficiency_ == 0) {
          refactor_info_.use = true;
          refactor_info_.build_synthetic_tick = build_synthetic_tick_;
        }
        return rank_deficiency_;
      }

      const gtlu::Error err = res.error();
      if (err.status == gtlu::Status::singular &&
          !basis_lu_.deficient_slots().empty()) {
        const auto slots = basis_lu_.deficient_slots();
        const auto rows = basis_lu_.deficient_rows();
        bool ok = true;
        for (size_t t = 0; t < slots.size(); t++) {
          if (!replaceWithLogical(slots[t], rows[t])) {
            logError("gtlu_basis: cannot repair singular slot %s",
                     std::to_string(slots[t]));
            ok = false;
            break;
          }
        }
        if (ok) {
          diag_.num_repivots++;
          use_refactor = false;
          continue;
        }
        return kBuildKernelReturnTimeout;
      }
      logError("gtlu_basis factor failed: %s", err.message);
      return kBuildKernelReturnTimeout;
    }
  }

  // rhs's storage is exactly of the basis dimension (adoptable)
  bool fitsBasis(const HVector& rhs) const {
    const size_t n = static_cast<size_t>(num_row_);
    return rhs.array.size() == n && rhs.index.size() >= n;
  }

  // Copies the first num_row entries of rhs into fit_ (of size num_row).
  // False when rhs has a nonzero at or past num_row (not a vector of
  // this basis): nothing is copied.
  bool loadFitted(const HVector& rhs) const {
    const HighsInt n = num_row_;
    if (fit_.size != n) fit_.resize(n);
    fit_.clear();
    const HighsInt len = static_cast<HighsInt>(rhs.array.size());
    if (rhs.count >= 0) {
      for (HighsInt k = 0; k < rhs.count; k++) {
        const HighsInt i = rhs.index[k];
        if (i < 0 || i >= len) return false;
        const double v = rhs.array[i];
        if (v == 0.0) continue;
        if (i >= n) {
          fit_.clear();
          return false;
        }
        if (fit_.array[i] == 0.0) fit_.push(i, v);
      }
    } else {
      for (HighsInt i = n; i < len; i++)
        if (rhs.array[i] != 0.0) return false;
      for (HighsInt i = 0; i < std::min(n, len); i++)
        fit_.array[i] = rhs.array[i];
      fit_.count = -1;
    }
    return true;
  }

  // Writes fit_ back into rhs, whose storage and size stay.
  void storeFitted(HVector& rhs) const {
    const HighsInt n = num_row_;
    if (rhs.count >= 0) {
      for (HighsInt k = 0; k < rhs.count; k++) rhs.array[rhs.index[k]] = 0.0;
    } else {
      for (HighsInt i = 0; i < n; i++) rhs.array[i] = 0.0;
    }
    if (fit_.count < 0) fit_.rebuild_index();
    if (static_cast<HighsInt>(rhs.index.size()) < fit_.count)
      rhs.index.resize(fit_.count);
    for (HighsInt k = 0; k < fit_.count; k++) {
      const HighsInt i = fit_.index[k];
      rhs.array[i] = fit_.array[i];
      rhs.index[k] = i;
    }
    rhs.count = fit_.count;
    fit_.clear();
  }

  void solveFitted(HVector& rhs, const bool transpose, const bool entering,
                   const gtlu::SolveHint hint) const {
    diag_.num_fitted_solves++;
    if (!loadFitted(rhs)) {
      // a nonzero past the basis dimension: no solve of this basis
      // exists; never hand back the input as a result silently
      logError("gtlu_basis: %s right-hand side longer than the basis",
               transpose ? "BTRAN" : "FTRAN");
      diag_.num_refused_solves++;
      rhs.clear();
      return;
    }
    if (transpose) {
      basis_lu_.btran(fit_, hint);
    } else {
      basis_lu_.ftran(fit_, /*save_spike=*/entering, hint);
    }
    storeFitted(rhs);
  }

  void solveHVector(HVector& rhs, const bool transpose,
                    const double expected_density = -1.0) const {
    const HighsInt n = num_row_;
    if (n <= 0) {
      rhs.count = 0;
      return;
    }
    if (!basis_lu_.factored()) {
      logError("gtlu_basis: solve called before a successful factorization", "");
      return;
    }
    const auto t0 = Clock::now();
    // Only the entering column's FTRAN feeds the next update: HEkk marks
    // it with packFlag (as HFactor, whose FT update reads the packed
    // partial FTRAN).  The dual simplex runs the BFRT and DSE FTRANs
    // after col_aq, so saving on every FTRAN would hand update() the DSE
    // spike (a wrong Forrest-Tomlin row eta, refused as unstable) and
    // record row_ep as the new basic column for getInvert().
    const bool entering = !transpose && rhs.packFlag;
    if (entering) last_in_valid_ = true;
    if (verify_) {
      verify_rhs_.assign(n, 0.0);
      if (rhs.count >= 0) {
        for (HighsInt k = 0; k < rhs.count; k++)
          verify_rhs_[rhs.index[k]] = rhs.array[rhs.index[k]];
        HighsInt dirty = 0;
        for (HighsInt i = 0; i < n; i++)
          if (rhs.array[i] != 0.0 && verify_rhs_[i] == 0.0) dirty++;
        if (dirty)
          std::fprintf(stderr,
                       "gtlu_verify DIRTY %s input: %d unlisted nonzeros, "
                       "count=%d\n",
                       transpose ? "btran" : "ftran", (int)dirty,
                       (int)rhs.count);
        if (static_cast<HighsInt>(rhs.array.size()) != n ||
            static_cast<HighsInt>(rhs.index.size()) < n)
          std::fprintf(stderr, "gtlu_verify SIZE %s array=%zu index=%zu n=%d\n",
                       transpose ? "btran" : "ftran", rhs.array.size(),
                       rhs.index.size(), (int)n);
      } else {
        for (HighsInt i = 0; i < n; i++) verify_rhs_[i] = rhs.array[i];
      }
    }
    // HEkk solves several kinds of right-hand side (row_ep, col_aq,
    // row_DSE, col_BFRT) of very different densities; one running
    // average inside BasisLu mixes the sparse entering-column FTRANs
    // with the dense DSE ones (gtlu_density_mode)
    gtlu::SolveHint hint;
    if (config_.density_mode == 1) {
      hint.expected_density = expected_density;
    } else if (config_.density_mode == 2) {
      hint.stream = transpose ? 1 : (entering ? 2 : 3);
    }
    // An HVector may be longer than the basis: HiGHS keeps its work
    // vectors at the old length after rows (cuts) are deleted, and
    // HFactor solves the first num_row entries.  Moving such storage
    // into a SparseVec makes a vector longer than BasisLu's m; solve a
    // copy of length num_row instead.
    bool solved = false;
    if (fitsBasis(rhs)) {
      gtlu::SparseVec sv;
      adoptHVector(rhs, sv);
      if (transpose) {
        basis_lu_.btran(sv, hint);
      } else {
        basis_lu_.ftran(sv, /*save_spike=*/entering, hint);
      }
      solved = basis_lu_.last_solve_ok();
      // refused (size): sv is unchanged, so rhs gets its input back
      releaseHVector(sv, rhs);
    }
    if (!solved) solveFitted(rhs, transpose, entering, hint);
    // BasisLu lists exactly the entries above its drop tolerance
    // (kHighsTiny): HVector::tight() would find nothing to drop
    if (rhs.count < 0) rhs.tight();
    // PRICE walks the rows of a BTRAN result in the order of its list: a
    // dense one is listed in row order, as HFactor leaves it, since in
    // gtlu's elimination order each row is a cache miss
    if (transpose) rhs.reIndex();
    rhs.pack();
    if (verify_) {
      const std::vector<double> b = verify_rhs_;
      verifySolve(b, rhs, transpose);
    }
    const auto& st = basis_lu_.stats();
    rhs.synthetic_tick += static_cast<double>(st.last_solve_work);
    const double dt = elapsedSeconds(t0);
    if (transpose) {
      diag_.btran_seconds += dt;
    } else {
      diag_.ftran_seconds += dt;
    }
  }

  void solveDense(const bool transpose, std::vector<double>& rhs) {
    if (!basis_lu_.factored() ||
        rhs.size() < static_cast<size_t>(num_row_)) {
      logError("gtlu_basis: dense solve called before factorization", "");
      return;
    }
    const auto t0 = Clock::now();
    const std::span<double> x(rhs.data(), static_cast<size_t>(num_row_));
    if (transpose) {
      basis_lu_.btran(x);
      diag_.btran_seconds += elapsedSeconds(t0);
    } else {
      basis_lu_.ftran(x);
      diag_.ftran_seconds += elapsedSeconds(t0);
    }
    for (double& v : x)
      if (std::fabs(v) < kHighsTiny) v = 0.0;
  }

  void update(HVector* aq, HighsInt* iRow, HighsInt* hint) {
    refactor_info_.clear();
    *hint = kRebuildReasonNo;
    const auto t0 = Clock::now();
    const HighsInt p = *iRow;
    if (p < 0 || p >= num_row_ || !basis_lu_.factored()) {
      *hint = kRebuildReasonPossiblySingularBasis;
      return;
    }
    if (config_.update_mode == HighsGtluUpdateMode::kRefactor ||
        aq->next != nullptr) {
      *hint = kRebuildReasonUpdateLimitReached;
      return;
    }
    const double pivot = aq->array[p];
    if (!std::isfinite(pivot) || std::fabs(pivot) < pivot_tolerance_) {
      *hint = kRebuildReasonPossiblySingularBasis;
      return;
    }
    if (aq->count >= 0) {
      for (HighsInt k = 0; k < aq->count; k++) {
        if (!std::isfinite(aq->array[aq->index[k]])) {
          *hint = kRebuildReasonPossiblySingularBasis;
          return;
        }
      }
    } else {
      for (HighsInt i = 0; i < num_row_; i++) {
        if (!std::isfinite(aq->array[i])) {
          *hint = kRebuildReasonPossiblySingularBasis;
          return;
        }
      }
    }

    gtlu::UpdateStatus st = gtlu::UpdateStatus::invalid;
    if (fitsBasis(*aq)) {
      gtlu::SparseVec sv;
      adoptHVector(*aq, sv);
      st = basis_lu_.update(sv, p);
      releaseHVector(sv, *aq);
    } else if (loadFitted(*aq)) {
      // aq longer than the basis (see solveHVector): update from a copy
      diag_.num_fitted_solves++;
      st = basis_lu_.update(fit_, p);
      fit_.clear();
    }

    switch (st) {
      case gtlu::UpdateStatus::ok:
      case gtlu::UpdateStatus::refactor_needed:
        diag_.num_updates++;
        updates_since_build_++;
        // No entering-column FTRAN since the last update: the spike
        // BasisLu used is not this column's, so rebuild from
        // basic_index_ instead.
        if (!last_in_valid_ || st == gtlu::UpdateStatus::refactor_needed)
          *hint = kRebuildReasonUpdateLimitReached;
        break;
      case gtlu::UpdateStatus::unstable:
        diag_.num_repivots++;
        *hint = kRebuildReasonPossiblySingularBasis;
        break;
      case gtlu::UpdateStatus::invalid:
        *hint = kRebuildReasonPossiblySingularBasis;
        break;
    }
    last_in_valid_ = false;
    diag_.update_seconds += elapsedSeconds(t0);
  }

  // Forrest-Tomlin update from the pivot alone: the spike saved by the
  // entering FTRAN, times entering_scale, is the entering column
  void updateScaled(HVector* aq, HighsInt* iRow, HighsInt* hint,
                    const double entering_scale) {
    refactor_info_.clear();
    *hint = kRebuildReasonNo;
    const auto t0 = Clock::now();
    const HighsInt p = *iRow;
    if (p < 0 || p >= num_row_ || !basis_lu_.factored()) {
      *hint = kRebuildReasonPossiblySingularBasis;
      return;
    }
    if (config_.update_mode == HighsGtluUpdateMode::kRefactor ||
        config_.update_mode == HighsGtluUpdateMode::kProductForm ||
        aq->next != nullptr || !last_in_valid_) {
      *hint = kRebuildReasonUpdateLimitReached;
      last_in_valid_ = false;
      return;
    }
    const double pivot = aq->array[p];
    if (!std::isfinite(pivot) || std::fabs(pivot) < pivot_tolerance_ ||
        !std::isfinite(entering_scale) || entering_scale == 0.0) {
      *hint = kRebuildReasonPossiblySingularBasis;
      last_in_valid_ = false;
      return;
    }
    const gtlu::UpdateStatus st = basis_lu_.update(p, pivot, entering_scale);
    switch (st) {
      case gtlu::UpdateStatus::ok:
      case gtlu::UpdateStatus::refactor_needed:
        diag_.num_updates++;
        updates_since_build_++;
        if (st == gtlu::UpdateStatus::refactor_needed)
          *hint = kRebuildReasonUpdateLimitReached;
        break;
      case gtlu::UpdateStatus::unstable:
        diag_.num_repivots++;
        *hint = kRebuildReasonPossiblySingularBasis;
        break;
      case gtlu::UpdateStatus::invalid:
        *hint = kRebuildReasonPossiblySingularBasis;
        break;
    }
    last_in_valid_ = false;
    diag_.update_seconds += elapsedSeconds(t0);
  }

  HighsInt solveOriginal(const bool transpose, double* x) {
    const HighsInt n = num_row_;
    if (n <= 0) return 0;
    if (!basis_lu_.factored()) return -1;
    std::vector<double> work(x, x + n);
    const std::span<double> w(work.data(), static_cast<size_t>(n));
    if (transpose) {
      for (HighsInt i = 0; i < n; i++) {
        const HighsInt v = basic_index_[i];
        if (v < 0 || v >= n) return -1;
        work[i] = x[v];
      }
      basis_lu_.btran(w);
      for (HighsInt i = 0; i < n; i++) x[i] = work[i];
    } else {
      basis_lu_.ftran(w);
      for (HighsInt i = 0; i < n; i++) {
        const HighsInt v = basic_index_[i];
        if (v < 0 || v >= n) return -1;
        x[v] = work[i];
      }
    }
    return 0;
  }

  double condest() {
    const HighsInt n = num_row_;
    if (n <= 0 || rank_deficiency_ > 0 || !basis_lu_.factored()) return -1.0;
    double norm_a = 0.0;
    for (HighsInt j = 0; j < n; j++) {
      const HighsInt v = basic_index_[j];
      double s = 0.0;
      if (v >= num_col_) {
        s = 1.0;
      } else {
        for (HighsInt k = a_start_[v]; k < a_start_[v + 1]; k++)
          s += std::fabs(a_value_[k]);
      }
      norm_a = std::max(norm_a, s);
    }

    auto norm1 = [](const std::vector<double>& v) {
      double s = 0.0;
      for (const double x : v) s += std::fabs(x);
      return s;
    };
    auto sign_of = [](const double x) { return x < 0.0 ? -1.0 : 1.0; };
    auto ftran = [&](std::vector<double>& v) {
      basis_lu_.ftran(std::span<double>(v.data(), v.size()));
    };
    auto btran = [&](std::vector<double>& v) {
      basis_lu_.btran(std::span<double>(v.data(), v.size()));
    };

    std::vector<double> x(n, 1.0 / static_cast<double>(n));
    std::vector<double> xi(n, 0.0), z(n, 0.0);
    ftran(x);
    double est = norm1(x);
    for (HighsInt i = 0; i < n; i++) xi[i] = z[i] = sign_of(x[i]);
    if (n == 1) return norm_a * est;
    btran(z);
    HighsInt j = 0;
    for (HighsInt i = 1; i < n; i++)
      if (std::fabs(z[i]) > std::fabs(z[j])) j = i;
    for (int k = 2; k <= 5; k++) {
      std::fill(x.begin(), x.end(), 0.0);
      x[j] = 1.0;
      ftran(x);
      const double e = norm1(x);
      bool same_signs = true;
      for (HighsInt i = 0; i < n; i++)
        same_signs = same_signs && sign_of(x[i]) == xi[i];
      if (same_signs || !(e > est)) {
        est = std::max(est, e);
        break;
      }
      est = e;
      for (HighsInt i = 0; i < n; i++) xi[i] = z[i] = sign_of(x[i]);
      btran(z);
      const HighsInt jlast = j;
      j = 0;
      for (HighsInt i = 1; i < n; i++)
        if (std::fabs(z[i]) > std::fabs(z[j])) j = i;
      if (std::fabs(z[jlast]) == std::fabs(z[j])) break;
    }
    for (HighsInt i = 0; i < n; i++) {
      const double sgn = (i % 2 == 0) ? 1.0 : -1.0;
      x[i] = sgn * (1.0 + static_cast<double>(i) /
                               static_cast<double>(std::max(n - 1, HighsInt{1})));
    }
    ftran(x);
    est = std::max(est, 2.0 * norm1(x) / (3.0 * static_cast<double>(n)));
    diag_.last_condest = norm_a * est;
    return diag_.last_condest;
  }

  // The saved INVERT is B_k itself: slot j holds the [A | I] column of
  // the variable HEkk has basic in row j.  A Forrest-Tomlin update
  // replaces slot p by the entering column and HEkk puts the entering
  // variable in basicIndex_[p], so basic_index_ (never the order of the
  // last build, which still lists the leaving variables) names B_k.
  InvertibleRepresentation getInvert() const {
    InvertibleRepresentation inv;
    const HighsInt n = num_row_;
    inv.u_start.assign(std::max(n, HighsInt{0}) + 1, 0);
    inv.pf_start.push_back(0);
    if (n <= 0 || basic_index_ == nullptr) return inv;
    inv.u_pivot_index.assign(basic_index_, basic_index_ + n);
    inv.u_pivot_lookup.assign(num_col_ + num_row_, -1);
    for (HighsInt j = 0; j < n; j++) {
      const HighsInt var = basic_index_[j];
      if (var < 0 || var >= num_col_ + num_row_) {
        // Not a basis of this LP: an empty INVERT that setInvert refuses
        inv.u_pivot_index.clear();
        inv.u_index.clear();
        inv.u_value.clear();
        return inv;
      }
      inv.u_pivot_lookup[var] = j;
      forBasisColumn(var, [&](const HighsInt r, const double v) {
        inv.u_index.push_back(r);
        inv.u_value.push_back(v);
      });
      inv.u_start[j + 1] = static_cast<HighsInt>(inv.u_index.size());
    }
    return inv;
  }

  // Is `invert` B for HEkk's restored basis (basic_index_) and the
  // current matrix?  O(nnz(B)): the factorization dominates.
  bool invertMatchesBasis(const InvertibleRepresentation& invert) {
    const HighsInt n = num_row_;
    if (static_cast<HighsInt>(invert.u_pivot_index.size()) != n ||
        static_cast<HighsInt>(invert.u_start.size()) != n + 1 ||
        invert.u_index.size() != invert.u_value.size() ||
        invert.u_start[0] != 0 ||
        static_cast<size_t>(invert.u_start[n]) != invert.u_index.size()) {
      return false;
    }
    col_check_.assign(n, 0.0);
    bool ok = true;
    for (HighsInt j = 0; j < n && ok; j++) {
      const HighsInt var = basic_index_[j];
      if (invert.u_pivot_index[j] != var || var < 0 ||
          var >= num_col_ + num_row_) {
        ok = false;
        break;
      }
      const HighsInt s0 = invert.u_start[j];
      const HighsInt s1 = invert.u_start[j + 1];
      if (s1 < s0) {
        ok = false;
        break;
      }
      for (HighsInt k = s0; k < s1; k++) {
        const HighsInt r = invert.u_index[k];
        if (r < 0 || r >= n || col_check_[r] != 0.0 ||
            invert.u_value[k] == 0.0) {
          ok = false;
          break;
        }
        col_check_[r] = invert.u_value[k];
      }
      HighsInt count = 0;
      if (ok) {
        forBasisColumn(var, [&](const HighsInt r, const double v) {
          count++;
          if (r < 0 || r >= n || col_check_[r] != v) ok = false;
        });
        if (count != s1 - s0) ok = false;
      }
      for (HighsInt k = s0; k < s1; k++) {
        const HighsInt r = invert.u_index[k];
        if (r >= 0 && r < n) col_check_[r] = 0.0;
      }
    }
    return ok;
  }

  // Restores the factor of HEkk's restored basis.  HEkk::getIterate has
  // already put the saved basis in basic_index_: never write it here (a
  // basicIndex_ that disagrees with nonbasicFlag_ corrupts HEkk's
  // partitioned row matrix).  False: no factor, HEkk refactors.
  bool setInvert(const InvertibleRepresentation& invert) {
    const HighsInt n = num_row_;
    if (n <= 0) return true;
    last_in_valid_ = false;
    refactor_info_.clear();
    if (basic_index_ == nullptr || num_basic_ < n || a_start_ == nullptr ||
        !invertMatchesBasis(invert)) {
      basis_lu_ = gtlu::BasisLu(basis_opts_);
      force_repivot_ = true;
      return false;
    }
    resetBasisColumns();
    const auto t0 = Clock::now();
    auto res = basis_lu_.factor(matrixView(), basicView());
    diag_.factor_seconds += elapsedSeconds(t0);
    diag_.num_factorizations++;
    if (!res) {
      // Singular B: HEkk's own INVERT repairs it and fixes nonbasicFlag_
      basis_lu_ = gtlu::BasisLu(basis_opts_);
      force_repivot_ = true;
      return false;
    }
    basis_order_.assign(basic_index_, basic_index_ + n);
    updates_since_build_ = 0;
    verifyAfterFactor(2);
    row_with_no_pivot_.clear();
    var_with_no_pivot_.clear();
    rank_deficiency_ = 0;
    force_repivot_ = false;
    updateFactorStats();
    refactor_info_.use = true;
    refactor_info_.build_synthetic_tick = build_synthetic_tick_;
    return true;
  }
};

HighsGtluBasisBackend::HighsGtluBasisBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options)
    : impl_(new Impl(config, log_options)) {}

HighsGtluBasisBackend::~HighsGtluBasisBackend() = default;

void HighsGtluBasisBackend::setup(
    const HighsInt num_col, const HighsInt num_row, const HighsInt num_basic,
    const HighsInt* a_start, const HighsInt* a_index, const double* a_value,
    HighsInt* basic_index, const double pivot_threshold,
    const double pivot_tolerance, const HighsLogOptions* log_options,
    const bool, const HighsInt) {
  impl_->num_col_ = num_col;
  impl_->num_row_ = num_row;
  impl_->num_basic_ = num_basic;
  impl_->a_start_ = a_start;
  impl_->a_index_ = a_index;
  impl_->a_value_ = a_value;
  impl_->basic_index_ = basic_index;
  impl_->pivot_threshold_ =
      std::max(kMinPivotThreshold, std::min(pivot_threshold, kMaxPivotThreshold));
  impl_->pivot_tolerance_ =
      std::max(kMinPivotTolerance, std::min(pivot_tolerance, kMaxPivotTolerance));
  impl_->basis_opts_.pivot_threshold =
      std::min(impl_->config_.threshold_u, impl_->pivot_threshold_);
  impl_->basis_opts_.pivot_tolerance = impl_->pivot_tolerance_;
  const bool ft =
      impl_->config_.update_mode != HighsGtluUpdateMode::kProductForm;
  impl_->basis_opts_.update =
      ft ? gtlu::UpdateMethod::forrest_tomlin
         : gtlu::UpdateMethod::product_form;
  impl_->basis_opts_.update_limit = impl_->updateLimit(ft);
  impl_->basis_opts_.update_fill_limit = ft ? 5.0 : 1.0;
  impl_->setLogOptions(log_options);
  impl_->basis_lu_ = gtlu::BasisLu(impl_->basis_opts_);
  impl_->basis_order_.clear();
  impl_->last_in_valid_ = false;
  impl_->diag_ = HighsLuDiagnostics();
  impl_->force_repivot_ = true;
  impl_->rank_deficiency_ = 0;
  impl_->row_with_no_pivot_.clear();
  impl_->var_with_no_pivot_.clear();
  impl_->refactor_info_.clear();
}

void HighsGtluBasisBackend::setupMatrix(const HighsInt* a_start,
                                        const HighsInt* a_index,
                                        const double* a_value) {
  impl_->a_start_ = a_start;
  impl_->a_index_ = a_index;
  impl_->a_value_ = a_value;
}

void HighsGtluBasisBackend::setBasicIndex(HighsInt* basic_index) {
  impl_->basic_index_ = basic_index;
}

HighsInt HighsGtluBasisBackend::build(HighsTimerClock*) {
  return impl_->build();
}

void HighsGtluBasisBackend::ftran(HVector& rhs, const double expected_density,
                                  HighsTimerClock*) const {
  impl_->solveHVector(rhs, /*transpose=*/false, expected_density);
}

void HighsGtluBasisBackend::btran(HVector& rhs, const double expected_density,
                                  HighsTimerClock*) const {
  impl_->solveHVector(rhs, /*transpose=*/true, expected_density);
}

void HighsGtluBasisBackend::ftran(std::vector<double>& rhs) {
  impl_->solveDense(/*transpose=*/false, rhs);
}

void HighsGtluBasisBackend::btran(std::vector<double>& rhs) {
  impl_->solveDense(/*transpose=*/true, rhs);
}

void HighsGtluBasisBackend::update(HVector* aq, HVector* ep, HighsInt* iRow,
                                   HighsInt* hint) {
  (void)ep;
  impl_->update(aq, iRow, hint);
}

void HighsGtluBasisBackend::updateScaled(HVector* aq, HVector* ep,
                                         HighsInt* iRow, HighsInt* hint,
                                         const double entering_scale) {
  (void)ep;
  impl_->updateScaled(aq, iRow, hint, entering_scale);
}

HighsInt HighsGtluBasisBackend::solveOriginal(const bool transpose, double* x) {
  return impl_->solveOriginal(transpose, x);
}

double HighsGtluBasisBackend::condest() { return impl_->condest(); }

bool HighsGtluBasisBackend::setPivotThreshold(
    const double new_pivot_threshold) {
  if (new_pivot_threshold < kMinPivotThreshold ||
      new_pivot_threshold > kMaxPivotThreshold) {
    return false;
  }
  impl_->pivot_threshold_ = new_pivot_threshold;
  impl_->basis_opts_.pivot_threshold =
      std::min(impl_->config_.threshold_u, new_pivot_threshold);
  impl_->force_repivot_ = true;
  return true;
}

void HighsGtluBasisBackend::setTimeLimit(const double time_limit) {
  impl_->time_limit_ = time_limit < 0 ? kHighsInf : time_limit;
}

void HighsGtluBasisBackend::addCols(const HighsInt num_new_col) {
  impl_->num_col_ += num_new_col;
}

void HighsGtluBasisBackend::deleteNonbasicCols(const HighsInt num_deleted_col) {
  impl_->num_col_ -= num_deleted_col;
}

void HighsGtluBasisBackend::addRows(const HighsSparseMatrix* ar_matrix) {
  impl_->num_row_ = ar_matrix->num_row_;
  impl_->num_basic_ = impl_->num_row_;
  impl_->a_start_ = ar_matrix->start_.data();
  impl_->a_index_ = ar_matrix->index_.data();
  impl_->a_value_ = ar_matrix->value_.data();
  impl_->basis_lu_ = gtlu::BasisLu(impl_->basis_opts_);
  impl_->basis_order_.clear();
  impl_->last_in_valid_ = false;
  impl_->force_repivot_ = true;
}

InvertibleRepresentation HighsGtluBasisBackend::getInvert() const {
  return impl_->getInvert();
}

bool HighsGtluBasisBackend::setInvert(const InvertibleRepresentation& invert) {
  return impl_->setInvert(invert);
}

HighsInt HighsGtluBasisBackend::rankDeficiency() const {
  return impl_->rank_deficiency_;
}

const std::vector<HighsInt>& HighsGtluBasisBackend::rowWithNoPivot() const {
  return impl_->row_with_no_pivot_;
}

const std::vector<HighsInt>& HighsGtluBasisBackend::varWithNoPivot() const {
  return impl_->var_with_no_pivot_;
}

double HighsGtluBasisBackend::buildSyntheticTick() const {
  return impl_->build_synthetic_tick_;
}

RefactorInfo& HighsGtluBasisBackend::refactorInfo() {
  return impl_->refactor_info_;
}

const RefactorInfo& HighsGtluBasisBackend::refactorInfo() const {
  return impl_->refactor_info_;
}

HighsInt HighsGtluBasisBackend::numRow() const { return impl_->num_row_; }

HighsInt HighsGtluBasisBackend::invertNumEl() const {
  return impl_->invert_num_el_;
}

HighsInt HighsGtluBasisBackend::basisMatrixNumEl() const {
  return impl_->basis_matrix_num_el_;
}

HighsInt HighsGtluBasisBackend::kernelDim() const { return impl_->kernel_dim_; }

HighsInt HighsGtluBasisBackend::kernelNumEl() const {
  return impl_->kernel_num_el_;
}

const HighsInt* HighsGtluBasisBackend::getAstart() const {
  return impl_->a_start_;
}

const HighsInt* HighsGtluBasisBackend::getAindex() const {
  return impl_->a_index_;
}

const double* HighsGtluBasisBackend::getAvalue() const {
  return impl_->a_value_;
}

void HighsGtluBasisBackend::setSolveScale(const HighsScale* scale) const {
  impl_->solve_scale_ = scale;
}

const HighsLuDiagnostics& HighsGtluBasisBackend::diagnostics() const {
  return impl_->diag_;
}

const char* HighsGtluBasisBackend::name() const {
  static const std::string name = "gtlu_basis " + highsGtluVersion();
  return name.c_str();
}

std::unique_ptr<HighsLuBackend> createHighsGtluBasisBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options) {
  return std::unique_ptr<HighsLuBackend>(
      new HighsGtluBasisBackend(config, log_options));
}

#endif  // HIGHS_WITH_GTLU
