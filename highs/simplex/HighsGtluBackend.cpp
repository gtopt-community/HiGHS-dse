/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HighsGtluBackend.cpp
 * @brief gtopt-lu (gtlu) sparse LU backend for HiGHS basis factorization
 */
#include "simplex/HighsGtluBackend.h"

#ifdef HIGHS_WITH_GTLU

#include <gtlu/sparse_lu.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

double elapsedSeconds(const Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

gtlu::Ordering toGtluOrdering(const HighsGtluOrdering ordering) {
  switch (ordering) {
    case HighsGtluOrdering::kNatural:
      return gtlu::Ordering::natural;
    case HighsGtluOrdering::kBtf:
      return gtlu::Ordering::btf;
    case HighsGtluOrdering::kBtfMd:
      return gtlu::Ordering::btf_md;
    case HighsGtluOrdering::kBtfAmd:
      return gtlu::Ordering::btf_amd;
  }
  return gtlu::Ordering::btf_md;
}

struct EtaUpdate {
  HighsInt pivot = -1;
  double pivot_value = 0.0;
  std::vector<HighsInt> index;
  std::vector<double> value;
};

}  // namespace

struct HighsGtluBackend::Impl {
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

  gtlu::Options gtlu_opts_;
  gtlu::SymbolicPtr symbolic_;
  std::unique_ptr<gtlu::Numeric> numeric_;
  gtlu::Pattern pattern_;
  std::vector<double> values_;
  std::vector<double> abs_values_;
  std::vector<HighsInt> basis_order_;

  std::vector<EtaUpdate> etas_;
  HighsInt eta_nnz_ = 0;

  mutable std::vector<double> dense_work_;
  mutable std::vector<double> ref_b_;
  mutable std::vector<double> ref_r_;
  mutable std::vector<double> ref_den_;
  mutable std::vector<double> mul_work_;
  mutable std::vector<double> ref_x_;
  mutable std::vector<double> ref_newx_;
  mutable std::vector<HighsInt> eta_support_;

  explicit Impl(const HighsLuConfig& config, const HighsLogOptions* log_options)
      : config_(config) {
    gtlu_opts_.pivoting = gtlu::Pivoting::threshold;
    gtlu_opts_.threshold_u = config_.threshold_u;
    gtlu_opts_.ordering = toGtluOrdering(config_.ordering);
    gtlu_opts_.threshold_fallback = true;
    gtlu_opts_.threshold_retry_partial = true;
    gtlu_opts_.scaling =
        config_.scaling_max ? gtlu::Scaling::max : gtlu::Scaling::none;
    gtlu_opts_.refine_tol = 4.0 * std::numeric_limits<double>::epsilon();
    gtlu_opts_.refine_max_iter = config_.refine ? 1 : 0;
    gtlu_opts_.profile = true;
    setLogOptions(log_options);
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
  }

  void clearEtas() {
    etas_.clear();
    eta_nnz_ = 0;
  }

  bool samePattern(const gtlu::Pattern& other) const {
    return pattern_.n == other.n && pattern_.col_ptr == other.col_ptr &&
           pattern_.row_idx == other.row_idx;
  }

  void scatterValues(const gtlu::Pattern& new_pattern,
                     const std::vector<HighsInt>& entry_a_el,
                     const gtlu::IndexVector<gtlu::Index>& slot) {
    const HighsInt nnz = new_pattern.nnz();
    if (!samePattern(new_pattern)) {
      values_.assign(nnz, 0.0);
    }
    for (size_t k = 0; k < entry_a_el.size(); k++) {
      const HighsInt el = entry_a_el[k];
      values_[slot[k]] = el >= 0 ? a_value_[el] : 1.0;
    }
    abs_values_.resize(nnz);
    for (HighsInt q = 0; q < nnz; q++) abs_values_[q] = std::fabs(values_[q]);
  }

  bool assembleAndAnalyze(const bool allow_repair,
                          std::vector<std::pair<HighsInt, HighsInt>>& repairs) {
    const HighsInt n = num_row_;
    for (;;) {
      gtlu::RawPatternBuilder builder(n);
      std::vector<HighsInt> entry_a_el;
      entry_a_el.reserve(static_cast<size_t>(n) + 64);
      basis_matrix_num_el_ = 0;
      for (HighsInt j = 0; j < n; j++) {
        const HighsInt var = basic_index_[j];
        if (var < 0 || var >= num_col_ + num_row_) {
          logError("gtlu: invalid basic variable index %s", std::to_string(var));
          return false;
        }
        if (var >= num_col_) {
          builder.add(var - num_col_, j);
          entry_a_el.push_back(-1);
          basis_matrix_num_el_++;
        } else {
          const HighsInt start = a_start_[var];
          const HighsInt end = a_start_[var + 1];
          for (HighsInt el = start; el < end; el++) {
            builder.add(a_index_[el], j);
            entry_a_el.push_back(el);
          }
          basis_matrix_num_el_ += end - start;
        }
      }
      gtlu::IndexVector<gtlu::Index> slot;
      gtlu::Pattern new_pattern = builder.finish(slot);
      if (new_pattern.col_ptr.empty() && n > 0) {
        logError("gtlu: failed to build basis CSC pattern", "");
        return false;
      }
      scatterValues(new_pattern, entry_a_el, slot);

      bool pattern_changed = !samePattern(new_pattern);
      if (pattern_changed) {
        const auto t0 = Clock::now();
        auto sym = gtlu::analyze(gtlu::Backend::builtin, new_pattern, gtlu_opts_);
        diag_.analyze_seconds += elapsedSeconds(t0);
        if (!sym) {
          if (allow_repair && sym.error().status == gtlu::Status::singular &&
              n > 0) {
            const gtlu::StructuralRank sr = gtlu::structural_rank(new_pattern);
            if (!sr.unmatched_cols.empty() && !sr.unmatched_rows.empty()) {
              const HighsInt col = sr.unmatched_cols.front();
              const HighsInt row = pickRepairRow(sr.unmatched_rows);
              if (row >= 0 && replaceWithLogical(col, row, repairs)) {
                continue;
              }
            }
          }
          logError("gtlu analyze failed: %s", sym.error().message);
          return false;
        }
        pattern_ = std::move(new_pattern);
        symbolic_ = std::move(*sym);
        numeric_.reset(new gtlu::Numeric(symbolic_));
        force_repivot_ = true;
      } else if (!numeric_) {
        numeric_.reset(new gtlu::Numeric(symbolic_));
        force_repivot_ = true;
      }

      const bool try_refactor = !force_repivot_ && numeric_->factored();
      const auto t0 = Clock::now();
      auto res = try_refactor ? numeric_->refactor(values_)
                              : numeric_->factor(values_);
      const double dt = elapsedSeconds(t0);
      if (try_refactor) {
        diag_.refactor_seconds += dt;
        diag_.num_refactorizations++;
      } else {
        diag_.factor_seconds += dt;
        diag_.num_factorizations++;
      }
      if (res) {
        force_repivot_ = false;
        updateFactorStats();
        return true;
      }

      const gtlu::Error err = res.error();
      if (try_refactor &&
          (err.status == gtlu::Status::singular ||
           err.status == gtlu::Status::tiny_pivot ||
           err.status == gtlu::Status::growth)) {
        const auto tf0 = Clock::now();
        auto fres = numeric_->factor(values_);
        diag_.factor_seconds += elapsedSeconds(tf0);
        diag_.num_factorizations++;
        diag_.num_repivots++;
        if (fres) {
          updateFactorStats();
          return true;
        }
        if (allow_repair && isSingularStatus(fres.error().status) && n > 0) {
          if (repairNumericalColumn(fres.error(), repairs)) continue;
        }
        logError("gtlu factor failed after refactor: %s", fres.error().message);
        return false;
      }

      if (allow_repair && isSingularStatus(err.status) && n > 0) {
        if (repairNumericalColumn(err, repairs)) continue;
      }
      logError("gtlu factor failed: %s", err.message);
      return false;
    }
  }

  static bool isSingularStatus(const gtlu::Status status) {
    return status == gtlu::Status::singular ||
           status == gtlu::Status::tiny_pivot ||
           status == gtlu::Status::growth;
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

  HighsInt pickRepairRow(const std::vector<HighsInt>& candidates) const {
    for (const HighsInt r : candidates) {
      if (isRowAvailableForRepair(r)) return r;
    }
    return -1;
  }

  HighsInt pickAnyRepairRow() const {
    for (HighsInt r = 0; r < num_row_; r++) {
      if (isRowAvailableForRepair(r)) return r;
    }
    return -1;
  }

  bool replaceWithLogical(const HighsInt col, const HighsInt row,
                          std::vector<std::pair<HighsInt, HighsInt>>& repairs) {
    if (col < 0 || col >= num_row_ || row < 0 || row >= num_row_) return false;
    const HighsInt old_var = basic_index_[col];
    basic_index_[col] = num_col_ + row;
    if (col != row) std::swap(basic_index_[col], basic_index_[row]);
    row_with_no_pivot_.push_back(row);
    var_with_no_pivot_.push_back(old_var);
    repairs.emplace_back(row, old_var);
    rank_deficiency_ = static_cast<HighsInt>(row_with_no_pivot_.size());
    return true;
  }

  bool repairNumericalColumn(
      const gtlu::Error& err,
      std::vector<std::pair<HighsInt, HighsInt>>& repairs) {
    HighsInt col = static_cast<HighsInt>(err.col.value_of());
    if (col < 0 || col >= num_row_) {
      col = 0;
      while (col < num_row_ &&
             std::find(row_with_no_pivot_.begin(), row_with_no_pivot_.end(),
                       col) != row_with_no_pivot_.end()) {
        col++;
      }
    }
    if (col >= num_row_) return false;
    HighsInt row = col;
    bool row_used = std::find(row_with_no_pivot_.begin(),
                              row_with_no_pivot_.end(),
                              row) != row_with_no_pivot_.end();
    for (HighsInt j = 0; j < num_row_; j++) {
      if (basic_index_[j] == num_col_ + row) row_used = true;
    }
    if (row_used) row = pickAnyRepairRow();
    if (row < 0) return false;
    return replaceWithLogical(col, row, repairs);
  }

  void updateFactorStats() {
    const gtlu::NumericStats& st = numeric_->stats();
    invert_num_el_ = static_cast<HighsInt>(numeric_->fill_nnz());
    kernel_dim_ = num_row_ - rank_deficiency_;
    kernel_num_el_ = basis_matrix_num_el_;
    diag_.fill_nnz = invert_num_el_;
    diag_.last_growth = st.last_growth;
    diag_.max_growth = std::max(diag_.max_growth, st.max_growth);
    diag_.last_pivot_ratio = st.last_pivot_ratio;
    build_synthetic_tick_ =
        num_row_ * 80.0 + static_cast<double>(invert_num_el_) * 60.0;
  }

  HighsInt build() {
    clearEtas();
    row_with_no_pivot_.clear();
    var_with_no_pivot_.clear();
    rank_deficiency_ = 0;
    refactor_info_.clear();

    if (num_row_ <= 0) {
      basis_order_.clear();
      return 0;
    }
    if (num_basic_ < num_row_) {
      logError("gtlu: incomplete basis (%s)",
               std::to_string(num_basic_) + " basic variables for " +
                   std::to_string(num_row_) + " rows");
      return -1;
    }
    for (HighsInt j = num_row_; j < num_basic_; j++) {
      if (basic_index_[j] < num_col_) {
        logError("gtlu: excess basic entry is not logical", "");
        return -1;
      }
    }

    std::vector<std::pair<HighsInt, HighsInt>> repairs;
    if (!assembleAndAnalyze(/*allow_repair=*/true, repairs)) {
      return kBuildKernelReturnTimeout;
    }
    basis_order_.assign(basic_index_, basic_index_ + num_row_);
    if (rank_deficiency_ == 0) {
      refactor_info_.use = true;
      refactor_info_.build_synthetic_tick = build_synthetic_tick_;
    }
    return rank_deficiency_;
  }

  void applyEtasForward(double* x) const {
    for (const EtaUpdate& e : etas_) {
      const double xp = x[e.pivot] / e.pivot_value;
      x[e.pivot] = xp;
      const size_t m = e.index.size();
      for (size_t k = 0; k < m; k++) x[e.index[k]] -= xp * e.value[k];
    }
  }

  void applyEtasBackward(double* y) const {
    for (size_t j = etas_.size(); j-- > 0;) {
      const EtaUpdate& e = etas_[j];
      double yp = y[e.pivot];
      const size_t m = e.index.size();
      for (size_t k = 0; k < m; k++) yp -= e.value[k] * y[e.index[k]];
      y[e.pivot] = yp / e.pivot_value;
    }
  }

  void multiplyCurrent(const double* x, double* out, const bool transpose,
                       const bool absolute) const {
    const auto& p = pattern_;
    const auto& v = absolute ? abs_values_ : values_;
    if (!transpose) {
      // B_k x = B_0 E_1 ... E_k x: apply E_k first, then E_{k-1}, ..., E_1,
      // then multiply by B_0.
      for (HighsInt i = 0; i < num_row_; i++)
        out[i] = absolute ? std::fabs(x[i]) : x[i];
      for (size_t j = etas_.size(); j-- > 0;) {
        const EtaUpdate& e = etas_[j];
        const HighsInt pivot = e.pivot;
        const double pv = absolute ? std::fabs(e.pivot_value) : e.pivot_value;
        const double xp = out[pivot];
        out[pivot] = pv * xp;
        const size_t m = e.index.size();
        for (size_t k = 0; k < m; k++) {
          const double ev = absolute ? std::fabs(e.value[k]) : e.value[k];
          out[e.index[k]] += ev * xp;
        }
      }
      mul_work_.resize(num_row_);
      gtlu::multiply(p, v, std::span<const double>(out, num_row_),
                     std::span<double>(mul_work_.data(), num_row_), false);
      std::copy_n(mul_work_.data(), num_row_, out);
    } else {
      if (absolute) {
        mul_work_.resize(num_row_);
        for (HighsInt i = 0; i < num_row_; i++) mul_work_[i] = std::fabs(x[i]);
        gtlu::multiply(p, v, std::span<const double>(mul_work_.data(), num_row_),
                       std::span<double>(out, num_row_), true);
      } else {
        gtlu::multiply(p, v, std::span<const double>(x, num_row_),
                       std::span<double>(out, num_row_), true);
      }
      for (const EtaUpdate& e : etas_) {
        const HighsInt pivot = e.pivot;
        const double pv = absolute ? std::fabs(e.pivot_value) : e.pivot_value;
        double s = pv * out[pivot];
        const size_t m = e.index.size();
        for (size_t k = 0; k < m; k++) {
          const double ev = absolute ? std::fabs(e.value[k]) : e.value[k];
          s += ev * out[e.index[k]];
        }
        out[pivot] = s;
      }
    }
  }

  double currentBerr(const double* b, const double* x, double* r) const {
    if (r == ref_r_.data() && static_cast<HighsInt>(ref_r_.size()) < num_row_)
      ref_r_.resize(num_row_);
    multiplyCurrent(x, r, /*transpose=*/false, /*absolute=*/false);
    for (HighsInt i = 0; i < num_row_; i++) r[i] = b[i] - r[i];
    ref_den_.resize(num_row_);
    multiplyCurrent(x, ref_den_.data(), /*transpose=*/false, /*absolute=*/true);
    double berr = 0.0;
    for (HighsInt i = 0; i < num_row_; i++) {
      const double ri = std::fabs(r[i]);
      const double den = ref_den_[i] + std::fabs(b[i]);
      if (ri == 0.0 && den == 0.0) continue;
      const double q = ri / den;
      if (!std::isfinite(q)) return std::numeric_limits<double>::infinity();
      berr = std::max(berr, q);
    }
    return berr;
  }

  double currentBerrT(const double* c, const double* y, double* r) const {
    if (r == ref_r_.data() && static_cast<HighsInt>(ref_r_.size()) < num_row_)
      ref_r_.resize(num_row_);
    multiplyCurrent(y, r, /*transpose=*/true, /*absolute=*/false);
    for (HighsInt i = 0; i < num_row_; i++) r[i] = c[i] - r[i];
    ref_den_.resize(num_row_);
    multiplyCurrent(y, ref_den_.data(), /*transpose=*/true, /*absolute=*/true);
    double berr = 0.0;
    for (HighsInt i = 0; i < num_row_; i++) {
      const double ri = std::fabs(r[i]);
      const double den = ref_den_[i] + std::fabs(c[i]);
      if (ri == 0.0 && den == 0.0) continue;
      const double q = ri / den;
      if (!std::isfinite(q)) return std::numeric_limits<double>::infinity();
      berr = std::max(berr, q);
    }
    return berr;
  }

  bool solveDense(const bool transpose, double* x) const {
    if (!numeric_ || !numeric_->factored()) {
      logError("gtlu: solve called before a successful factorization", "");
      return false;
    }
    const auto t0 = Clock::now();
    const size_t n = static_cast<size_t>(num_row_);
    bool ok = true;
    if (etas_.empty()) {
      if (config_.refine) {
        auto res = transpose ? numeric_->solve_transpose(values_,
                                                         std::span<double>(x, n))
                             : numeric_->solve(values_, std::span<double>(x, n));
        ok = static_cast<bool>(res);
        if (!res) logError("gtlu: solve failed: %s", res.error().message);
      } else {
        auto res = transpose ? numeric_->solve_transpose(std::span<double>(x, n))
                             : numeric_->solve(std::span<double>(x, n));
        ok = static_cast<bool>(res);
        if (!res) logError("gtlu: solve failed: %s", res.error().message);
      }
    } else {
      if (transpose) {
        applyEtasBackward(x);
        auto res = numeric_->solve_transpose(std::span<double>(x, n));
        ok = static_cast<bool>(res);
        if (!res)
          logError("gtlu: transpose solve failed: %s", res.error().message);
      } else {
        auto res = numeric_->solve(std::span<double>(x, n));
        ok = static_cast<bool>(res);
        if (!res) logError("gtlu: solve failed: %s", res.error().message);
        if (ok) applyEtasForward(x);
      }
    }
    const double dt = elapsedSeconds(t0);
    if (transpose) {
      diag_.btran_seconds += dt;
    } else {
      diag_.ftran_seconds += dt;
    }
    return ok;
  }

  bool solveDenseRefined(const bool transpose, double* x) const {
    if (etas_.empty() || !config_.refine) return solveDense(transpose, x);
    if (!numeric_ || !numeric_->factored()) {
      logError("gtlu: solve called before a successful factorization", "");
      return false;
    }
    const auto t0 = Clock::now();
    const size_t n = static_cast<size_t>(num_row_);
    ref_b_.assign(x, x + n);
    if (static_cast<HighsInt>(ref_r_.size()) < num_row_) ref_r_.resize(num_row_);
    if (static_cast<HighsInt>(ref_x_.size()) < num_row_) ref_x_.resize(num_row_);
    bool ok = true;
    if (transpose) {
      applyEtasBackward(x);
      auto res = numeric_->solve_transpose(std::span<double>(x, n));
      ok = static_cast<bool>(res);
      if (ok) {
        double berr = currentBerrT(ref_b_.data(), x, ref_r_.data());
        if (std::isfinite(berr) &&
            berr > 4.0 * std::numeric_limits<double>::epsilon()) {
          std::copy_n(ref_r_.data(), n, ref_x_.data());
          applyEtasBackward(ref_x_.data());
          auto cres =
              numeric_->solve_transpose(std::span<double>(ref_x_.data(), n));
          if (cres) {
            ref_newx_.assign(x, x + n);
            for (size_t i = 0; i < n; i++) ref_newx_[i] += ref_x_[i];
            const double new_berr =
                currentBerrT(ref_b_.data(), ref_newx_.data(), ref_r_.data());
            if (new_berr < berr) std::copy_n(ref_newx_.data(), n, x);
          }
        }
      } else {
        logError("gtlu: transpose solve failed: %s", res.error().message);
      }
    } else {
      auto res = numeric_->solve(std::span<double>(x, n));
      ok = static_cast<bool>(res);
      if (ok) {
        applyEtasForward(x);
        double berr = currentBerr(ref_b_.data(), x, ref_r_.data());
        if (std::isfinite(berr) &&
            berr > 4.0 * std::numeric_limits<double>::epsilon()) {
          std::copy_n(ref_r_.data(), n, ref_x_.data());
          auto cres = numeric_->solve(std::span<double>(ref_x_.data(), n));
          if (cres) {
            applyEtasForward(ref_x_.data());
            ref_newx_.assign(x, x + n);
            for (size_t i = 0; i < n; i++) ref_newx_[i] += ref_x_[i];
            const double new_berr =
                currentBerr(ref_b_.data(), ref_newx_.data(), ref_r_.data());
            if (new_berr < berr) std::copy_n(ref_newx_.data(), n, x);
          }
        }
      } else {
        logError("gtlu: solve failed: %s", res.error().message);
      }
    }
    const double dt = elapsedSeconds(t0);
    if (transpose) {
      diag_.btran_seconds += dt;
    } else {
      diag_.ftran_seconds += dt;
    }
    return ok;
  }

#ifdef GTLU_HAS_SPARSE_SOLVE
  // Sparse-RHS solve through gtlu::Numeric::solve_sparse: only the
  // reached rows of L and U are swept, with no O(n) rhs / solution scans.
  // Returns false (leaving rhs for the dense path) when not applicable.
  bool solveHVectorSparse(HVector& rhs, const bool transpose) const {
    const HighsInt n = num_row_;
    if (n < 64 || rhs.count < 0 || !numeric_ || !numeric_->factored() ||
        numeric_->stats().last_perturbations > 0) {
      return false;
    }
    if constexpr (!std::is_same_v<HighsInt, gtlu::Index>) {
      return false;
    } else {
      const auto t0 = Clock::now();
      const size_t count = static_cast<size_t>(rhs.count);
      const std::span<const gtlu::Index> nz(
          reinterpret_cast<const gtlu::Index*>(rhs.index.data()), count);
      const std::span<double> x(rhs.array.data(), static_cast<size_t>(n));
      const std::span<gtlu::Index> out_nz(
          reinterpret_cast<gtlu::Index*>(rhs.index.data()),
          static_cast<size_t>(n));
      if (etas_.empty()) {
        bool ok = true;
        if (config_.refine) {
          auto res = transpose
                         ? numeric_->solve_sparse_transpose(values_, nz, x,
                                                            out_nz)
                         : numeric_->solve_sparse(values_, nz, x, out_nz);
          ok = static_cast<bool>(res);
          if (ok) rhs.count = *res;
        } else {
          auto res = transpose ? numeric_->solve_sparse_transpose(nz, x, out_nz)
                               : numeric_->solve_sparse(nz, x, out_nz);
          ok = static_cast<bool>(res);
          if (ok) rhs.count = *res;
        }
        if (!ok) {
          rhs.count = 0;
        }
      } else {
        if (config_.refine) {
          ref_b_.assign(n, 0.0);
          for (HighsInt k = 0; k < rhs.count; k++) {
            ref_b_[rhs.index[k]] = rhs.array[rhs.index[k]];
          }
        }
        auto res = transpose ? numeric_->solve_sparse_transpose(nz, x, out_nz)
                             : numeric_->solve_sparse(nz, x, out_nz);
        bool ok = static_cast<bool>(res);
        if (ok) {
          rhs.count = *res;
          if (transpose) {
            applyEtasBackward(x.data());
          } else {
            applyEtasForward(x.data());
          }
          eta_support_.clear();
          eta_support_.reserve(static_cast<size_t>(rhs.count) + 64);
          for (HighsInt k = 0; k < rhs.count; k++) {
            eta_support_.push_back(rhs.index[k]);
          }
          for (const EtaUpdate& e : etas_) {
            eta_support_.push_back(e.pivot);
            for (const HighsInt i : e.index) eta_support_.push_back(i);
          }
          std::sort(eta_support_.begin(), eta_support_.end());
          eta_support_.erase(
              std::unique(eta_support_.begin(), eta_support_.end()),
              eta_support_.end());
          HighsInt out_count = 0;
          for (const HighsInt i : eta_support_) {
            double v = x[i];
            if (std::fabs(v) < kHighsTiny) v = 0.0;
            x[i] = v;
            if (v != 0.0) rhs.index[out_count++] = i;
          }
          rhs.count = out_count;
          if (config_.refine) {
            if (static_cast<HighsInt>(ref_r_.size()) < n) ref_r_.resize(n);
            if (static_cast<HighsInt>(ref_x_.size()) < n) ref_x_.resize(n);
            double berr = transpose
                              ? currentBerrT(ref_b_.data(), x.data(),
                                             ref_r_.data())
                              : currentBerr(ref_b_.data(), x.data(),
                                            ref_r_.data());
            if (std::isfinite(berr) &&
                berr > 4.0 * std::numeric_limits<double>::epsilon()) {
              std::copy_n(ref_r_.data(), n, ref_x_.data());
              if (transpose) applyEtasBackward(ref_x_.data());
              auto cres =
                  transpose ? numeric_->solve_transpose(
                                  std::span<double>(ref_x_.data(), n))
                            : numeric_->solve(
                                  std::span<double>(ref_x_.data(), n));
              if (cres) {
                if (!transpose) applyEtasForward(ref_x_.data());
                ref_newx_.assign(x.begin(), x.end());
                for (HighsInt i = 0; i < n; i++) ref_newx_[i] += ref_x_[i];
                const double new_berr =
                    transpose
                        ? currentBerrT(ref_b_.data(), ref_newx_.data(),
                                       ref_r_.data())
                        : currentBerr(ref_b_.data(), ref_newx_.data(),
                                      ref_r_.data());
                if (new_berr < berr) std::copy_n(ref_newx_.data(), n, x.begin());
              }
              HighsInt full_count = 0;
              for (HighsInt i = 0; i < n; i++) {
                double v = x[i];
                if (std::fabs(v) < kHighsTiny) v = 0.0;
                x[i] = v;
                if (v != 0.0) rhs.index[full_count++] = i;
              }
              rhs.count = full_count;
            }
          }
        } else {
          rhs.count = 0;
        }
      }
      rhs.tight();
      rhs.pack();
      const double dt = elapsedSeconds(t0);
      if (transpose) {
        diag_.btran_seconds += dt;
      } else {
        diag_.ftran_seconds += dt;
      }
      rhs.synthetic_tick +=
          10.0 * (static_cast<double>(rhs.count) +
                  static_cast<double>(eta_nnz_));
      return true;
    }
  }
#endif

  void solveHVector(HVector& rhs, const bool transpose) const {
    const HighsInt n = num_row_;
    if (n <= 0) {
      rhs.count = 0;
      return;
    }
#ifdef GTLU_HAS_SPARSE_SOLVE
    if (solveHVectorSparse(rhs, transpose)) return;
#endif
    const bool had_indices = rhs.count >= 0;
    double* x = rhs.array.data();
    if (had_indices) {
      if (static_cast<HighsInt>(dense_work_.size()) < n)
        dense_work_.assign(n, 0.0);
      for (HighsInt k = 0; k < rhs.count; k++) {
        const HighsInt i = rhs.index[k];
        dense_work_[i] = x[i];
      }
      x = dense_work_.data();
    }
    const bool ok = solveDenseRefined(transpose, x);

    if (had_indices) {
      for (HighsInt k = 0; k < rhs.count; k++) rhs.array[rhs.index[k]] = 0.0;
    }
    HighsInt count = 0;
    if (ok) {
      for (HighsInt i = 0; i < n; i++) {
        double v = x[i];
        if (std::fabs(v) < kHighsTiny) v = 0.0;
        if (had_indices) dense_work_[i] = 0.0;
        rhs.array[i] = v;
        if (v != 0.0) rhs.index[count++] = i;
      }
    } else {
      for (HighsInt i = 0; i < n; i++) {
        if (had_indices) dense_work_[i] = 0.0;
        if (!std::isfinite(rhs.array[i])) rhs.array[i] = 0.0;
        if (rhs.array[i] != 0.0) rhs.index[count++] = i;
      }
    }
    rhs.count = count;
    rhs.tight();
    rhs.pack();
    rhs.synthetic_tick +=
        10.0 * (static_cast<double>(n) + static_cast<double>(invert_num_el_) +
                static_cast<double>(eta_nnz_));
  }
};

HighsGtluBackend::HighsGtluBackend(const HighsLuConfig& config,
                                   const HighsLogOptions* log_options)
    : impl_(new Impl(config, log_options)) {}

HighsGtluBackend::~HighsGtluBackend() = default;

void HighsGtluBackend::setup(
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
  impl_->gtlu_opts_.threshold_u = impl_->config_.threshold_u;
  impl_->gtlu_opts_.pivot_tolerance = impl_->pivot_tolerance_;
  impl_->setLogOptions(log_options);
  impl_->symbolic_.reset();
  impl_->numeric_.reset();
  impl_->pattern_ = gtlu::Pattern();
  impl_->values_.clear();
  impl_->abs_values_.clear();
  impl_->basis_order_.clear();
  impl_->clearEtas();
  impl_->diag_ = HighsLuDiagnostics();
  impl_->force_repivot_ = true;
  impl_->rank_deficiency_ = 0;
  impl_->row_with_no_pivot_.clear();
  impl_->var_with_no_pivot_.clear();
  impl_->refactor_info_.clear();
  impl_->dense_work_.assign(num_row > 0 ? num_row : 0, 0.0);
}

void HighsGtluBackend::setupMatrix(const HighsInt* a_start,
                                   const HighsInt* a_index,
                                   const double* a_value) {
  impl_->a_start_ = a_start;
  impl_->a_index_ = a_index;
  impl_->a_value_ = a_value;
}

void HighsGtluBackend::setBasicIndex(HighsInt* basic_index) {
  impl_->basic_index_ = basic_index;
}

HighsInt HighsGtluBackend::build(HighsTimerClock*) { return impl_->build(); }

void HighsGtluBackend::ftran(HVector& rhs, const double,
                             HighsTimerClock*) const {
  impl_->solveHVector(rhs, /*transpose=*/false);
}

void HighsGtluBackend::btran(HVector& rhs, const double,
                             HighsTimerClock*) const {
  impl_->solveHVector(rhs, /*transpose=*/true);
}

void HighsGtluBackend::ftran(std::vector<double>& rhs) {
  if (impl_->solveDenseRefined(/*transpose=*/false, rhs.data())) {
    for (double& v : rhs)
      if (std::fabs(v) < kHighsTiny) v = 0.0;
  }
}

void HighsGtluBackend::btran(std::vector<double>& rhs) {
  if (impl_->solveDenseRefined(/*transpose=*/true, rhs.data())) {
    for (double& v : rhs)
      if (std::fabs(v) < kHighsTiny) v = 0.0;
  }
}

void HighsGtluBackend::update(HVector* aq, HVector* ep, HighsInt* iRow,
                              HighsInt* hint) {
  (void)ep;
  impl_->refactor_info_.clear();
  *hint = kRebuildReasonNo;
  const auto t0 = Clock::now();
  const HighsInt p = *iRow;
  if (p < 0 || p >= impl_->num_row_) {
    *hint = kRebuildReasonPossiblySingularBasis;
    return;
  }
  if (impl_->config_.update_mode == HighsGtluUpdateMode::kRefactor ||
      aq->next != nullptr) {
    *hint = kRebuildReasonUpdateLimitReached;
    return;
  }

  const double pivot = aq->array[p];
  if (!std::isfinite(pivot) || std::fabs(pivot) < impl_->pivot_tolerance_) {
    *hint = kRebuildReasonPossiblySingularBasis;
    return;
  }

  EtaUpdate eta;
  eta.pivot = p;
  eta.pivot_value = pivot;
  double max_off = 0.0;
  auto add_entry = [&](const HighsInt i, const double v) {
    if (i == p || i < 0 || i >= impl_->num_row_) return;
    if (!std::isfinite(v)) {
      *hint = kRebuildReasonPossiblySingularBasis;
      return;
    }
    const double av = std::fabs(v);
    if (av >= kHighsTiny) {
      eta.index.push_back(i);
      eta.value.push_back(v);
      max_off = std::max(max_off, av);
    }
  };
  if (aq->count >= 0) {
    for (HighsInt k = 0; k < aq->count; k++) {
      const HighsInt i = aq->index[k];
      add_entry(i, aq->array[i]);
    }
  } else {
    for (HighsInt i = 0; i < impl_->num_row_; i++) add_entry(i, aq->array[i]);
  }
  if (*hint != kRebuildReasonNo) return;
  if (max_off > 1e10 || max_off / std::fabs(pivot) > 1e12) {
    *hint = kRebuildReasonPossiblySingularBasis;
    return;
  }

  impl_->eta_nnz_ += static_cast<HighsInt>(eta.index.size());
  impl_->etas_.push_back(std::move(eta));
  impl_->diag_.num_updates++;
  impl_->diag_.update_seconds += elapsedSeconds(t0);

  if (static_cast<HighsInt>(impl_->etas_.size()) >= impl_->config_.max_updates ||
      impl_->eta_nnz_ > 2 * (impl_->invert_num_el_ + impl_->num_row_)) {
    *hint = kRebuildReasonUpdateLimitReached;
  }
}

HighsInt HighsGtluBackend::solveOriginal(const bool transpose, double* x) {
  const HighsInt n = impl_->num_row_;
  if (n <= 0) return 0;
  std::vector<double> work(x, x + n);
  if (transpose) {
    for (HighsInt i = 0; i < n; i++) {
      const HighsInt v = impl_->basic_index_[i];
      if (v < 0 || v >= n) return -1;
      work[i] = x[v];
    }
    if (!impl_->solveDenseRefined(/*transpose=*/true, work.data())) return -1;
    for (HighsInt i = 0; i < n; i++) x[i] = work[i];
  } else {
    if (!impl_->solveDenseRefined(/*transpose=*/false, work.data())) return -1;
    for (HighsInt i = 0; i < n; i++) {
      const HighsInt v = impl_->basic_index_[i];
      if (v < 0 || v >= n) return -1;
      x[v] = work[i];
    }
  }
  return 0;
}

double HighsGtluBackend::condest() {
  if (!impl_->numeric_ || !impl_->numeric_->factored()) return -1.0;
  auto res = impl_->numeric_->condest(impl_->values_);
  if (!res) return -1.0;
  impl_->diag_.last_condest = *res;
  return *res;
}

bool HighsGtluBackend::setPivotThreshold(const double new_pivot_threshold) {
  if (new_pivot_threshold < kMinPivotThreshold ||
      new_pivot_threshold > kMaxPivotThreshold) {
    return false;
  }
  impl_->pivot_threshold_ = new_pivot_threshold;
  impl_->gtlu_opts_.threshold_u =
      std::min(impl_->config_.threshold_u, new_pivot_threshold);
  impl_->force_repivot_ = true;
  return true;
}

void HighsGtluBackend::setTimeLimit(const double time_limit) {
  impl_->time_limit_ = time_limit < 0 ? kHighsInf : time_limit;
}

void HighsGtluBackend::addCols(const HighsInt num_new_col) {
  impl_->num_col_ += num_new_col;
}

void HighsGtluBackend::deleteNonbasicCols(const HighsInt num_deleted_col) {
  impl_->num_col_ -= num_deleted_col;
}

void HighsGtluBackend::addRows(const HighsSparseMatrix* ar_matrix) {
  impl_->num_row_ = ar_matrix->num_row_;
  impl_->num_basic_ = impl_->num_row_;
  impl_->a_start_ = ar_matrix->start_.data();
  impl_->a_index_ = ar_matrix->index_.data();
  impl_->a_value_ = ar_matrix->value_.data();
  impl_->symbolic_.reset();
  impl_->numeric_.reset();
  impl_->pattern_ = gtlu::Pattern();
  impl_->values_.clear();
  impl_->clearEtas();
  impl_->dense_work_.assign(impl_->num_row_, 0.0);
  impl_->force_repivot_ = true;
}

InvertibleRepresentation HighsGtluBackend::getInvert() const {
  InvertibleRepresentation inv;
  inv.u_start.assign(impl_->pattern_.col_ptr.begin(),
                     impl_->pattern_.col_ptr.end());
  inv.u_index.assign(impl_->pattern_.row_idx.begin(),
                     impl_->pattern_.row_idx.end());
  inv.u_value = impl_->values_;
  inv.u_pivot_index = impl_->basis_order_;
  inv.u_pivot_lookup.assign(impl_->num_row_, 0);
  for (HighsInt j = 0; j < impl_->num_row_; j++) {
    inv.u_pivot_lookup[impl_->basis_order_[j]] = j;
  }
  inv.pf_start.push_back(0);
  for (const EtaUpdate& e : impl_->etas_) {
    inv.pf_pivot_index.push_back(e.pivot);
    inv.pf_pivot_value.push_back(e.pivot_value);
    inv.pf_index.insert(inv.pf_index.end(), e.index.begin(), e.index.end());
    inv.pf_value.insert(inv.pf_value.end(), e.value.begin(), e.value.end());
    inv.pf_start.push_back(static_cast<HighsInt>(inv.pf_index.size()));
  }
  return inv;
}

void HighsGtluBackend::setInvert(const InvertibleRepresentation& invert) {
  const HighsInt n = impl_->num_row_;
  if (n <= 0 || static_cast<HighsInt>(invert.u_pivot_index.size()) < n ||
      static_cast<HighsInt>(invert.u_start.size()) < n + 1) {
    impl_->numeric_.reset();
    impl_->symbolic_.reset();
    impl_->clearEtas();
    return;
  }
  impl_->pattern_.n = n;
  impl_->pattern_.col_ptr.resize(n + 1);
  std::copy_n(invert.u_start.begin(), n + 1, impl_->pattern_.col_ptr.begin());
  impl_->pattern_.row_idx.resize(static_cast<HighsInt>(invert.u_index.size()));
  std::copy(invert.u_index.begin(), invert.u_index.end(),
            impl_->pattern_.row_idx.begin());
  impl_->values_ = invert.u_value;
  impl_->abs_values_.resize(impl_->values_.size());
  for (size_t q = 0; q < impl_->values_.size(); q++)
    impl_->abs_values_[q] = std::fabs(impl_->values_[q]);

  auto sym = gtlu::analyze(gtlu::Backend::builtin, impl_->pattern_,
                           impl_->gtlu_opts_);
  if (!sym) {
    impl_->numeric_.reset();
    impl_->symbolic_.reset();
    impl_->clearEtas();
    return;
  }
  impl_->symbolic_ = std::move(*sym);
  impl_->numeric_.reset(new gtlu::Numeric(impl_->symbolic_));
  if (!impl_->numeric_->factor(impl_->values_)) {
    impl_->clearEtas();
    return;
  }
  impl_->clearEtas();
  const HighsInt num_updates = static_cast<HighsInt>(invert.pf_pivot_index.size());
  for (HighsInt k = 0; k < num_updates; k++) {
    EtaUpdate e;
    e.pivot = invert.pf_pivot_index[k];
    e.pivot_value = invert.pf_pivot_value[k];
    const HighsInt s0 = invert.pf_start[k];
    const HighsInt s1 = invert.pf_start[k + 1];
    e.index.assign(invert.pf_index.begin() + s0, invert.pf_index.begin() + s1);
    e.value.assign(invert.pf_value.begin() + s0, invert.pf_value.begin() + s1);
    impl_->eta_nnz_ += static_cast<HighsInt>(e.index.size());
    impl_->etas_.push_back(std::move(e));
  }
  impl_->basis_order_.assign(invert.u_pivot_index.begin(),
                             invert.u_pivot_index.begin() + n);
  std::copy_n(impl_->basis_order_.data(), n, impl_->basic_index_);
  impl_->updateFactorStats();
}

HighsInt HighsGtluBackend::rankDeficiency() const {
  return impl_->rank_deficiency_;
}

const std::vector<HighsInt>& HighsGtluBackend::rowWithNoPivot() const {
  return impl_->row_with_no_pivot_;
}

const std::vector<HighsInt>& HighsGtluBackend::varWithNoPivot() const {
  return impl_->var_with_no_pivot_;
}

double HighsGtluBackend::buildSyntheticTick() const {
  return impl_->build_synthetic_tick_;
}

RefactorInfo& HighsGtluBackend::refactorInfo() { return impl_->refactor_info_; }

const RefactorInfo& HighsGtluBackend::refactorInfo() const {
  return impl_->refactor_info_;
}

HighsInt HighsGtluBackend::numRow() const { return impl_->num_row_; }

HighsInt HighsGtluBackend::invertNumEl() const {
  return impl_->invert_num_el_;
}

HighsInt HighsGtluBackend::basisMatrixNumEl() const {
  return impl_->basis_matrix_num_el_;
}

HighsInt HighsGtluBackend::kernelDim() const { return impl_->kernel_dim_; }

HighsInt HighsGtluBackend::kernelNumEl() const {
  return impl_->kernel_num_el_;
}

const HighsInt* HighsGtluBackend::getAstart() const { return impl_->a_start_; }

const HighsInt* HighsGtluBackend::getAindex() const { return impl_->a_index_; }

const double* HighsGtluBackend::getAvalue() const { return impl_->a_value_; }

const HighsLuDiagnostics& HighsGtluBackend::diagnostics() const {
  return impl_->diag_;
}

HighsInt HighsGtluBackend::btfBlocks() const {
  return impl_->numeric_ ? impl_->numeric_->stats().btf_blocks : 0;
}

HighsInt HighsGtluBackend::btfLargestBlock() const {
  return impl_->numeric_ ? impl_->numeric_->stats().btf_largest_block : 0;
}

HighsInt HighsGtluBackend::thresholdRetries() const {
  return impl_->numeric_ ? impl_->numeric_->stats().threshold_retries : 0;
}

std::unique_ptr<HighsLuBackend> createHighsGtluBackend(
    const HighsLuConfig& config, const HighsLogOptions* log_options) {
  return std::unique_ptr<HighsLuBackend>(
      new HighsGtluBackend(config, log_options));
}

#endif  // HIGHS_WITH_GTLU
