/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "lp_data/HighsCrossoverCApi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "HConfig.h"
#include "Highs.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsForkRelease.h"
#include "lp_data/HighsInfo.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsSolution.h"
#include "simplex/SimplexConst.h"

namespace {

#define HIGHS_XOVER_STRINGIFY_IMPL(x) #x
#define HIGHS_XOVER_STRINGIFY(x) HIGHS_XOVER_STRINGIFY_IMPL(x)

void setError(char* err_buf, int32_t err_buf_size, const std::string& message) {
  if (err_buf == nullptr || err_buf_size <= 0) return;
  const size_t max_len = static_cast<size_t>(err_buf_size) - 1;
  const size_t len = std::min(max_len, message.size());
  std::memcpy(err_buf, message.data(), len);
  err_buf[len] = '\0';
}

int32_t fail(HighsXoverResult* out, char* err_buf, int32_t err_buf_size,
             const std::string& message) {
  if (out != nullptr) out->status = HIGHS_XOVER_STATUS_FAILURE;
  setError(err_buf, err_buf_size, message);
  return HIGHS_XOVER_STATUS_FAILURE;
}

bool validBoundPair(double lower, double upper) {
  return !std::isnan(lower) && !std::isnan(upper) && lower <= upper;
}

double sanitizeTol(double tol) {
  return (std::isfinite(tol) && tol > 0.0) ? tol : kDefaultKktTolerance;
}

double secondsSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
}

// HiGHS solves the LP without the matrix entries of size at most
// small_matrix_value. Their effect can still be large, if the values of the
// variables or duals are, so assess the solution on the caller's LP: the
// reduced costs become those of that LP, and the violations of out the largest
// of both LPs
void restoreIgnoredEntries(const HighsXoverProblem& prob,
                           const HighsSolution& sol, const HighsBasis& basis,
                           std::vector<double>& reduced_cost,
                           HighsXoverResult& out) {
  const int32_t n = prob.num_col;
  const int32_t m = prob.num_row;
  std::vector<double> activity(m, 0.0);
  for (int32_t j = 0; j < n; ++j)
    for (int32_t p = prob.a_start[j]; p < prob.a_start[j + 1]; ++p)
      activity[prob.a_index[p]] += prob.a_value[p] * sol.col_value[j];
  for (int32_t i = 0; i < m; ++i)
    out.max_primal_violation =
        std::max({out.max_primal_violation, prob.row_lower[i] - activity[i],
                  activity[i] - prob.row_upper[i]});

  if (static_cast<int32_t>(sol.row_dual.size()) != m ||
      static_cast<int32_t>(reduced_cost.size()) != n)
    return;
  for (int32_t j = 0; j < n; ++j) {
    double dual = prob.col_cost[j];
    for (int32_t p = prob.a_start[j]; p < prob.a_start[j + 1]; ++p)
      dual -= prob.a_value[p] * sol.row_dual[prob.a_index[p]];
    reduced_cost[j] = dual;
    if (prob.col_lower[j] == prob.col_upper[j]) continue;
    dual *= prob.sense;
    const HighsBasisStatus status = basis.col_status[j];
    const double violation = status == HighsBasisStatus::kLower ? -dual
                             : status == HighsBasisStatus::kUpper
                                 ? dual
                                 : std::fabs(dual);
    out.max_dual_violation = std::max(out.max_dual_violation, violation);
  }
}

// How highs_xover_compute_v3 stops. The other functions do not, and do not
// distinguish the time limit
struct StopControl {
  bool distinct_status = false;
  HighsXoverShouldStop should_stop = nullptr;
  void* user_data = nullptr;
  bool stopped = false;
  bool poll() {
    if (!stopped && should_stop != nullptr)
      stopped = should_stop(user_data) != 0;
    return stopped;
  }
};

int32_t computeImpl(const HighsXoverProblem* prob, const HighsXoverPoint* pt,
                    const HighsXoverOptions* opts, HighsXoverResult* out,
                    HighsXoverStats* stats, char* err_buf, int32_t err_buf_size,
                    StopControl& stop);

}  // namespace

uint32_t highs_xover_abi_revision(void) { return HIGHS_XOVER_ABI_REVISION; }

int32_t highs_xover_compute_v2(const HighsXoverProblem* prob,
                               const HighsXoverPoint* pt,
                               const HighsXoverOptions* opts,
                               HighsXoverResult* out, HighsXoverStats* stats,
                               char* err_buf, int32_t err_buf_size) {
  StopControl stop;
  return computeImpl(prob, pt, opts, out, stats, err_buf, err_buf_size, stop);
}

int32_t highs_xover_compute_v3(const HighsXoverProblem* prob,
                               const HighsXoverPoint* pt,
                               const HighsXoverOptions* opts,
                               HighsXoverShouldStop should_stop,
                               void* user_data, HighsXoverResult* out,
                               HighsXoverStats* stats, char* err_buf,
                               int32_t err_buf_size) {
  StopControl stop;
  stop.distinct_status = true;
  stop.should_stop = should_stop;
  stop.user_data = user_data;
  return computeImpl(prob, pt, opts, out, stats, err_buf, err_buf_size, stop);
}

uint32_t highs_xover_abi_version(void) { return HIGHS_XOVER_ABI_VERSION; }

const char* highs_xover_build_info(void) {
  return "gtopt-" HIGHS_XOVER_STRINGIFY(HIGHS_VERSION_MAJOR) "." HIGHS_XOVER_STRINGIFY(
      HIGHS_VERSION_MINOR) "." HIGHS_XOVER_STRINGIFY(
      HIGHS_VERSION_PATCH) "-" HIGHS_FORK_RELEASE " " HIGHS_GITHASH " IPX"
#ifdef HIPO
      "+HiPO"
#endif
      ;
}

int32_t highs_xover_compute(const HighsXoverProblem* prob,
                            const HighsXoverPoint* pt, HighsXoverResult* out,
                            char* err_buf, int32_t err_buf_size) {
  StopControl stop;
  return computeImpl(prob, pt, nullptr, out, nullptr, err_buf, err_buf_size,
                     stop);
}

namespace {

int32_t computeImpl(const HighsXoverProblem* prob, const HighsXoverPoint* pt,
                    const HighsXoverOptions* opts, HighsXoverResult* out,
                    HighsXoverStats* stats, char* err_buf, int32_t err_buf_size,
                    StopControl& stop) {
  if (stats != nullptr) {
    *stats = HighsXoverStats{};
    stats->crossover_status = HIGHS_XOVER_STATUS_FAILURE;
    stats->cleanup_strategy = -1;
  }
  if (err_buf != nullptr && err_buf_size > 0) err_buf[0] = '\0';
  if (out == nullptr) {
    setError(err_buf, err_buf_size, "out is null");
    return HIGHS_XOVER_STATUS_FAILURE;
  }
  out->status = HIGHS_XOVER_STATUS_FAILURE;
  out->objective = 0.0;
  out->max_primal_violation = 0.0;
  out->max_dual_violation = 0.0;
  out->num_pushes = 0;
  out->num_iterations = 0;

  try {
    if (prob == nullptr)
      return fail(out, err_buf, err_buf_size, "prob is null");
    if (pt == nullptr) return fail(out, err_buf, err_buf_size, "pt is null");
    const int32_t n = prob->num_col;
    const int32_t m = prob->num_row;
    if (n <= 0) {
      return fail(out, err_buf, err_buf_size,
                  "num_col must be positive, got " + std::to_string(n));
    }
    if (m < 0) {
      return fail(out, err_buf, err_buf_size,
                  "num_row must be non-negative, got " + std::to_string(m));
    }
    if (prob->sense != 1 && prob->sense != -1) {
      return fail(out, err_buf, err_buf_size,
                  "sense must be +1 (minimize) or -1 (maximize)");
    }
    if (!std::isfinite(prob->offset)) {
      return fail(out, err_buf, err_buf_size, "offset must be finite");
    }
    if (prob->col_cost == nullptr || prob->col_lower == nullptr ||
        prob->col_upper == nullptr || prob->a_start == nullptr) {
      return fail(out, err_buf, err_buf_size,
                  "col_cost, col_lower, col_upper and a_start are required");
    }
    if (m > 0 && (prob->row_lower == nullptr || prob->row_upper == nullptr)) {
      return fail(out, err_buf, err_buf_size,
                  "row_lower and row_upper are required when num_row > 0");
    }
    if (prob->a_start[0] != 0) {
      return fail(out, err_buf, err_buf_size, "a_start[0] must be 0");
    }
    for (int32_t j = 0; j < n; ++j) {
      if (prob->a_start[j] < 0 || prob->a_start[j] > prob->a_start[j + 1]) {
        return fail(out, err_buf, err_buf_size,
                    "a_start must be non-decreasing and non-negative");
      }
      if (!std::isfinite(prob->col_cost[j])) {
        return fail(out, err_buf, err_buf_size,
                    "col_cost contains a non-finite value at index " +
                        std::to_string(j));
      }
      if (!validBoundPair(prob->col_lower[j], prob->col_upper[j])) {
        return fail(out, err_buf, err_buf_size,
                    "invalid column bounds at index " + std::to_string(j));
      }
    }
    const int32_t nnz = prob->a_start[n];
    if (nnz < 0) {
      return fail(out, err_buf, err_buf_size, "a_start[num_col] is negative");
    }
    if (nnz > 0 && (prob->a_index == nullptr || prob->a_value == nullptr)) {
      return fail(out, err_buf, err_buf_size,
                  "a_index and a_value are required when nnz > 0");
    }
    for (int32_t p = 0; p < nnz; ++p) {
      if (prob->a_index[p] < 0 || prob->a_index[p] >= m) {
        return fail(out, err_buf, err_buf_size,
                    "a_index out of range at position " + std::to_string(p));
      }
      if (!std::isfinite(prob->a_value[p])) {
        return fail(out, err_buf, err_buf_size,
                    "a_value contains a non-finite value at position " +
                        std::to_string(p));
      }
    }
    for (int32_t i = 0; i < m; ++i) {
      if (!validBoundPair(prob->row_lower[i], prob->row_upper[i])) {
        return fail(out, err_buf, err_buf_size,
                    "invalid row bounds at index " + std::to_string(i));
      }
    }
    if (pt->primal == nullptr) {
      return fail(out, err_buf, err_buf_size, "pt->primal is null");
    }
    for (int32_t j = 0; j < n; ++j) {
      if (!std::isfinite(pt->primal[j])) {
        return fail(out, err_buf, err_buf_size,
                    "pt->primal contains a non-finite value at index " +
                        std::to_string(j));
      }
    }
    if ((pt->dual == nullptr) != (pt->reduced_cost == nullptr)) {
      return fail(
          out, err_buf, err_buf_size,
          "pt->dual and pt->reduced_cost must both be null or both non-null");
    }
    if (pt->dual != nullptr) {
      for (int32_t i = 0; i < m; ++i) {
        if (!std::isfinite(pt->dual[i])) {
          return fail(out, err_buf, err_buf_size,
                      "pt->dual contains a non-finite value at index " +
                          std::to_string(i));
        }
      }
      for (int32_t j = 0; j < n; ++j) {
        if (!std::isfinite(pt->reduced_cost[j])) {
          return fail(out, err_buf, err_buf_size,
                      "pt->reduced_cost contains a non-finite value at index " +
                          std::to_string(j));
        }
      }
    }
    if (out->primal == nullptr || out->col_status == nullptr) {
      return fail(out, err_buf, err_buf_size,
                  "out->primal and out->col_status are required");
    }

    const double primal_tol = sanitizeTol(pt->primal_tol);
    const double dual_tol = sanitizeTol(pt->dual_tol);
    const int32_t cleanup =
        opts != nullptr ? opts->cleanup : HIGHS_XOVER_CLEANUP_NONE;
    if (cleanup != HIGHS_XOVER_CLEANUP_NONE &&
        cleanup != HIGHS_XOVER_CLEANUP_SIMPLEX) {
      return fail(out, err_buf, err_buf_size,
                  "opts->cleanup must be HIGHS_XOVER_CLEANUP_NONE or "
                  "HIGHS_XOVER_CLEANUP_SIMPLEX");
    }
    const int32_t user_strategy = opts != nullptr ? opts->simplex_strategy : -1;
    if (cleanup == HIGHS_XOVER_CLEANUP_SIMPLEX &&
        user_strategy > static_cast<int32_t>(kSimplexStrategyMax)) {
      return fail(out, err_buf, err_buf_size,
                  "opts->simplex_strategy out of range");
    }
    const double time_limit =
        (opts != nullptr && std::isfinite(opts->time_limit) &&
         opts->time_limit > 0.0)
            ? opts->time_limit
            : kHighsInf;

    HighsLp lp;
    lp.num_col_ = n;
    lp.num_row_ = m;
    lp.sense_ = prob->sense > 0 ? ObjSense::kMinimize : ObjSense::kMaximize;
    lp.offset_ = prob->offset;
    lp.col_cost_.assign(prob->col_cost, prob->col_cost + n);
    lp.col_lower_.assign(prob->col_lower, prob->col_lower + n);
    lp.col_upper_.assign(prob->col_upper, prob->col_upper + n);
    if (m > 0) {
      lp.row_lower_.assign(prob->row_lower, prob->row_lower + m);
      lp.row_upper_.assign(prob->row_upper, prob->row_upper + m);
    }
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = n;
    lp.a_matrix_.num_row_ = m;
    lp.a_matrix_.start_.assign(prob->a_start, prob->a_start + n + 1);
    if (nnz > 0) {
      lp.a_matrix_.index_.assign(prob->a_index, prob->a_index + nnz);
      lp.a_matrix_.value_.assign(prob->a_value, prob->a_value + nnz);
    }

    HighsSolution start;
    start.col_value.assign(pt->primal, pt->primal + n);
    start.value_valid = true;
    if (pt->dual != nullptr) {
      start.row_dual.assign(pt->dual, pt->dual + m);
      start.col_dual.assign(pt->reduced_cost, pt->reduced_cost + n);
      start.dual_valid = true;
    }

    Highs highs;
    highs.setOptionValue("output_flag", false);
    highs.setOptionValue("log_to_console", false);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.setOptionValue("primal_feasibility_tolerance",
                         std::max(primal_tol, kMinimumKktTolerance));
    highs.setOptionValue("dual_feasibility_tolerance",
                         std::max(dual_tol, kMinimumKktTolerance));
    if (time_limit < kHighsInf) highs.setOptionValue("time_limit", time_limit);
    // A warning is not a rejection: HiGHS warns, for example, when it ignores
    // matrix entries of size at most small_matrix_value
    if (highs.passModel(std::move(lp)) == HighsStatus::kError) {
      return fail(out, err_buf, err_buf_size,
                  "HiGHS rejected the LP model (check duplicate indices, "
                  "infinite lower bounds or large values)");
    }

    // The interrupt callbacks of HiGHS reach the push loops of crossover and
    // the simplex iterations
    if (stop.should_stop != nullptr) {
      highs.setCallback([&stop](int, const std::string&,
                                const HighsCallbackOutput*,
                                HighsCallbackInput* data_in, void*) {
        if (stop.poll() && data_in != nullptr) data_in->user_interrupt = true;
      });
      highs.startCallback(kCallbackIpmInterrupt);
      highs.startCallback(kCallbackSimplexInterrupt);
      highs.setOptionValue("simplex_callback_frequency", HighsInt{1});
    }
    // Whether the phase that has just ended was cut short, rather than failed
    auto cutShort = [&](int32_t& status) {
      if (!stop.distinct_status) return false;
      if (stop.stopped)
        status = HIGHS_XOVER_STATUS_STOPPED;
      else if (highs.getModelStatus() == HighsModelStatus::kTimeLimit)
        status = HIGHS_XOVER_STATUS_TIME_LIMIT;
      else
        return false;
      return true;
    };
    auto endWithoutSolution = [&](const int32_t status,
                                  const std::string& phase) {
      out->status = status;
      out->objective = 0.0;
      out->max_primal_violation = 0.0;
      out->max_dual_violation = 0.0;
      out->num_pushes = 0;
      out->num_iterations = 0;
      setError(err_buf, err_buf_size,
               (status == HIGHS_XOVER_STATUS_STOPPED ? "stopped by the caller "
                                                     : "time limit reached ") +
                   phase);
      return status;
    };
    int32_t cut_status = HIGHS_XOVER_STATUS_FAILURE;
    if (stop.poll()) {
      if (stats != nullptr)
        stats->crossover_status = HIGHS_XOVER_STATUS_STOPPED;
      return endWithoutSolution(HIGHS_XOVER_STATUS_STOPPED, "before crossover");
    }

    const auto t_xover = std::chrono::steady_clock::now();
    const HighsStatus xover_status = highs.crossover(start);
    const double xover_time = secondsSince(t_xover);
    if (stats != nullptr) stats->crossover_time = xover_time;
    // If the limit is reached while the starting basis is constructed,
    // crossover fails without a model status
    const bool late_failure = stop.distinct_status &&
                              xover_status == HighsStatus::kError &&
                              xover_time >= time_limit;
    if (cutShort(cut_status) || late_failure) {
      if (!stop.stopped) cut_status = HIGHS_XOVER_STATUS_TIME_LIMIT;
      if (stats != nullptr) stats->crossover_status = cut_status;
      return endWithoutSolution(cut_status, "in crossover");
    }

    auto classify = [&](const HighsModelStatus ms, const double max_primal,
                        const double max_dual) {
      if (ms == HighsModelStatus::kOptimal && max_primal <= primal_tol &&
          max_dual <= dual_tol)
        return HIGHS_XOVER_STATUS_OPTIMAL;
      if (max_primal <= primal_tol)
        return HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL;
      return HIGHS_XOVER_STATUS_FAILURE;
    };

    const bool xover_basic =
        xover_status != HighsStatus::kError &&
        highs.getSolution().value_valid && highs.getBasis().valid &&
        static_cast<int32_t>(highs.getSolution().col_value.size()) == n;
    if (!xover_basic) {
      return fail(out, err_buf, err_buf_size,
                  "IPX crossover failed to produce a basic solution "
                  "(model status " +
                      std::to_string(static_cast<int>(highs.getModelStatus())) +
                      ")");
    }
    out->num_iterations =
        static_cast<int32_t>(highs.getInfo().crossover_iteration_count);
    out->num_pushes =
        static_cast<int32_t>(highs.getInfo().crossover_detail.primal_pushes +
                             highs.getInfo().crossover_detail.dual_pushes);
    const int32_t xover_class = classify(
        highs.getModelStatus(), highs.getInfo().max_primal_infeasibility,
        highs.getInfo().max_dual_infeasibility);
    if (stats != nullptr) {
      stats->crossover_status = xover_class;
      stats->crossover_objective = highs.getInfo().objective_function_value;
      stats->crossover_max_primal_violation =
          highs.getInfo().max_primal_infeasibility;
      stats->crossover_max_dual_violation =
          highs.getInfo().max_dual_infeasibility;
    }

    // Clean-up: HiGHS simplex warm-started from the crossover basis. A
    // first-order (PDLP) point is only approximately complementary, so IPX
    // crossover can end at a vertex whose reduced costs keep the PDLP dual
    // error; IPX's own solve polishes this way after crossover too.
    if (cleanup == HIGHS_XOVER_CLEANUP_SIMPLEX &&
        xover_class != HIGHS_XOVER_STATUS_OPTIMAL) {
      if (stop.poll())
        return endWithoutSolution(HIGHS_XOVER_STATUS_STOPPED,
                                  "before the clean-up");
      if (stop.distinct_status && time_limit <= xover_time)
        return endWithoutSolution(HIGHS_XOVER_STATUS_TIME_LIMIT,
                                  "before the clean-up");
      // Automatic = primal simplex: the crossover basis is close to primal
      // feasible (IPX keeps x near the input point) but rarely dual feasible,
      // so dual simplex would need its own phase 1. On the PDLP points we
      // measured it was faster than dual simplex from the same basis, or on
      // par, also when the basis is primal infeasible.
      const int32_t strategy =
          user_strategy >= 0 ? user_strategy
                             : static_cast<int32_t>(kSimplexStrategyPrimal);
      const HighsBasis xover_basis = highs.getBasis();
      highs.setOptionValue("solver", kSimplexString);
      highs.setOptionValue("simplex_strategy", static_cast<HighsInt>(strategy));
      if (time_limit < kHighsInf)
        highs.setOptionValue("time_limit",
                             std::max(time_limit - xover_time, 1e-3));
      if (highs.setBasis(xover_basis) != HighsStatus::kOk) {
        return fail(out, err_buf, err_buf_size,
                    "HiGHS rejected the crossover basis for clean-up");
      }
      const auto t_clean = std::chrono::steady_clock::now();
      const HighsStatus run_status = highs.run();
      const double clean_time = secondsSince(t_clean);
      if (stats != nullptr) {
        stats->cleanup_run = 1;
        stats->cleanup_strategy = strategy;
        stats->cleanup_time = clean_time;
        stats->cleanup_iterations =
            static_cast<int32_t>(highs.getInfo().simplex_iteration_count);
      }
      if (cutShort(cut_status))
        return endWithoutSolution(cut_status, "in the clean-up");
      if (run_status == HighsStatus::kError ||
          !highs.getSolution().value_valid || !highs.getBasis().valid) {
        return fail(
            out, err_buf, err_buf_size,
            "simplex clean-up from the crossover basis failed "
            "(model status " +
                std::to_string(static_cast<int>(highs.getModelStatus())) + ")");
      }
    }

    const HighsModelStatus model_status = highs.getModelStatus();
    const HighsInfo& info = highs.getInfo();
    const HighsSolution& sol = highs.getSolution();
    const HighsBasis& basis = highs.getBasis();

    out->max_primal_violation = info.max_primal_infeasibility;
    out->max_dual_violation = info.max_dual_infeasibility;
    out->objective = info.objective_function_value;

    std::vector<double> reduced_cost = sol.col_dual;
    if (highs.getLp().a_matrix_.numNz() != nnz)
      restoreIgnoredEntries(*prob, sol, basis, reduced_cost, *out);

    const int32_t status = classify(model_status, out->max_primal_violation,
                                    out->max_dual_violation);
    if (status == HIGHS_XOVER_STATUS_FAILURE) {
      return fail(
          out, err_buf, err_buf_size,
          "crossover result violates primal feasibility (max violation " +
              std::to_string(out->max_primal_violation) + " > " +
              std::to_string(primal_tol) + ")");
    }

    std::copy(sol.col_value.begin(), sol.col_value.end(), out->primal);
    if (out->dual != nullptr && static_cast<int32_t>(sol.row_dual.size()) == m)
      std::copy(sol.row_dual.begin(), sol.row_dual.end(), out->dual);
    if (out->reduced_cost != nullptr &&
        static_cast<int32_t>(reduced_cost.size()) == n)
      std::copy(reduced_cost.begin(), reduced_cost.end(), out->reduced_cost);
    for (int32_t j = 0; j < n; ++j)
      out->col_status[j] = static_cast<int32_t>(basis.col_status[j]);
    if (out->row_status != nullptr &&
        static_cast<int32_t>(basis.row_status.size()) == m) {
      for (int32_t i = 0; i < m; ++i)
        out->row_status[i] = static_cast<int32_t>(basis.row_status[i]);
    }
    out->status = status;
    return status;
  } catch (const std::exception& e) {
    return fail(out, err_buf, err_buf_size,
                std::string("exception in highs_xover_compute: ") + e.what());
  } catch (...) {
    return fail(out, err_buf, err_buf_size,
                "unknown exception in highs_xover_compute");
  }
}

}  // namespace
