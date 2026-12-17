/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "lp_data/HighsCrossoverCApi.h"

#include <algorithm>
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
#include "lp_data/HighsInfo.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsSolution.h"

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

}  // namespace

uint32_t highs_xover_abi_version(void) { return HIGHS_XOVER_ABI_VERSION; }

const char* highs_xover_build_info(void) {
  return "gtopt-" HIGHS_XOVER_STRINGIFY(HIGHS_VERSION_MAJOR) "." HIGHS_XOVER_STRINGIFY(
      HIGHS_VERSION_MINOR) "." HIGHS_XOVER_STRINGIFY(
      HIGHS_VERSION_PATCH) "-dse.3 " HIGHS_GITHASH " IPX"
#ifdef HIPO
      "+HiPO"
#endif
      ;
}

int32_t highs_xover_compute(const HighsXoverProblem* prob,
                            const HighsXoverPoint* pt, HighsXoverResult* out,
                            char* err_buf, int32_t err_buf_size) {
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
    if (highs.passModel(std::move(lp)) != HighsStatus::kOk) {
      return fail(out, err_buf, err_buf_size,
                  "HiGHS rejected the LP model (check duplicate indices, "
                  "infinite lower bounds or large values)");
    }

    const HighsStatus xover_status = highs.crossover(start);
    const HighsModelStatus model_status = highs.getModelStatus();
    const HighsInfo& info = highs.getInfo();
    const HighsSolution& sol = highs.getSolution();
    const HighsBasis& basis = highs.getBasis();

    if (xover_status == HighsStatus::kError || !sol.value_valid ||
        !basis.valid || static_cast<int32_t>(sol.col_value.size()) != n) {
      return fail(out, err_buf, err_buf_size,
                  "IPX crossover failed to produce a basic solution "
                  "(model status " +
                      std::to_string(static_cast<int>(model_status)) + ")");
    }

    out->max_primal_violation = info.max_primal_infeasibility;
    out->max_dual_violation = info.max_dual_infeasibility;
    out->objective = info.objective_function_value;
    out->num_iterations = static_cast<int32_t>(info.crossover_iteration_count);
    out->num_pushes = static_cast<int32_t>(info.crossover_detail.primal_pushes +
                                           info.crossover_detail.dual_pushes);

    int32_t status = HIGHS_XOVER_STATUS_FAILURE;
    if (model_status == HighsModelStatus::kOptimal &&
        out->max_primal_violation <= primal_tol &&
        out->max_dual_violation <= dual_tol) {
      status = HIGHS_XOVER_STATUS_OPTIMAL;
    } else if (out->max_primal_violation <= primal_tol) {
      status = HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL;
    } else {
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
        static_cast<int32_t>(sol.col_dual.size()) == n)
      std::copy(sol.col_dual.begin(), sol.col_dual.end(), out->reduced_cost);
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
