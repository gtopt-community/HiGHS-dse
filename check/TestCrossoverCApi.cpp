#include <cmath>
#include <cstring>
#include <vector>

#include "Highs.h"
#include "catch.hpp"
#include "lp_data/HighsCrossoverCApi.h"

namespace {

struct XoverFixture {
  HighsXoverProblem prob{};
  std::vector<double> cost;
  std::vector<double> col_lb, col_ub, row_lb, row_ub;
  std::vector<int32_t> a_start, a_index;
  std::vector<double> a_value;

  explicit XoverFixture(int32_t sense) {
    // maximize 3*x0 + 3*x1 (or minimize its negation)
    // s.t. x0 + x1 + x2 <= 4
    //      x0 + 2*x1     <= 6
    //      x0 - x1 + x3  = 2
    //      x1      + x4  = 2
    //      x2      + x5  = 1
    // 0 <= x0 <= 3, 0 <= x1 <= 4, 0 <= x2 <= 1, x3..x5 >= 0.
    // Dual-degenerate LP: the optimal face is the segment between the
    // degenerate vertices (3, 1, 0, 0, 1, 1) and (2, 2, 0, 0, 0, 1), with
    // x0 at its upper bound / rows 0, 1, 2, 3 and x2 at its lower bound.
    const double inf = kHighsInf;
    cost = {-3, -3, 0, 0, 0, 0};
    if (sense < 0)
      for (double& c : cost) c = -c;
    col_lb = {0, 0, 0, 0, 0, 0};
    col_ub = {3, 4, 1, inf, inf, inf};
    row_lb = {-inf, -inf, 2, 2, 1};
    row_ub = {4, 6, 2, 2, 1};
    a_start = {0, 3, 7, 9, 10, 11, 12};
    a_index = {0, 1, 2, 0, 1, 2, 3, 0, 4, 2, 3, 4};
    a_value = {1, 1, 1, 1, 2, -1, 1, 1, 1, 1, 1, 1};

    prob.num_col = 6;
    prob.num_row = 5;
    prob.col_cost = cost.data();
    prob.col_lower = col_lb.data();
    prob.col_upper = col_ub.data();
    prob.row_lower = row_lb.data();
    prob.row_upper = row_ub.data();
    prob.a_start = a_start.data();
    prob.a_index = a_index.data();
    prob.a_value = a_value.data();
    prob.sense = sense;
    prob.offset = 2.5;
  }
};

HighsLp toHighsLp(const HighsXoverProblem& p) {
  HighsLp lp;
  lp.num_col_ = p.num_col;
  lp.num_row_ = p.num_row;
  lp.sense_ = p.sense > 0 ? ObjSense::kMinimize : ObjSense::kMaximize;
  lp.offset_ = p.offset;
  lp.col_cost_.assign(p.col_cost, p.col_cost + p.num_col);
  lp.col_lower_.assign(p.col_lower, p.col_lower + p.num_col);
  lp.col_upper_.assign(p.col_upper, p.col_upper + p.num_col);
  lp.row_lower_.assign(p.row_lower, p.row_lower + p.num_row);
  lp.row_upper_.assign(p.row_upper, p.row_upper + p.num_row);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_.assign(p.a_start, p.a_start + p.num_col + 1);
  lp.a_matrix_.index_.assign(p.a_index, p.a_index + p.a_start[p.num_col]);
  lp.a_matrix_.value_.assign(p.a_value, p.a_value + p.a_start[p.num_col]);
  return lp;
}

void checkBasicVertex(const HighsXoverProblem& prob, const HighsXoverPoint& pt,
                      double expected_obj, bool with_duals,
                      bool expect_optimal) {
  std::vector<double> primal(prob.num_col, -999.0);
  std::vector<double> dual(prob.num_row, -999.0);
  std::vector<double> rc(prob.num_col, -999.0);
  std::vector<int32_t> col_status(prob.num_col, -1);
  std::vector<int32_t> row_status(prob.num_row, -1);

  HighsXoverResult out{};
  out.primal = primal.data();
  out.dual = dual.data();
  out.reduced_cost = rc.data();
  out.col_status = col_status.data();
  out.row_status = row_status.data();

  char err[512];
  const int32_t rc_call =
      highs_xover_compute(&prob, &pt, &out, err, sizeof(err));
  INFO("err = " << err << " obj = " << out.objective << " expected = "
                << expected_obj << " pv = " << out.max_primal_violation
                << " dv = " << out.max_dual_violation << " pushes = "
                << out.num_pushes << " iters = " << out.num_iterations);
  const int32_t expected_status = expect_optimal
                                      ? HIGHS_XOVER_STATUS_OPTIMAL
                                      : HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL;
  REQUIRE(rc_call == expected_status);
  REQUIRE(out.status == expected_status);
  if (expect_optimal) {
    REQUIRE(std::fabs(out.objective - expected_obj) < 1e-7);
    REQUIRE(out.max_dual_violation <= pt.dual_tol);
  } else {
    if (prob.sense > 0)
      REQUIRE(out.objective >= expected_obj - 1e-7);
    else
      REQUIRE(out.objective <= expected_obj + 1e-7);
  }
  REQUIRE(out.max_primal_violation <= pt.primal_tol);
  REQUIRE(out.num_pushes >= 0);
  REQUIRE(out.num_iterations >= 0);
  REQUIRE(out.num_iterations <= out.num_pushes);

  int num_basic = 0;
  for (int32_t j = 0; j < prob.num_col; ++j) {
    REQUIRE(col_status[j] >= 0);
    REQUIRE(col_status[j] <= 3);
    if (col_status[j] == 1) num_basic++;
    if (col_status[j] == 0)
      REQUIRE(std::fabs(primal[j] - prob.col_lower[j]) < 1e-9);
    else if (col_status[j] == 2)
      REQUIRE(std::fabs(primal[j] - prob.col_upper[j]) < 1e-9);
    else if (col_status[j] == 3)
      REQUIRE(std::fabs(primal[j]) < 1e-9);
    REQUIRE(std::isfinite(rc[j]));
  }
  for (int32_t i = 0; i < prob.num_row; ++i) {
    REQUIRE(row_status[i] >= 0);
    REQUIRE(row_status[i] <= 3);
    if (row_status[i] == 1) num_basic++;
    REQUIRE(std::isfinite(dual[i]));
  }
  (void)with_duals;
  REQUIRE(num_basic == prob.num_row);
}

}  // namespace

TEST_CASE("crossover-c-api-metadata", "[highs_crossover_c_api]") {
  REQUIRE(highs_xover_abi_version() == HIGHS_XOVER_ABI_VERSION);
  const char* info = highs_xover_build_info();
  REQUIRE(info != nullptr);
  REQUIRE(std::string(info).find("gtopt-1.16.1-dse.3") != std::string::npos);
  REQUIRE(std::string(info).find("IPX") != std::string::npos);
}

TEST_CASE("crossover-c-api-interior-degenerate", "[highs_crossover_c_api]") {
  for (int32_t sense : {+1, -1}) {
    XoverFixture f(sense);
    Highs h;
    h.setOptionValue("output_flag", false);
    REQUIRE(h.passModel(toHighsLp(f.prob)) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const double opt_obj = h.getObjectiveValue();
    REQUIRE(std::fabs(opt_obj - (sense > 0 ? -9.5 : 14.5)) < 1e-7);

    // Strictly feasible but suboptimal interior point with no duals:
    // crossover returns a feasible basic vertex (status 1), not the optimum.
    const std::vector<double> interior = {1.5, 1.0, 0.5, 1.5, 1.0, 0.5};
    HighsXoverPoint pt{};
    pt.primal = interior.data();
    pt.primal_tol = 1e-7;
    pt.dual_tol = 1e-7;
    checkBasicVertex(f.prob, pt, opt_obj, false, false);

    // Genuine optimal IPM interior point (primal + dual + reduced costs),
    // no crossover: crossover reaches the optimal basic vertex (status 0).
    Highs ipm;
    ipm.setOptionValue("output_flag", false);
    ipm.setOptionValue("solver", kIpxString);
    ipm.setOptionValue("run_crossover", kHighsOffString);
    REQUIRE(ipm.passModel(toHighsLp(f.prob)) == HighsStatus::kOk);
    REQUIRE(ipm.run() == HighsStatus::kOk);
    const HighsSolution ipm_sol = ipm.getSolution();
    REQUIRE(ipm_sol.value_valid);
    REQUIRE(ipm_sol.dual_valid);
    pt.primal = ipm_sol.col_value.data();
    pt.dual = ipm_sol.row_dual.data();
    pt.reduced_cost = ipm_sol.col_dual.data();
    checkBasicVertex(f.prob, pt, opt_obj, true, true);

    // Primal-only crossover from the interior optimal point: reaches a
    // primal-feasible optimal vertex (status 1 if the crashed basis keeps a
    // degenerate zero-valued slack basic, leaving its duals dual-infeasible).
    pt.dual = nullptr;
    pt.reduced_cost = nullptr;
    std::vector<double> p_out(6);
    std::vector<int32_t> cs_out(6), rs_out(5);
    HighsXoverResult p_res{};
    p_res.primal = p_out.data();
    p_res.col_status = cs_out.data();
    p_res.row_status = rs_out.data();
    char p_err[256];
    const int32_t p_rc =
        highs_xover_compute(&f.prob, &pt, &p_res, p_err, sizeof(p_err));
    INFO("primal-only err = " << p_err << " obj = " << p_res.objective
                              << " dv = " << p_res.max_dual_violation);
    REQUIRE((p_rc == HIGHS_XOVER_STATUS_OPTIMAL ||
             p_rc == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL));
    REQUIRE(p_res.max_primal_violation <= pt.primal_tol);
    REQUIRE(std::fabs(p_res.objective - opt_obj) < 1e-6);
    int p_basic = 0;
    for (int j = 0; j < 6; ++j)
      if (cs_out[j] == 1) p_basic++;
    for (int i = 0; i < 5; ++i)
      if (rs_out[i] == 1) p_basic++;
    REQUIRE(p_basic == f.prob.num_row);
  }
}

TEST_CASE("crossover-c-api-validation", "[highs_crossover_c_api]") {
  XoverFixture f(+1);
  const std::vector<double> interior = {1.5, 1.0, 0.5, 1.5, 1.0, 0.5};
  HighsXoverPoint pt{};
  pt.primal = interior.data();
  pt.primal_tol = 1e-7;
  pt.dual_tol = 1e-7;

  std::vector<double> primal(6);
  std::vector<int32_t> col_status(6);
  HighsXoverResult out{};
  out.primal = primal.data();
  out.col_status = col_status.data();
  char err[256];

  REQUIRE(highs_xover_compute(nullptr, &pt, &out, err, sizeof(err)) ==
          HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(out.status == HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(std::strlen(err) > 0);
  REQUIRE(highs_xover_compute(&f.prob, nullptr, &out, err, sizeof(err)) ==
          HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(highs_xover_compute(&f.prob, &pt, nullptr, err, sizeof(err)) ==
          HIGHS_XOVER_STATUS_FAILURE);

  // Only one of dual / reduced_cost supplied -> rejected.
  pt.dual = interior.data();
  REQUIRE(highs_xover_compute(&f.prob, &pt, &out, err, sizeof(err)) ==
          HIGHS_XOVER_STATUS_FAILURE);
  pt.dual = nullptr;

  // Out-of-range CSC row index -> rejected.
  std::vector<int32_t> bad_index = f.a_index;
  bad_index[0] = f.prob.num_row;
  const int32_t* saved_index = f.prob.a_index;
  f.prob.a_index = bad_index.data();
  REQUIRE(highs_xover_compute(&f.prob, &pt, &out, err, sizeof(err)) ==
          HIGHS_XOVER_STATUS_FAILURE);
  f.prob.a_index = saved_index;

  // Lower bound > upper bound -> rejected.
  f.col_ub[0] = -1.0;
  REQUIRE(highs_xover_compute(&f.prob, &pt, &out, err, sizeof(err)) ==
          HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(std::strlen(err) > 0);
  f.col_ub[0] = 3.0;

  // Non-finite primal -> rejected; tiny err_buf is always NUL-terminated.
  std::vector<double> bad_primal = interior;
  bad_primal[2] = std::nan("");
  pt.primal = bad_primal.data();
  char tiny[4] = {'x', 'x', 'x', 'x'};
  REQUIRE(highs_xover_compute(&f.prob, &pt, &out, tiny, sizeof(tiny)) ==
          HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(tiny[3] == '\0');
}
