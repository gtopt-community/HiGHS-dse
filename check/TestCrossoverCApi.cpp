#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "lp_data/HighsCrossoverCApi.h"
#include "lp_data/HighsForkRelease.h"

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
  // The fork release comes first; the git hash that follows can be a tag
  // name too, so a match anywhere else proves nothing
  const std::string release = std::string("gtopt-1.16.1-") + HIGHS_FORK_RELEASE;
  REQUIRE(std::string(info).rfind(release + " ", 0) == 0);
  // README.md names the release in its title
  std::ifstream readme(std::string(HIGHS_DIR) + "/README.md");
  std::string title;
  REQUIRE(std::getline(readme, title));
  REQUIRE(title.find("(" + release + ")") != std::string::npos);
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

namespace {

struct XoverBuffers {
  std::vector<double> primal, dual, rc;
  std::vector<int32_t> col_status, row_status;
  HighsXoverResult out{};
  explicit XoverBuffers(const HighsXoverProblem& p)
      : primal(p.num_col),
        dual(p.num_row),
        rc(p.num_col),
        col_status(p.num_col),
        row_status(p.num_row) {
    out.primal = primal.data();
    out.dual = dual.data();
    out.reduced_cost = rc.data();
    out.col_status = col_status.data();
    out.row_status = row_status.data();
  }
  int numBasic() const {
    int k = 0;
    for (const int32_t s : col_status) k += s == 1;
    for (const int32_t s : row_status) k += s == 1;
    return k;
  }
};

}  // namespace

TEST_CASE("crossover-c-api-v2-revision", "[highs_crossover_c_api]") {
  REQUIRE(highs_xover_abi_revision() == HIGHS_XOVER_ABI_REVISION);
  REQUIRE(highs_xover_abi_revision() >= 2);
  REQUIRE(highs_xover_abi_version() == 1);
}

TEST_CASE("crossover-c-api-v2-simplex-cleanup", "[highs_crossover_c_api]") {
  for (int32_t sense : {+1, -1}) {
    XoverFixture f(sense);
    const double opt_obj = sense > 0 ? -9.5 : 14.5;
    // Strictly interior, suboptimal point without duals: IPX crossover stops
    // at a primal-feasible vertex (status 1, the revision-1 result).
    const std::vector<double> interior = {1.5, 1.0, 0.5, 1.5, 1.0, 0.5};
    HighsXoverPoint pt{};
    pt.primal = interior.data();
    pt.primal_tol = 1e-7;
    pt.dual_tol = 1e-7;
    char err[512];

    // opts == NULL and cleanup NONE reproduce highs_xover_compute.
    {
      XoverBuffers v1(f.prob), v2(f.prob), v2n(f.prob);
      const int32_t rc1 =
          highs_xover_compute(&f.prob, &pt, &v1.out, err, sizeof(err));
      HighsXoverStats st{};
      const int32_t rc2 = highs_xover_compute_v2(&f.prob, &pt, nullptr, &v2.out,
                                                 &st, err, sizeof(err));
      HighsXoverOptions none{};
      none.cleanup = HIGHS_XOVER_CLEANUP_NONE;
      none.simplex_strategy = -1;
      const int32_t rc3 = highs_xover_compute_v2(&f.prob, &pt, &none, &v2n.out,
                                                 nullptr, err, sizeof(err));
      REQUIRE(rc1 == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL);
      REQUIRE(rc2 == rc1);
      REQUIRE(rc3 == rc1);
      REQUIRE(v2.out.objective == v1.out.objective);
      REQUIRE(v2n.out.objective == v1.out.objective);
      REQUIRE(v2.primal == v1.primal);
      REQUIRE(v2.col_status == v1.col_status);
      REQUIRE(st.crossover_status == rc1);
      REQUIRE(st.cleanup_run == 0);
      REQUIRE(st.cleanup_strategy == -1);
      REQUIRE(st.cleanup_iterations == 0);
      REQUIRE(st.crossover_time >= 0.0);
    }

    // Simplex clean-up from the crossover basis reaches the optimum; the
    // automatic strategy is primal simplex.
    for (const int32_t strategy : {-1, 1, 4}) {
      XoverBuffers b(f.prob);
      HighsXoverOptions opts{};
      opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
      opts.simplex_strategy = strategy;
      HighsXoverStats st{};
      const int32_t rc = highs_xover_compute_v2(&f.prob, &pt, &opts, &b.out,
                                                &st, err, sizeof(err));
      INFO("strategy " << strategy << " err = " << err
                       << " obj = " << b.out.objective
                       << " dv = " << b.out.max_dual_violation);
      REQUIRE(rc == HIGHS_XOVER_STATUS_OPTIMAL);
      REQUIRE(b.out.status == HIGHS_XOVER_STATUS_OPTIMAL);
      REQUIRE(std::fabs(b.out.objective - opt_obj) < 1e-7);
      REQUIRE(b.out.max_primal_violation <= pt.primal_tol);
      REQUIRE(b.out.max_dual_violation <= pt.dual_tol);
      REQUIRE(b.numBasic() == f.prob.num_row);
      REQUIRE(st.crossover_status == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL);
      REQUIRE(st.cleanup_run == 1);
      REQUIRE(st.cleanup_strategy == (strategy < 0 ? 4 : strategy));
      REQUIRE(st.cleanup_iterations >= 1);
      REQUIRE(st.crossover_max_dual_violation > pt.dual_tol);
      // Duals of the optimum: c - A^T y = reduced cost.
      for (int32_t j = 0; j < f.prob.num_col; ++j) {
        double aty = 0;
        for (int32_t p = f.a_start[j]; p < f.a_start[j + 1]; ++p)
          aty += f.a_value[p] * b.dual[f.a_index[p]];
        REQUIRE(std::fabs(f.cost[j] - aty - b.rc[j]) < 1e-9);
      }
    }

    // An already optimal crossover result skips the clean-up.
    {
      Highs ipm;
      ipm.setOptionValue("output_flag", false);
      ipm.setOptionValue("solver", kIpxString);
      ipm.setOptionValue("run_crossover", kHighsOffString);
      REQUIRE(ipm.passModel(toHighsLp(f.prob)) == HighsStatus::kOk);
      REQUIRE(ipm.run() == HighsStatus::kOk);
      const HighsSolution ipm_sol = ipm.getSolution();
      HighsXoverPoint ipt = pt;
      ipt.primal = ipm_sol.col_value.data();
      ipt.dual = ipm_sol.row_dual.data();
      ipt.reduced_cost = ipm_sol.col_dual.data();
      XoverBuffers b(f.prob);
      HighsXoverOptions opts{};
      opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
      opts.simplex_strategy = -1;
      HighsXoverStats st{};
      REQUIRE(highs_xover_compute_v2(&f.prob, &ipt, &opts, &b.out, &st, err,
                                     sizeof(err)) ==
              HIGHS_XOVER_STATUS_OPTIMAL);
      REQUIRE(st.crossover_status == HIGHS_XOVER_STATUS_OPTIMAL);
      REQUIRE(st.cleanup_run == 0);
      REQUIRE(std::fabs(b.out.objective - opt_obj) < 1e-7);
    }
  }
}

TEST_CASE("crossover-c-api-v2-cleanup-primal-infeasible",
          "[highs_crossover_c_api]") {
  // A point far outside the feasible region (rows 0, 1 and 4 violated):
  // revision 1 rejects the primal-infeasible crossover vertex (status 2),
  // the clean-up repairs it from that basis.
  XoverFixture f(+1);
  const std::vector<double> outside = {3.0, 4.0, 1.0, 0.0, 0.0, 0.0};
  HighsXoverPoint pt{};
  pt.primal = outside.data();
  pt.primal_tol = 1e-7;
  pt.dual_tol = 1e-7;
  char err[512];
  XoverBuffers v1(f.prob);
  HighsXoverStats st1{};
  const int32_t rc1 = highs_xover_compute_v2(&f.prob, &pt, nullptr, &v1.out,
                                             &st1, err, sizeof(err));
  INFO("v1 err = " << err << " pv = " << v1.out.max_primal_violation);
  REQUIRE(st1.cleanup_run == 0);
  XoverBuffers b(f.prob);
  HighsXoverOptions opts{};
  opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
  opts.simplex_strategy = -1;
  HighsXoverStats st{};
  const int32_t rc = highs_xover_compute_v2(&f.prob, &pt, &opts, &b.out, &st,
                                            err, sizeof(err));
  INFO("v2 err = " << err << " obj = " << b.out.objective
                   << " xstat = " << st.crossover_status);
  REQUIRE(rc == HIGHS_XOVER_STATUS_OPTIMAL);
  REQUIRE(std::fabs(b.out.objective - (-9.5)) < 1e-7);
  REQUIRE(b.numBasic() == f.prob.num_row);
  if (rc1 == HIGHS_XOVER_STATUS_FAILURE) {
    REQUIRE(st.crossover_status == HIGHS_XOVER_STATUS_FAILURE);
    REQUIRE(st.cleanup_run == 1);
  }
}

TEST_CASE("crossover-c-api-v2-validation", "[highs_crossover_c_api]") {
  XoverFixture f(+1);
  const std::vector<double> interior = {1.5, 1.0, 0.5, 1.5, 1.0, 0.5};
  HighsXoverPoint pt{};
  pt.primal = interior.data();
  char err[256];
  XoverBuffers b(f.prob);
  HighsXoverOptions opts{};
  opts.cleanup = 7;
  REQUIRE(highs_xover_compute_v2(&f.prob, &pt, &opts, &b.out, nullptr, err,
                                 sizeof(err)) == HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(std::strlen(err) > 0);
  opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
  opts.simplex_strategy = 99;
  REQUIRE(highs_xover_compute_v2(&f.prob, &pt, &opts, &b.out, nullptr, err,
                                 sizeof(err)) == HIGHS_XOVER_STATUS_FAILURE);
  // Stats are reset even on failure.
  HighsXoverStats st{};
  st.cleanup_run = 5;
  REQUIRE(highs_xover_compute_v2(nullptr, &pt, &opts, &b.out, &st, err,
                                 sizeof(err)) == HIGHS_XOVER_STATUS_FAILURE);
  REQUIRE(st.cleanup_run == 0);
  REQUIRE(st.crossover_status == HIGHS_XOVER_STATUS_FAILURE);
  // A time limit is accepted (generous: the LP is tiny).
  opts.simplex_strategy = -1;
  opts.time_limit = 60.0;
  REQUIRE(highs_xover_compute_v2(&f.prob, &pt, &opts, &b.out, nullptr, err,
                                 sizeof(err)) == HIGHS_XOVER_STATUS_OPTIMAL);
}

TEST_CASE("crossover-c-api-tiny-coefficient", "[highs_crossover_c_api]") {
  // HiGHS ignores matrix entries of size at most 1e-9 with a warning, which is
  // not a reason to refuse the LP
  // min x0 + 2 x1 + x2 s.t. x0 + x1 + 1e-10 x2 >= 1, 0 <= x <= 10
  const std::vector<double> cost = {1, 2, 1};
  const std::vector<double> col_lower = {0, 0, 0};
  const std::vector<double> col_upper = {10, 10, 10};
  const std::vector<double> row_lower = {1};
  const std::vector<double> row_upper = {kHighsInf};
  const std::vector<int32_t> a_start = {0, 1, 2, 3};
  const std::vector<int32_t> a_index = {0, 0, 0};
  std::vector<double> a_value = {1, 1, 1e-10};
  HighsXoverProblem prob{};
  prob.num_col = 3;
  prob.num_row = 1;
  prob.col_cost = cost.data();
  prob.col_lower = col_lower.data();
  prob.col_upper = col_upper.data();
  prob.row_lower = row_lower.data();
  prob.row_upper = row_upper.data();
  prob.a_start = a_start.data();
  prob.a_index = a_index.data();
  prob.a_value = a_value.data();
  prob.sense = 1;
  const std::vector<double> primal = {0.9, 0.1, 0.1};
  HighsXoverPoint pt{};
  pt.primal = primal.data();
  for (const double tiny : {1e-10, 1e-9, -1e-10}) {
    CAPTURE(tiny);
    a_value[2] = tiny;
    XoverBuffers b(prob);
    HighsXoverOptions opts{};
    opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
    opts.simplex_strategy = -1;
    char err[256];
    const int32_t status = highs_xover_compute_v2(&prob, &pt, &opts, &b.out,
                                                  nullptr, err, sizeof(err));
    INFO("err = " << err);
    REQUIRE(status == HIGHS_XOVER_STATUS_OPTIMAL);
    REQUIRE(b.numBasic() == 1);
    REQUIRE(std::fabs(b.out.objective - 1) < 1e-7);
    // The reduced costs are those of the LP with all its entries
    for (int32_t j = 0; j < 3; ++j)
      REQUIRE(std::fabs(cost[j] - a_value[j] * b.dual[0] - b.rc[j]) < 1e-14);
  }
}

TEST_CASE("crossover-c-api-tiny-coefficient-matters",
          "[highs_crossover_c_api]") {
  // The ignored entry changes the activity of the row by 1e-3, or a reduced
  // cost by 1e-3, so the status must not hide it
  const std::vector<int32_t> a_start = {0, 1, 2};
  const std::vector<int32_t> a_index = {0, 0};
  const std::vector<double> a_value = {1, -1e-9};
  const std::vector<double> col_lower = {0, 0};
  const std::vector<double> row_lower = {1};
  const std::vector<double> row_upper = {kHighsInf};
  HighsXoverProblem prob{};
  prob.num_col = 2;
  prob.num_row = 1;
  prob.col_lower = col_lower.data();
  prob.row_lower = row_lower.data();
  prob.row_upper = row_upper.data();
  prob.a_start = a_start.data();
  prob.a_index = a_index.data();
  prob.a_value = a_value.data();
  prob.sense = 1;
  HighsXoverOptions opts{};
  opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
  opts.simplex_strategy = -1;
  char err[256];
  {
    // min x0 - x1 s.t. x0 - 1e-9 x1 >= 1, x1 <= 1e6
    const std::vector<double> cost = {1, -1};
    const std::vector<double> col_upper = {10, 1e6};
    const std::vector<double> primal = {1, 1e6};
    prob.col_cost = cost.data();
    prob.col_upper = col_upper.data();
    HighsXoverPoint pt{};
    pt.primal = primal.data();
    XoverBuffers b(prob);
    const int32_t status = highs_xover_compute_v2(&prob, &pt, &opts, &b.out,
                                                  nullptr, err, sizeof(err));
    INFO("err = " << err);
    REQUIRE(status == HIGHS_XOVER_STATUS_FAILURE);
    REQUIRE(std::string(err).find("rejected") == std::string::npos);
    REQUIRE(std::fabs(b.out.max_primal_violation - 1e-3) < 1e-9);
  }
  {
    // min 1e6 x0 - 1e-4 x1 s.t. x0 - 1e-9 x1 >= 1: the reduced cost of x1 is
    // -1e-4 without the entry, so x1 is at its upper bound, and 9e-4 with it
    const std::vector<double> cost = {1e6, -1e-4};
    const std::vector<double> col_upper = {10, 1};
    const std::vector<double> primal = {1, 1};
    prob.col_cost = cost.data();
    prob.col_upper = col_upper.data();
    HighsXoverPoint pt{};
    pt.primal = primal.data();
    XoverBuffers b(prob);
    const int32_t status = highs_xover_compute_v2(&prob, &pt, &opts, &b.out,
                                                  nullptr, err, sizeof(err));
    INFO("err = " << err);
    REQUIRE(status == HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL);
    REQUIRE(std::fabs(b.rc[1] - 9e-4) < 1e-9);
    REQUIRE(std::fabs(b.out.max_dual_violation - 9e-4) < 1e-9);
  }
}

namespace {

// A transportation LP with num_source * num_sink columns, all of them strictly
// between their bounds in the point, so that crossover has many pushes and, as
// there are no duals, the clean-up many iterations
struct TransportFixture {
  int32_t num_source = 12, num_sink = 15;
  std::vector<double> cost, col_lb, col_ub, row_lb, row_ub, a_value, primal;
  std::vector<int32_t> a_start{0}, a_index;
  HighsXoverProblem prob{};
  HighsXoverPoint pt{};
  TransportFixture() {
    const int32_t num_col = num_source * num_sink;
    for (int32_t j = 0; j < num_col; ++j) {
      cost.push_back(1 + (j * 37 + (j / num_sink) * 11) % 101);
      col_lb.push_back(0);
      col_ub.push_back(kHighsInf);
      primal.push_back(1);
      a_index.push_back(j / num_sink);
      a_index.push_back(num_source + j % num_sink);
      a_value.push_back(1);
      a_value.push_back(1);
      a_start.push_back(static_cast<int32_t>(a_index.size()));
    }
    row_lb.assign(num_source, num_sink);
    row_lb.insert(row_lb.end(), num_sink, num_source);
    row_ub = row_lb;
    prob.num_col = num_col;
    prob.num_row = num_source + num_sink;
    prob.col_cost = cost.data();
    prob.col_lower = col_lb.data();
    prob.col_upper = col_ub.data();
    prob.row_lower = row_lb.data();
    prob.row_upper = row_ub.data();
    prob.a_start = a_start.data();
    prob.a_index = a_index.data();
    prob.a_value = a_value.data();
    prob.sense = 1;
    pt.primal = primal.data();
  }
};

struct StopAfter {
  int calls = 0;
  int stop_at = 0;  // stop in this call, counted from 1; 0 = never
  static int32_t poll(void* user_data) {
    StopAfter& self = *static_cast<StopAfter*>(user_data);
    ++self.calls;
    return self.stop_at > 0 && self.calls >= self.stop_at ? 1 : 0;
  }
};

HighsXoverOptions cleanupOptions() {
  HighsXoverOptions opts{};
  opts.cleanup = HIGHS_XOVER_CLEANUP_SIMPLEX;
  opts.simplex_strategy = -1;
  return opts;
}

// The buffers still hold what the caller put in them
void fillBuffers(XoverBuffers& b) {
  std::fill(b.primal.begin(), b.primal.end(), -999.0);
  std::fill(b.dual.begin(), b.dual.end(), -999.0);
  std::fill(b.rc.begin(), b.rc.end(), -999.0);
  std::fill(b.col_status.begin(), b.col_status.end(), -1);
  std::fill(b.row_status.begin(), b.row_status.end(), -1);
}

void requireNoSolution(const XoverBuffers& b, const int32_t status) {
  REQUIRE(b.out.status == status);
  for (const double v : b.primal) REQUIRE(v == -999.0);
  for (const double v : b.dual) REQUIRE(v == -999.0);
  for (const double v : b.rc) REQUIRE(v == -999.0);
  for (const int32_t s : b.col_status) REQUIRE(s == -1);
  for (const int32_t s : b.row_status) REQUIRE(s == -1);
  REQUIRE(b.out.objective == 0);
  REQUIRE(b.out.num_pushes == 0);
  REQUIRE(b.out.num_iterations == 0);
}

}  // namespace

TEST_CASE("crossover-c-api-v3-same-as-v2", "[highs_crossover_c_api]") {
  // Without a callback, or with one that never stops, v3 is v2
  REQUIRE(highs_xover_abi_revision() >= 3);
  REQUIRE(highs_xover_abi_version() == 1);
  TransportFixture f;
  char err[256];
  const HighsXoverOptions cleanup = cleanupOptions();
  for (const HighsXoverOptions* opts :
       {static_cast<const HighsXoverOptions*>(nullptr), &cleanup}) {
    XoverBuffers v2(f.prob), v3(f.prob), polled(f.prob);
    HighsXoverStats st2{}, st3{}, stp{};
    const int32_t rc2 = highs_xover_compute_v2(&f.prob, &f.pt, opts, &v2.out,
                                               &st2, err, sizeof(err));
    REQUIRE(rc2 == (opts ? HIGHS_XOVER_STATUS_OPTIMAL
                         : HIGHS_XOVER_STATUS_FEASIBLE_NON_OPTIMAL));
    REQUIRE(highs_xover_compute_v3(&f.prob, &f.pt, opts, nullptr, nullptr,
                                   &v3.out, &st3, err, sizeof(err)) == rc2);
    StopAfter never;
    REQUIRE(highs_xover_compute_v3(&f.prob, &f.pt, opts, StopAfter::poll,
                                   &never, &polled.out, &stp, err,
                                   sizeof(err)) == rc2);
    // Polled at least once for each push, and for each clean-up iteration
    REQUIRE(never.calls >= v2.out.num_pushes + st2.cleanup_iterations);
    for (const XoverBuffers* b : {&v3, &polled}) {
      REQUIRE(b->primal == v2.primal);
      REQUIRE(b->dual == v2.dual);
      REQUIRE(b->rc == v2.rc);
      REQUIRE(b->col_status == v2.col_status);
      REQUIRE(b->row_status == v2.row_status);
      REQUIRE(b->out.objective == v2.out.objective);
      REQUIRE(b->out.num_pushes == v2.out.num_pushes);
      REQUIRE(b->out.num_iterations == v2.out.num_iterations);
    }
    REQUIRE(st3.crossover_status == st2.crossover_status);
    REQUIRE(st3.cleanup_iterations == st2.cleanup_iterations);
    REQUIRE(stp.cleanup_iterations == st2.cleanup_iterations);
  }
}

TEST_CASE("crossover-c-api-v3-stop", "[highs_crossover_c_api]") {
  TransportFixture f;
  char err[256];
  const HighsXoverOptions opts = cleanupOptions();
  // Polls of crossover alone, and in total
  StopAfter crossover_only, all;
  XoverBuffers full(f.prob);
  HighsXoverStats full_stats{};
  highs_xover_compute_v3(&f.prob, &f.pt, nullptr, StopAfter::poll,
                         &crossover_only, &full.out, nullptr, err, sizeof(err));
  REQUIRE(highs_xover_compute_v3(&f.prob, &f.pt, &opts, StopAfter::poll, &all,
                                 &full.out, &full_stats, err,
                                 sizeof(err)) == HIGHS_XOVER_STATUS_OPTIMAL);
  REQUIRE(crossover_only.calls > 20);
  REQUIRE(all.calls > crossover_only.calls + 4);

  const int first = 1;
  const int middle = crossover_only.calls / 2;
  const int before_cleanup = crossover_only.calls + 1;
  const int in_cleanup = (crossover_only.calls + 1 + all.calls) / 2;
  for (const int stop_at : {first, middle, before_cleanup, in_cleanup}) {
    CAPTURE(stop_at, crossover_only.calls, all.calls);
    XoverBuffers b(f.prob);
    fillBuffers(b);
    HighsXoverStats st{};
    StopAfter stop;
    stop.stop_at = stop_at;
    const int32_t status =
        highs_xover_compute_v3(&f.prob, &f.pt, &opts, StopAfter::poll, &stop,
                               &b.out, &st, err, sizeof(err));
    INFO("err = " << err);
    REQUIRE(status == HIGHS_XOVER_STATUS_STOPPED);
    requireNoSolution(b, HIGHS_XOVER_STATUS_STOPPED);
    REQUIRE(std::string(err).find("stopped by the caller") == 0);
    // It stops at once
    REQUIRE(stop.calls == stop_at);
    if (stop_at <= middle) {
      REQUIRE(st.crossover_status == HIGHS_XOVER_STATUS_STOPPED);
    } else {
      REQUIRE(st.crossover_status == full_stats.crossover_status);
    }
    REQUIRE(st.cleanup_run == (stop_at == in_cleanup ? 1 : 0));
    if (stop_at == in_cleanup)
      REQUIRE(st.cleanup_iterations < full_stats.cleanup_iterations);
  }
}

TEST_CASE("crossover-c-api-v3-time-limit", "[highs_crossover_c_api]") {
  TransportFixture f;
  char err[256];
  HighsXoverOptions opts = cleanupOptions();
  opts.time_limit = 1e-9;
  XoverBuffers b(f.prob);
  fillBuffers(b);
  HighsXoverStats st{};
  const int32_t status = highs_xover_compute_v3(
      &f.prob, &f.pt, &opts, nullptr, nullptr, &b.out, &st, err, sizeof(err));
  INFO("err = " << err);
  REQUIRE(status == HIGHS_XOVER_STATUS_TIME_LIMIT);
  requireNoSolution(b, HIGHS_XOVER_STATUS_TIME_LIMIT);
  REQUIRE(st.crossover_status == HIGHS_XOVER_STATUS_TIME_LIMIT);
  REQUIRE(st.cleanup_run == 0);
  // The older function keeps its status
  REQUIRE(highs_xover_compute_v2(&f.prob, &f.pt, &opts, &b.out, nullptr, err,
                                 sizeof(err)) == HIGHS_XOVER_STATUS_FAILURE);

  // The limit is reached in the clean-up: the callback waits there
  opts.time_limit = 0.5;
  struct Wait {
    int calls = 0;
    int wait_at = 0;
  } wait;
  StopAfter crossover_only;
  highs_xover_compute_v3(&f.prob, &f.pt, nullptr, StopAfter::poll,
                         &crossover_only, &b.out, nullptr, err, sizeof(err));
  wait.wait_at = crossover_only.calls + 3;
  fillBuffers(b);
  const int32_t cleanup_status = highs_xover_compute_v3(
      &f.prob, &f.pt, &opts,
      [](void* user_data) -> int32_t {
        Wait& self = *static_cast<Wait*>(user_data);
        if (++self.calls == self.wait_at)
          std::this_thread::sleep_for(std::chrono::milliseconds(700));
        return 0;
      },
      &wait, &b.out, &st, err, sizeof(err));
  INFO("err = " << err);
  REQUIRE(cleanup_status == HIGHS_XOVER_STATUS_TIME_LIMIT);
  requireNoSolution(b, HIGHS_XOVER_STATUS_TIME_LIMIT);
  REQUIRE(st.cleanup_run == 1);
}
