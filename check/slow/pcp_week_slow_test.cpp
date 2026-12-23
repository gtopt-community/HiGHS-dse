// Driver of the slow regression tests on the 168 h PCP week LPs
// (check/slow/README.md).  One run = one solve of one model; ctest runs
// it through RunSlowTest.cmake, which fetches and checks the data first.
//
//   pcp_week_slow_test --model FILE.mps --mode lp|relaxation|fixed_lp|mip_root
//       lp                      solve the model as it is (an LP)
//       relaxation              drop the integrality, solve the LP
//       fixed_lp                fix every integer column (--fix), solve the LP
//       mip_root                time-limited MIP solve, checks the bounds
//       [--fix FILE]            integer values (lines "index value") that
//                               fix every integer column (mode fixed_lp)
//       [--write-model FILE]    write the model after the transformation of
//                               the mode and exit (how the shared LP files
//                               were made from the MIP)
//       [--expect-status S]     Optimal (default) or Infeasible
//       [--expect-obj X]        reference objective (status Optimal)
//       [--rel-tol T]           relative tolerance of --expect-obj (1e-7)
//       [--bound-lo X --bound-hi X]  mip_root: the dual bound must lie in
//                               [X_lo, X_hi] (relative tolerance --rel-tol)
//       [--time-limit S]        HiGHS time_limit (mip_root)
//       [--max-seconds S]       fail when the solve takes longer than S
//       [--threads N]           HiGHS threads (4)
//       [--set name=value]      any HiGHS option (repeatable)
//       [--scale-cost F]        mutation check only: multiply every cost by F
//
// Settings: the fork defaults plus threads and solver = mip_lp_solver =
// mip_ipm_solver = hipo (hipo_engine stays the default v1; gtopt asks for
// adaptive: --set hipo_engine=adaptive); --set overrides any of them.
//
// Exit 0 = pass, 1 = fail, 2 = usage / input error.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "Highs.h"

namespace {

struct Args {
  std::string model;
  std::string mode;
  std::string fix;
  std::string write_model;
  std::string expect_status = "Optimal";
  bool has_obj = false;
  double expect_obj = 0;
  double rel_tol = 1e-7;
  bool has_bounds = false;
  double bound_lo = 0;
  double bound_hi = 0;
  double time_limit = -1;
  double max_seconds = -1;
  int threads = 4;
  double scale_cost = 1;
  std::vector<std::pair<std::string, std::string>> options;
};

int usage(const char* msg) {
  std::fprintf(stderr, "pcp_week_slow_test: %s (see the header of %s)\n",
               msg, __FILE__);
  return 2;
}

bool parse(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    if (i + 1 >= argc) return false;
    const std::string v = argv[++i];
    if (k == "--model") a.model = v;
    else if (k == "--mode") a.mode = v;
    else if (k == "--fix") a.fix = v;
    else if (k == "--write-model") a.write_model = v;
    else if (k == "--expect-status") a.expect_status = v;
    else if (k == "--expect-obj") { a.has_obj = true; a.expect_obj = std::stod(v); }
    else if (k == "--rel-tol") a.rel_tol = std::stod(v);
    else if (k == "--bound-lo") { a.has_bounds = true; a.bound_lo = std::stod(v); }
    else if (k == "--bound-hi") { a.has_bounds = true; a.bound_hi = std::stod(v); }
    else if (k == "--time-limit") a.time_limit = std::stod(v);
    else if (k == "--max-seconds") a.max_seconds = std::stod(v);
    else if (k == "--threads") a.threads = std::stoi(v);
    else if (k == "--scale-cost") a.scale_cost = std::stod(v);
    else if (k == "--set") {
      const auto eq = v.find('=');
      if (eq == std::string::npos) return false;
      a.options.emplace_back(v.substr(0, eq), v.substr(eq + 1));
    } else
      return false;
  }
  return !a.model.empty() &&
         (a.mode == "lp" || a.mode == "relaxation" || a.mode == "fixed_lp" ||
          a.mode == "mip_root") &&
         (a.mode != "fixed_lp" || !a.fix.empty());
}

double relErr(double x, double ref) {
  return std::fabs(x - ref) / std::max(1.0, std::fabs(ref));
}

// Fixes every integer column to the value of the --fix file and drops the
// integrality: the fixed-integer LP of a MIP start.  The file must list
// exactly the integer columns of the model.
bool fixIntegers(Highs& highs, const std::string& path) {
  const HighsLp& lp = highs.getLp();
  const HighsInt n = lp.num_col_;
  if (lp.integrality_.empty()) {
    std::printf("FAIL: the model has no integer columns to fix\n");
    return false;
  }
  std::ifstream in(path);
  if (!in) {
    std::printf("FAIL: cannot read the fix file %s\n", path.c_str());
    return false;
  }
  std::vector<HighsInt> idx;
  std::vector<double> val;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line);
    long long j;
    double x;
    if (!(ls >> j >> x) || j < 0 || j >= n ||
        lp.integrality_[j] == HighsVarType::kContinuous) {
      std::printf("FAIL: bad fix line '%s' (index out of range or not an "
                  "integer column)\n", line.c_str());
      return false;
    }
    idx.push_back(static_cast<HighsInt>(j));
    val.push_back(std::round(x));
  }
  HighsInt num_int = 0;
  for (const HighsVarType t : lp.integrality_)
    if (t != HighsVarType::kContinuous) ++num_int;
  if (static_cast<HighsInt>(idx.size()) != num_int) {
    std::printf("FAIL: the fix file has %zu values, the model %d integer "
                "columns\n", idx.size(), static_cast<int>(num_int));
    return false;
  }
  const std::vector<HighsVarType> cont(idx.size(), HighsVarType::kContinuous);
  if (highs.changeColsBounds(static_cast<HighsInt>(idx.size()), idx.data(),
                             val.data(), val.data()) == HighsStatus::kError ||
      highs.changeColsIntegrality(static_cast<HighsInt>(idx.size()),
                                  idx.data(),
                                  cont.data()) == HighsStatus::kError) {
    std::printf("FAIL: could not fix the integer columns\n");
    return false;
  }
  std::printf("fixed %zu integer columns\n", idx.size());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  if (!parse(argc, argv, a)) return usage("bad arguments");

  Highs highs;
  highs.setOptionValue("threads", a.threads);
  highs.setOptionValue("solver", "hipo");
  highs.setOptionValue("mip_lp_solver", "hipo");
  highs.setOptionValue("mip_ipm_solver", "hipo");
  if (a.time_limit > 0) highs.setOptionValue("time_limit", a.time_limit);
  for (const auto& kv : a.options)
    if (highs.setOptionValue(kv.first, kv.second) != HighsStatus::kOk)
      return usage(("bad HiGHS option " + kv.first + "=" + kv.second).c_str());

  const auto t_read = std::chrono::steady_clock::now();
  if (highs.readModel(a.model) == HighsStatus::kError)
    return usage(("cannot read " + a.model).c_str());
  const HighsLp& lp = highs.getLp();
  std::printf("model %s: %d rows, %d cols, %d nonzeros, read in %.1f s\n",
              a.model.c_str(), static_cast<int>(lp.num_row_),
              static_cast<int>(lp.num_col_),
              static_cast<int>(lp.a_matrix_.numNz()),
              std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                            t_read)
                  .count());

  if (a.scale_cost != 1) {
    std::vector<double> c = lp.col_cost_;
    for (double& x : c) x *= a.scale_cost;
    highs.changeColsCost(0, lp.num_col_ - 1, c.data());
    std::printf("MUTATION: every cost multiplied by %.17g\n", a.scale_cost);
  }
  if (a.mode == "relaxation") {
    const std::vector<HighsVarType> cont(lp.num_col_,
                                         HighsVarType::kContinuous);
    highs.changeColsIntegrality(0, lp.num_col_ - 1, cont.data());
  } else if (a.mode == "fixed_lp") {
    if (!fixIntegers(highs, a.fix)) return 1;
  }

  if (a.mode == "lp" && !lp.integrality_.empty()) {
    for (const HighsVarType t : lp.integrality_)
      if (t != HighsVarType::kContinuous) {
        std::printf("FAIL: mode lp on a model with integer columns\n");
        return 1;
      }
  }
  if (!a.write_model.empty()) {
    if (highs.writeModel(a.write_model) == HighsStatus::kError) {
      std::printf("FAIL: cannot write %s\n", a.write_model.c_str());
      return 1;
    }
    std::printf("wrote %s\n", a.write_model.c_str());
    return 0;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const HighsStatus run_status = highs.run();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  const HighsModelStatus ms = highs.getModelStatus();
  const HighsInfo& info = highs.getInfo();
  const std::string status = highs.modelStatusToString(ms);
  std::printf("RESULT mode=%s status=%s objective=%.12g wall=%.1fs "
              "simplex_iterations=%d ipm_iterations=%d crossover_iterations=%d",
              a.mode.c_str(), status.c_str(), info.objective_function_value,
              seconds, static_cast<int>(info.simplex_iteration_count),
              static_cast<int>(info.ipm_iteration_count),
              static_cast<int>(info.crossover_iteration_count));
  if (a.mode == "mip_root")
    std::printf(" dual_bound=%.12g primal_bound=%.12g nodes=%lld",
                info.mip_dual_bound, info.objective_function_value,
                static_cast<long long>(info.mip_node_count));
  std::printf("\n");

  bool ok = run_status != HighsStatus::kError;
  if (!ok) std::printf("FAIL: run() returned an error\n");

  if (a.mode == "mip_root") {
    // A time-limited MIP: the solve may stop at the limit, but it must
    // neither claim infeasibility nor return a bound outside the bracket.
    if (ms == HighsModelStatus::kInfeasible ||
        ms == HighsModelStatus::kUnboundedOrInfeasible ||
        ms == HighsModelStatus::kUnbounded) {
      std::printf("FAIL: status %s on a feasible MIP\n", status.c_str());
      ok = false;
    }
    if (a.has_bounds) {
      const double b = info.mip_dual_bound;
      const double lo = a.bound_lo - a.rel_tol * std::fabs(a.bound_lo);
      const double hi = a.bound_hi + a.rel_tol * std::fabs(a.bound_hi);
      if (!std::isfinite(b) || b < lo || b > hi) {
        std::printf("FAIL: dual bound %.12g outside [%.12g, %.12g] (the LP "
                    "relaxation and a known feasible objective)\n",
                    b, a.bound_lo, a.bound_hi);
        ok = false;
      }
      if (info.primal_solution_status == kSolutionStatusFeasible &&
          info.objective_function_value < b - a.rel_tol * std::fabs(b)) {
        std::printf("FAIL: primal bound %.12g below the dual bound\n",
                    info.objective_function_value);
        ok = false;
      }
    }
  } else if (status != a.expect_status) {
    std::printf("FAIL: status %s, expected %s\n", status.c_str(),
                a.expect_status.c_str());
    ok = false;
  } else if (a.expect_status == "Optimal" && a.has_obj) {
    const double e = relErr(info.objective_function_value, a.expect_obj);
    std::printf("objective %.12g vs reference %.12g: relative error %.3g "
                "(tolerance %.3g)\n", info.objective_function_value,
                a.expect_obj, e, a.rel_tol);
    if (!(e <= a.rel_tol)) {
      std::printf("FAIL: objective off the reference\n");
      ok = false;
    }
  }
  if (a.max_seconds > 0 && seconds > a.max_seconds) {
    std::printf("FAIL: wall time %.1f s above the bound %.1f s\n", seconds,
                a.max_seconds);
    ok = false;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
