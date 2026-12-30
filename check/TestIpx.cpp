#include <algorithm>
#include <limits>
#include <set>

#include "HCheckConfig.h"
#include "HConfig.h"
#include "Highs.h"
#include "catch.hpp"
#include "ipm/ipx/ipm.h"
#include "ipm/ipx/ipx_status.h"
#include "ipm/ipx/lp_solver.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsCallback.h"
#include "lp_data/HighsLp.h"
#include "lp_data/HighsStatus.h"
#include "parallel/HighsParallel.h"
#include "util/HighsRandom.h"

// Example for using IPX from its C++ interface. The program solves the Netlib
// problem afiro.

#include <cmath>
#include <iostream>

#include "ipm/ipx/lp_solver.h"

const bool dev_run = false;

using Int = ipxint;

constexpr HighsInt num_var = 12;
constexpr HighsInt num_constr = 9;
const double offset = 0;
const double obj[] = {-0.2194, 0.0, 0.0,   0.0,     0.0, 0.0,
                      0.0,     0.0, -0.32, -0.5564, 0.6, -0.48};
const double lb[num_var] = {0.0};
const double ub[] = {80.0,     283.303,  283.303, 312.813, 349.187, INFINITY,
                     INFINITY, INFINITY, 57.201,  500.0,   500.501, 357.501};
// Constraint matrix in CSC format with 0-based indexing.
const HighsInt Ap[] = {0, 2, 6, 10, 14, 18, 20, 22, 24, 26, 28, 30, 32};
const HighsInt Ai[] = {0, 5, 1, 6, 7, 8, 2, 6, 7, 8, 3, 6, 7, 8, 4, 6,
                       7, 8, 1, 2, 2, 3, 2, 4, 0, 6, 0, 5, 2, 5, 5, 7};
const double Ax[] = {-1.0,      0.301,   1.0,   -1.0, 0.301, 1.06,    1.0,
                     -1.0,      0.313,   1.06,  1.0,  -1.0,  0.313,   0.96,
                     1.0,       -1.0,    0.326, 0.86, -1.0,  0.99078, 1.00922,
                     -1.0,      1.01802, -1.0,  1.4,  1.0,   0.109,   -1.0,
                     -0.419111, 1.0,     1.4,   -1.0};
const double rhs[] = {0.0, 80.0, 0.0, 0.0, 0.0, 0.0, 0.0, 44.0, 300.0};
const char constr_type[] = {'<', '<', '=', '<', '<', '=', '<', '<', '<'};

TEST_CASE("test-ipx", "[highs_ipx]") {
  ipx::LpSolver lps;
  ipx::Parameters parameters;
  if (!dev_run) parameters.display = 0;
  parameters.highs_logging = false;
  parameters.timeless_log = false;
  parameters.time_limit = kHighsInf;
  lps.SetParameters(parameters);

  // Solve the LP.
  Int load_status = lps.LoadModel(num_var, offset, obj, lb, ub, num_constr, Ap,
                                  Ai, Ax, rhs, constr_type);
  REQUIRE(load_status == 0);

  highs::parallel::initialize_scheduler();

  // set empty callback to avoid issues
  HighsCallback callback(nullptr);
  lps.SetCallback(&callback);

  Int status = lps.Solve();
  bool is_solved = status == IPX_STATUS_solved;
  REQUIRE(is_solved);

  // Get solver and solution information.
  ipx::Info info = lps.GetInfo();

  // Get the interior solution (available if IPM was started).
  double x[num_var], xl[num_var], xu[num_var], slack[num_constr];
  double y[num_constr], zl[num_var], zu[num_var];
  lps.GetInteriorSolution(x, xl, xu, slack, y, zl, zu);

  REQUIRE(fabs(x[11] - 339.9) < 1.0);
  REQUIRE(fabs(xl[11] - 339.94) < 1.0);
  REQUIRE(fabs(xu[11] - 17.55) < 1.0);
  REQUIRE(fabs(slack[8] - 234.76) < 1.0);
  REQUIRE(fabs(y[8]) < 1.0);
  REQUIRE(fabs(zl[11]) < 1.0);
  REQUIRE(fabs(zu[11]) < 1.0);

  // Get the basic solution (available if crossover terminated without error).
  double ipx_col_value[num_var], ipx_row_value[num_constr];
  double ipx_row_dual[num_constr], ipx_col_dual[num_var];
  Int ipx_row_status[num_constr], ipx_col_status[num_var];
  lps.GetBasicSolution(ipx_col_value, ipx_row_value, ipx_row_dual, ipx_col_dual,
                       ipx_row_status, ipx_col_status);
  REQUIRE(fabs(ipx_col_value[11] - 339.9) < 1);

  (void)(info);  // surpress unused variable.

  // hack to reset scheduler
  Highs h;
  h.resetThreadScheduler(true);
}

// gtopt fork: with tolerances it cannot meet, IPX stops on greenbea with "no
// progress" close to optimal. With ipm_no_progress_crossover (default true)
// crossover runs from the final iterate, so the simplex clean-up starts from
// its basis; with false there is no basis and the clean-up starts from
// scratch.
static void solveGreenbeaNoProgress(Highs& h, const bool no_progress_crossover,
                                    const double tolerance = 1e-3) {
  h.clearModel();
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kIpxString);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("run_crossover", kHighsOnString);
  h.setOptionValue("primal_feasibility_tolerance", 1e-10);
  h.setOptionValue("dual_feasibility_tolerance", 1e-10);
  h.setOptionValue("ipm_optimality_tolerance", 1e-12);
  h.setOptionValue("start_crossover_tolerance", 1e-12);
  h.setOptionValue("ipm_no_progress_crossover", no_progress_crossover);
  h.setOptionValue("ipm_no_progress_crossover_tolerance", tolerance);
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/greenbea.mps";
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double optimal_objective = -7.2555248130e+07;
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimal_objective) <
          1e-6 * std::fabs(optimal_objective));
}

TEST_CASE("ipx-no-progress-crossover", "[highs_ipx]") {
  Highs h;
  solveGreenbeaNoProgress(h, false);
  const HighsInt legacy_simplex_iterations =
      h.getInfo().simplex_iteration_count;
  REQUIRE(h.getInfo().crossover_iteration_count == 0);
  REQUIRE(legacy_simplex_iterations > 0);

  solveGreenbeaNoProgress(h, true);
  const HighsInt crossover_iterations = h.getInfo().crossover_iteration_count;
  const HighsInt simplex_iterations = h.getInfo().simplex_iteration_count;
  if (dev_run)
    printf("greenbea: legacy %d simplex; fixed %d crossover + %d simplex\n",
           int(legacy_simplex_iterations), int(crossover_iterations),
           int(simplex_iterations));
  REQUIRE(crossover_iterations > 0);
  REQUIRE(simplex_iterations + crossover_iterations <
          legacy_simplex_iterations);

  // Residuals above ipm_no_progress_crossover_tolerance: no crossover
  solveGreenbeaNoProgress(h, true, 1e-7);
  REQUIRE(h.getInfo().crossover_iteration_count == 0);
  REQUIRE(h.getInfo().simplex_iteration_count == legacy_simplex_iterations);

  h.resetThreadScheduler(true);
}

// gtopt fork: postsolve_cleanup_near_optimal_max_primal_infeasibility sets the
// near-optimal threshold of the dual simplex clean-up of the original LP
// after postsolve (Devex rather than one BTRAN per row for the initial DSE
// weights, no cost perturbation). The optimum is unchanged.
TEST_CASE("postsolve-cleanup-near-optimal", "[highs_ipx]") {
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
  double objective[2] = {0, 0};
  const double threshold[2] = {1e-3, 1e3};
  for (int k = 0; k < 2; k++) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", "ipx");
    h.setOptionValue("run_crossover", kHighsOnString);
    REQUIRE(h.setOptionValue(
                "postsolve_cleanup_near_optimal_max_primal_infeasibility",
                threshold[k]) == HighsStatus::kOk);
    REQUIRE(h.readModel(filename) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    objective[k] = h.getInfo().objective_function_value;
  }
  REQUIRE(std::abs(objective[0] - objective[1]) <
          1e-8 * (1 + std::abs(objective[0])));
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue(
              "postsolve_cleanup_near_optimal_max_primal_infeasibility",
              -1.0) == HighsStatus::kError);
}

// gtopt fork: the clean-up of the original LP after postsolve runs dual
// simplex with postsolve_cleanup_near_optimal_max_primal_infeasibility as its
// near-optimal threshold, which is then restored. The threshold is read from
// the log callback when the clean-up says that it starts
TEST_CASE("postsolve-cleanup-near-optimal-threshold", "[highs_ipx]") {
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
  for (const std::string solver : {"simplex", "ipx"}) {
    for (const double threshold : {1e-3, 5.0, 1e3}) {
      Highs h;
      h.setOptionValue("output_flag", true);
      h.setOptionValue("log_to_console", dev_run);
      h.setOptionValue("solver", solver);
      REQUIRE(h.setOptionValue(
                  "postsolve_cleanup_near_optimal_max_primal_infeasibility",
                  threshold) == HighsStatus::kOk);
      REQUIRE(h.readModel(filename) == HighsStatus::kOk);
      std::vector<double> seen;
      h.setCallback([&](int callback_type, const std::string& message,
                        const HighsCallbackOutput*, HighsCallbackInput*,
                        void*) {
        if (callback_type != kCallbackLogging) return;
        if (message.find(
                "Solving the original LP from the solution after postsolve") !=
            std::string::npos)
          seen.push_back(
              h.getOptions().simplex_near_optimal_max_primal_infeasibility);
      });
      h.startCallback(kCallbackLogging);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      // 25fv47 is reduced by presolve, so there is one clean-up
      REQUIRE(seen.size() == 1);
      REQUIRE(seen[0] == threshold);
      // and the threshold of later solves is the default again
      REQUIRE(h.getOptions().simplex_near_optimal_max_primal_infeasibility ==
              1e-3);
    }
  }
}

// gtopt fork: primal simplex in the clean-up of the original LP after
// postsolve perturbs the bounds by no more than
// postsolve_cleanup_primal_bound_perturbation_multiplier (default 0), and the
// multiplier of other solves is not changed, nor increased by the option
TEST_CASE("postsolve-cleanup-bound-perturbation", "[highs_ipx]") {
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
  const std::string option =
      "postsolve_cleanup_primal_bound_perturbation_multiplier";
  // Limit (negative => default), multiplier of the user, expected value
  const double value[4][3] = {{-1, 1, 0}, {0.5, 1, 0.5}, {2, 1, 1}, {2, 0, 0}};
  for (const bool user_postsolve : {false, true}) {
    for (const auto& v : value) {
      CAPTURE(user_postsolve, v[0], v[1]);
      Highs h;
      h.setOptionValue("output_flag", true);
      h.setOptionValue("log_to_console", dev_run);
      if (v[0] >= 0)
        REQUIRE(h.setOptionValue(option, v[0]) == HighsStatus::kOk);
      REQUIRE(h.setOptionValue("primal_simplex_bound_perturbation_multiplier",
                               v[1]) == HighsStatus::kOk);
      REQUIRE(h.readModel(filename) == HighsStatus::kOk);
      std::vector<double> seen;
      h.setCallback([&](int callback_type, const std::string& message,
                        const HighsCallbackOutput*, HighsCallbackInput*,
                        void*) {
        if (callback_type != kCallbackLogging) return;
        if (message.find(
                "Solving the original LP from the solution after postsolve") !=
            std::string::npos)
          seen.push_back(
              h.getOptions().primal_simplex_bound_perturbation_multiplier);
      });
      h.startCallback(kCallbackLogging);
      if (user_postsolve) {
        REQUIRE(h.presolve() == HighsStatus::kOk);
        Highs reduced;
        reduced.setOptionValue("output_flag", dev_run);
        reduced.setOptionValue("presolve", kHighsOffString);
        REQUIRE(reduced.passModel(h.getPresolvedLp()) == HighsStatus::kOk);
        REQUIRE(reduced.run() == HighsStatus::kOk);
        REQUIRE(h.postsolve(reduced.getSolution(), reduced.getBasis()) ==
                HighsStatus::kOk);
      } else {
        REQUIRE(h.run() == HighsStatus::kOk);
      }
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(seen.size() == 1);
      REQUIRE(seen[0] == v[2]);
      REQUIRE(h.getOptions().primal_simplex_bound_perturbation_multiplier ==
              v[1]);
    }
  }
}

// gtopt fork: after IPX and crossover without simplex clean-up there is no
// simplex basis, and getBasicVariables read past the end of an empty vector
TEST_CASE("ipx-basic-variables", "[highs_ipx]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kIpxString);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/afiro.mps") ==
          HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);
  const HighsBasis basis = h.getBasis();
  std::vector<HighsInt> basic(h.getNumRow());
  REQUIRE(h.getBasicVariables(basic.data()) == HighsStatus::kOk);
  std::set<HighsInt> different(basic.begin(), basic.end());
  REQUIRE(static_cast<HighsInt>(different.size()) == h.getNumRow());
  for (const HighsInt var : basic)
    REQUIRE((var >= 0 ? basis.col_status[var] : basis.row_status[-1 - var]) ==
            HighsBasisStatus::kBasic);
}

// gtopt fork: a feasible, bounded LP (synthetic, random) whose initial IPM
// reaches its CR iteration cap with an iterate that looks divergent. That
// is the normal switch to the basis preconditioner, not infeasibility.
TEST_CASE("ipx-early-divergence-feasible", "[highs_ipx]") {
  const std::string filename =
      std::string(HIGHS_DIR) +
      "/check/instances/ipx-early-divergence-feasible.mps";
  const double optimal_objective = 8.5500886048e+04;
  for (const std::string solver : {kIpxString, kSimplexString}) {
    for (const bool with_presolve : {true, false}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("solver", solver);
      h.setOptionValue("presolve",
                       with_presolve ? kHighsOnString : kHighsOffString);
      REQUIRE(h.readModel(filename) == HighsStatus::kOk);
      REQUIRE(h.run() == HighsStatus::kOk);
      CAPTURE(solver, with_presolve, h.modelStatusToString(h.getModelStatus()));
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value -
                        optimal_objective) < 1e-5 * optimal_objective);
      h.resetThreadScheduler(true);
    }
  }
}

// IPX claims infeasibility from the ratio of the objectives, that looks the
// same for a feasible LP whose solution is much larger than the iterate. Only a
// proof counts (upstream issue 4014)
TEST_CASE("test-ipx-large-solution-not-infeasible", "[highs_ipx]") {
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {4, 9, 2, 5};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, 7, kHighsInf};
  lp.row_lower_ = {5, 3, 6};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 6, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 0, 1, 3, 0, 2, 3};
  lp.a_matrix_.value_ = {-7, 0.3, -5, -8, 0.05, 0.1, 0.02, 0.03, -9};
  for (const std::string presolve : {kHighsOnString, kHighsOffString}) {
    for (const std::string crossover : {kHighsOnString, kHighsOffString}) {
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("solver", kIpxString);
      h.setOptionValue("presolve", presolve);
      h.setOptionValue("run_crossover", crossover);
      REQUIRE(h.passModel(lp) == HighsStatus::kOk);
      REQUIRE(h.run() != HighsStatus::kError);
      if (crossover == kHighsOnString) {
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(std::fabs(h.getInfo().objective_function_value - 418592) < 1);
      } else {
        REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
      }
    }
  }
}

TEST_CASE("test-ipx-infeasible-with-proof", "[highs_ipx]") {
  // x + y >= 10 with x and y at most 3: proven, so also without crossover
  for (const std::string crossover : {kHighsOnString, kHighsOffString}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", kIpxString);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("run_crossover", crossover);
    h.addVar(0, 3);
    h.addVar(0, 3);
    h.changeColCost(0, 1);
    const HighsInt index[] = {0, 1};
    const double value[] = {1, 1};
    h.addRow(10, kHighsInf, 2, index, value);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
  // Simplex decides if there is no proof
  for (const std::string model : {"klein1", "galenet", "woodinfe", "bgetam"}) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", kIpxString);
    h.setOptionValue("presolve", kHighsOffString);
    REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                        ".mps") != HighsStatus::kError);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("test-ipm-interrupt-in-crossover", "[highs_ipx]") {
  // An interrupt at any check of the interior point solvers and of crossover
  // is reported as an interrupt. In the primal pushes of crossover it was an
  // error with IPX and an optimal solution without a vertex with HiPO.
  struct Interrupt {
    HighsInt at = kHighsIInf;
    HighsInt calls = 0;
  };
  auto callback = [](int callback_type, const std::string&,
                     const HighsCallbackOutput*, HighsCallbackInput* data_in,
                     void* user_callback_data) {
    if (callback_type != kCallbackIpmInterrupt) return;
    Interrupt& interrupt = *static_cast<Interrupt*>(user_callback_data);
    if (++interrupt.calls >= interrupt.at) data_in->user_interrupt = true;
  };
  struct Engine {
    std::string solver;
    std::string hipo_engine;
  };
  // Runs with one thread
  Highs::resetGlobalScheduler(true);
  std::vector<Engine> engines = {{kIpxString, kHipoEngineV1}};
#ifdef HIPO
  engines.push_back({kHipoString, kHipoEngineV1});
  engines.push_back({kHipoString, kHipoEngineAdaptive});
#endif
  for (const std::string model : {"afiro", "adlittle", "scrs8"}) {
    for (const Engine& engine : engines) {
      CAPTURE(model, engine.solver, engine.hipo_engine);
      auto solve = [&](Highs& h, Interrupt& interrupt) {
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("threads", 1);
        h.setOptionValue("presolve", kHighsOffString);
        h.setOptionValue("solver", engine.solver);
        h.setOptionValue("hipo_engine", engine.hipo_engine);
        REQUIRE(h.setCallback(callback, &interrupt) == HighsStatus::kOk);
        REQUIRE(h.startCallback(kCallbackIpmInterrupt) == HighsStatus::kOk);
        REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/" +
                            model + ".mps") == HighsStatus::kOk);
        return h.run();
      };
      Interrupt all;
      {
        Highs h;
        REQUIRE(solve(h, all) == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      }
      const HighsInt step = std::max(HighsInt{1}, all.calls / 60);
      for (HighsInt at = 1; at <= all.calls; at += step) {
        Interrupt interrupt;
        interrupt.at = at;
        Highs h;
        const HighsStatus status = solve(h, interrupt);
        CAPTURE(at, all.calls);
        REQUIRE(status != HighsStatus::kError);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kInterrupt);
      }
    }
  }
}

// Each period has a load, whose supply has the value huge, and generators with
// normal costs. Storage links the periods.
static HighsLp hugeValueLp(const HighsInt num_period,
                           const HighsInt num_generator, const double huge,
                           const HighsInt seed) {
  HighsRandom random(seed);
  HighsLp lp;
  lp.num_row_ = num_period;
  lp.row_lower_.assign(num_period, 0.0);
  lp.row_upper_.assign(num_period, kHighsInf);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_row_ = num_period;
  auto addCol = [&](double cost, double upper,
                    const std::vector<std::pair<HighsInt, double>>& entries) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(0.0);
    lp.col_upper_.push_back(upper);
    for (const auto& entry : entries) {
      lp.a_matrix_.index_.push_back(entry.first);
      lp.a_matrix_.value_.push_back(entry.second);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    lp.num_col_++;
    lp.a_matrix_.num_col_++;
  };
  for (HighsInt t = 0; t < num_period; ++t) {
    const double load = 10.0 * random.integer(8, 22);
    lp.offset_ += huge * load;
    addCol(-huge, load, {{t, -1.0}});
    for (HighsInt g = 0; g < num_generator; ++g) {
      const double cost = 10.0 * random.integer(0, 16);
      addCol(cost, 10.0 * random.integer(3, 21), {{t, 1.0}});
    }
    if (t + 1 < num_period) addCol(1.0, 40.0, {{t, -1.0}, {t + 1, 1.0}});
  }
  return lp;
}

TEST_CASE("ipx-no-endless-iterations", "[highs_ipx]") {
  // Rounding of the huge cost keeps the objective gap above its tolerance,
  // while the residuals and the complementarity stop to fall. The steps are
  // not short, but not long either, so no iteration is a bad one.
  const HighsInt max_iter = 500;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kIpxString);
  h.setOptionValue("presolve", kHighsOffString);
  HighsInt num_iter = 0;
  HighsInt num_endless = 0;
  h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                    HighsCallbackInput* in, void*) {
    num_iter = std::max(num_iter, HighsInt(out->ipm_iteration_count));
    // the value stays from the last call, also if that was in another run
    in->user_interrupt = num_iter > max_iter;
  });
  h.startCallback(kCallbackIpmInterrupt);
  for (const HighsInt num_period : {1, 2, 4, 12}) {
    for (const HighsInt num_generator : {4, 6}) {
      for (const double exponent : {50.0, 63.0}) {
        for (HighsInt seed = 1; seed <= 20; ++seed) {
          CAPTURE(num_period, num_generator, exponent, seed);
          num_iter = 0;
          h.passModel(hugeValueLp(num_period, num_generator,
                                  std::pow(2.0, exponent), seed));
          h.run();
          if (num_iter > max_iter) {
            num_endless++;
            continue;
          }
          // the clean-up with simplex solves the LP
          REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        }
      }
    }
  }
  REQUIRE(num_endless == 0);
}

namespace {
// Gives a direction of the Newton system that depends on the test
class TestKKTSolver : public ipx::KKTSolver {
 public:
  explicit TestKKTSolver(double value) : value_(value) {}

 private:
  void _Factorize(ipx::Iterate*, ipx::Info* info) override {
    info->errflag = 0;
  }
  void _Solve(const ipx::Vector&, const ipx::Vector&, double, ipx::Vector& x,
              ipx::Vector& y, ipx::Info* info) override {
    x = value_;
    y = value_;
    info->errflag = 0;
  }
  ipx::Int _iter() const override { return 0; }
  double value_;
};
}  // namespace

TEST_CASE("ipx-direction-without-progress", "[highs_ipx]") {
  // The IPM must end, without an iteration limit, if the directions are not
  // finite, or if they give no progress
  highs::parallel::initialize_scheduler();
  HighsCallback callback(nullptr);
  ipx::Control control;
  ipx::Parameters parameters;
  parameters.display = 0;
  parameters.highs_logging = false;
  parameters.time_limit = kHighsInf;
  control.parameters(parameters);
  control.callback(&callback);
  ipx::Model model;
  REQUIRE(model.Load(control, num_constr, num_var, Ap, Ai, Ax, rhs, constr_type,
                     offset, obj, lb, ub) == 0);
  const ipx::Int dim = model.rows() + model.cols();
  std::vector<double> values{0.0};
#ifdef NDEBUG
  // IPX asserts that its directions are finite
  values.push_back(std::numeric_limits<double>::quiet_NaN());
  values.push_back(kHighsInf);
#endif
  for (const double value : values) {
    CAPTURE(value);
    ipx::Vector x(dim), xl(dim), xu(dim), zl(dim), zu(dim), y(model.rows());
    for (ipx::Int j = 0; j < dim; ++j) {
      const bool has_lb = std::isfinite(model.lb(j));
      const bool has_ub = std::isfinite(model.ub(j));
      xl[j] = has_lb ? 1.0 : INFINITY;
      xu[j] = has_ub ? 1.0 : INFINITY;
      zl[j] = has_lb ? 1.0 : 0.0;
      zu[j] = has_ub ? 1.0 : 0.0;
    }
    ipx::Iterate iterate(model);
    iterate.Initialize(x, xl, xu, y, zl, zu);
    ipx::Info info;
    TestKKTSolver kkt(value);
    ipx::IPM ipm(control);
    ipm.maxiter(100000);
    ipm.Driver(&kkt, &iterate, &info);
    REQUIRE(info.status_ipm == IPX_STATUS_no_progress);
    REQUIRE(info.iter <= 100);
    REQUIRE(std::isfinite(iterate.pobjective()));
    REQUIRE(std::isfinite(iterate.dobjective()));
    REQUIRE(std::isfinite(iterate.complementarity()));
  }
}

TEST_CASE("ipx-implied-variable-dual-sign", "[highs_ipx]") {
  // The dual of a variable that is implied at a bound is computed from its
  // reduced cost. It must not be negative if the reduced cost has the wrong
  // sign
  ipx::Control control;
  ipx::Parameters parameters;
  parameters.display = 0;
  parameters.highs_logging = false;
  control.parameters(parameters);
  ipx::Model model;
  REQUIRE(model.Load(control, num_constr, num_var, Ap, Ai, Ax, rhs, constr_type,
                     offset, obj, lb, ub) == 0);
  const ipx::Int dim = model.rows() + model.cols();
  HighsInt num_right = 0;
  HighsInt num_wrong = 0;
  for (const double dual : {-1e3, 1e3}) {
    for (const bool at_lb : {true, false}) {
      for (ipx::Int k = 0; k < dim; ++k) {
        CAPTURE(dual, at_lb, k);
        if (!std::isfinite(at_lb ? model.lb(k) : model.ub(k))) continue;
        ipx::Vector x(dim), xl(dim), xu(dim), zl(dim), zu(dim), y(model.rows());
        y = dual;
        for (ipx::Int j = 0; j < dim; ++j) {
          const bool has_lb = std::isfinite(model.lb(j));
          const bool has_ub = std::isfinite(model.ub(j));
          xl[j] = has_lb ? 1.0 : INFINITY;
          xu[j] = has_ub ? 1.0 : INFINITY;
          zl[j] = has_lb ? 1.0 : 0.0;
          zu[j] = has_ub ? 1.0 : 0.0;
        }
        ipx::Iterate iterate(model);
        iterate.Initialize(x, xl, xu, y, zl, zu);
        if (at_lb)
          iterate.make_implied_lb(k);
        else
          iterate.make_implied_ub(k);
        iterate.Postprocess();
        const double reduced_cost =
            model.c(k) - ipx::DotColumn(model.AI(), k, iterate.y());
        const bool right = at_lb ? reduced_cost >= 0 : reduced_cost <= 0;
        (right ? num_right : num_wrong)++;
        const double bound_dual = at_lb ? iterate.zl(k) : iterate.zu(k);
        REQUIRE(bound_dual == (right ? std::fabs(reduced_cost) : 0.0));
        REQUIRE((at_lb ? iterate.zu(k) : iterate.zl(k)) == 0.0);
        // Crossover starts from this point
        ipx::Vector z(dim);
        iterate.DropToComplementarity(x, y, z);
        REQUIRE((at_lb ? z[k] >= 0 : z[k] <= 0));
      }
    }
  }
  REQUIRE(num_right > 0);
  REQUIRE(num_wrong > 0);
}

TEST_CASE("ipx-interrupt-at-each-check", "[highs_ipx]") {
  // The interrupt is checked in each iteration of the IPM and of its centring,
  // and in crossover. An interrupt at any check ends the solve.
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kIpxString);
  h.setOptionValue("presolve", kHighsOffString);
  h.readModel(std::string(HIGHS_DIR) + "/check/instances/adlittle.mps");
  std::vector<HighsInt> iterations;
  HighsInt stop_at = -1;
  bool stopped = false;
  h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                    HighsCallbackInput* in, void*) {
    REQUIRE(!stopped);
    stopped = HighsInt(iterations.size()) == stop_at;
    in->user_interrupt = stopped;
    iterations.push_back(out->ipm_iteration_count);
  });
  h.startCallback(kCallbackIpmInterrupt);
  for (const bool centring : {false, true}) {
    CAPTURE(centring);
    h.setOptionValue("run_centring", centring);
    h.setOptionValue("run_crossover",
                     centring ? kHighsOffString : kHighsOnString);
    iterations.clear();
    stop_at = -1;
    stopped = false;
    h.clearSolver();
    h.run();
    const std::vector<HighsInt> all = iterations;
    const HighsInt num_iter = h.getInfo().ipm_iteration_count;
    REQUIRE(num_iter > 0);
    for (HighsInt iter = 0; iter < num_iter; ++iter)
      REQUIRE(std::count(all.begin(), all.end(), iter) > 0);
    // The checks of crossover have no iteration count
    if (!centring) REQUIRE(all.back() == -1);
    const HighsInt num_check = all.size();
    for (HighsInt k = 0; k < num_check; k += 1 + num_check / 40) {
      CAPTURE(k, num_check);
      iterations.clear();
      stop_at = k;
      stopped = false;
      h.clearSolver();
      h.run();
      REQUIRE(stopped);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kInterrupt);
    }
  }
}
