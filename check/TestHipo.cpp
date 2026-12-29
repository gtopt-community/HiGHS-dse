#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

#include "HCheckConfig.h"
#include "HConfig.h"
#include "Highs.h"
#include "HighsExternalApi.h"
#include "PerturbedLp.h"
#include "catch.hpp"
#include "io/Filereader.h"
#include "ipm/InfeasibilityProof.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "ipm/hipo/factorhighs/FactorHighs_c_api.h"
#include "ipm/hipo/factorhighs/GraphReduction.h"
#include "ipm/hipo/ipm/GtluSolver.h"
#include "ipm/hipo/ipm/Solver.h"
#include "ipm/hipo/ipm/Status.h"
#include "ipm/hipo_v1/ipm/Solver.h"
#include "lp_data/HighsCallback.h"
#include "parallel/HighsParallel.h"
#include "util/HighsRandom.h"
#include "util/stringutil.h"

const bool dev_run = false;

void runHipoTest(
    Highs& highs, const std::string& model, const double expected_obj,
    const HighsModelStatus& expected_model_status = HighsModelStatus::kOptimal,
    const std::string& presolve = kHighsOnString) {
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("timeless_log", kHighsOnString);
  highs.setOptionValue("presolve", presolve);

  std::string filename = std::string(HIGHS_DIR) + "/check/instances/" + model;
  highs.readModel(filename);

  HighsStatus status = highs.run();
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == expected_model_status);

  if (expected_model_status == HighsModelStatus::kOptimal) {
    const double actual_obj = highs.getObjectiveValue();
    const double scale = expected_obj == 0 ? 1.0 : std::abs(expected_obj);
    REQUIRE(std::abs(actual_obj - expected_obj) / scale < 1e-4);
  }
}

TEST_CASE("test-hipo-afiro", "[highs_hipo]") {
  Highs highs;
  runHipoTest(highs, "afiro.mps", -464.753);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-deterministic", "[highs_hipo]") {
  // Test that hipo finds the exact same solution if run twice

  std::string model = "80bau3b.mps";
  const double expected_obj = 9.8722e5;

  HighsInt iter_1, iter_2;
  HighsSolution solution_1, solution_2;

  Highs highs;
  highs.setOptionValue(kRunCrossoverString, kHighsOffString);

  runHipoTest(highs, model, expected_obj);
  solution_1 = highs.getSolution();
  iter_1 = highs.getInfo().ipm_iteration_count;

  runHipoTest(highs, model, expected_obj);
  solution_2 = highs.getSolution();
  iter_2 = highs.getInfo().ipm_iteration_count;

  REQUIRE(iter_1 == iter_2);
  REQUIRE(solution_1.value_valid == solution_2.value_valid);
  REQUIRE(solution_1.dual_valid == solution_2.dual_valid);
  REQUIRE(solution_1.col_value == solution_2.col_value);
  REQUIRE(solution_1.row_value == solution_2.row_value);
  REQUIRE(solution_1.col_dual == solution_2.col_dual);
  REQUIRE(solution_1.row_dual == solution_2.row_dual);
}

TEST_CASE("test-hipo-options", "[highs_hipo]") {
  // test all combinations of options for hipo

  std::string model = "adlittle.mps";
  const double expected_obj = 2.2549e5;
  Highs highs;

  std::vector<std::string> orders = {kHighsChooseString, kHipoMetisString,
                                     kHipoAmdString, kHipoRcmString};
  std::vector<std::string> systems = {kHighsChooseString, kHipoNormalEqString,
                                      kHipoAugmentedString};
  std::vector<std::string> parallels = {kHighsOnString, kHighsOffString,
                                        kHighsChooseString};
  std::vector<std::string> partypes = {kHipoTreeString, kHipoNodeString,
                                       kHipoBothString};

  for (auto& order : orders) {
    highs.setOptionValue(kHipoOrderingString, order);
    for (auto& system : systems) {
      highs.setOptionValue(kHipoSystemString, system);
      for (auto& parallel : parallels) {
        highs.setOptionValue(kParallelString, parallel);
        for (auto& partype : partypes) {
          highs.setOptionValue(kHipoParallelString, partype);
          runHipoTest(highs, model, expected_obj);
        }
      }
    }
  }

  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-qp", "[highs_hipo]") {
  Highs highs;
  runHipoTest(highs, "qptestnw.lp", -6.4500);
  runHipoTest(highs, "qjh.lp", -5.2500);
  runHipoTest(highs, "primal1.mps", -3.501296e-2);
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-infeas", "[highs_hipo]") {
  const HighsModelStatus expected_status = HighsModelStatus::kInfeasible;
  Highs highs;
  runHipoTest(highs, "bgetam.mps", 0, expected_status, "off");
  runHipoTest(highs, "forest6.mps", 0, expected_status, "off");
  runHipoTest(highs, "klein1.mps", 0, expected_status, "off");
  highs.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-freevar", "[highs_hipo]") {
  const HighsModelStatus expected_status = HighsModelStatus::kOptimal;
  Highs highs;
  runHipoTest(highs, "perold.mps", -9.381e3, expected_status, "on");
  runHipoTest(highs, "perold.mps", -9.381e3, expected_status, "off");
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3369", "[highs_hipo]") {
  // min   x
  // s.t.  x >= 1
  //       . <= 5 (empty row)

  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 2;
  lp.col_cost_ = {1};
  lp.col_lower_ = {-kHighsInf};
  lp.col_upper_ = {+kHighsInf};
  lp.row_lower_ = {1, -kHighsInf};
  lp.row_upper_ = {+kHighsInf, 5};
  lp.a_matrix_.start_ = {0, 1};
  lp.a_matrix_.index_ = {0};
  lp.a_matrix_.value_ = {1};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.setOptionValue("solver", "hipo");
  h.setOptionValue("run_crossover", "off");
  h.setOptionValue("presolve", "off");
  HighsStatus status = h.run();
  REQUIRE(status == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);

  // hipo used to fail after many iterations and restart with ipx because the
  // slack of the empty row was set incorrectly in the post-processing.
  REQUIRE(h.getInfo().ipm_iteration_count < 10);
}

TEST_CASE("issue-3749", "[highs_hipo]") {
  // max x0 + x1 - x0^2 - x1^2 - x0 x1
  // s.t. x0 + x1 <= 10, 0 <= x <= 10
  // optimum 1/3 at (1/3, 1/3)
  HighsModel model1;
  model1.lp_.num_col_ = 2;
  model1.lp_.num_row_ = 1;
  model1.lp_.col_cost_ = {1, 1};
  model1.lp_.col_lower_ = {0, 0};
  model1.lp_.col_upper_ = {10, 10};
  model1.lp_.row_lower_ = {-kHighsInf};
  model1.lp_.row_upper_ = {10};
  model1.lp_.a_matrix_.start_ = {0, 1, 2};
  model1.lp_.a_matrix_.index_ = {0, 0};
  model1.lp_.a_matrix_.value_ = {1, 1};
  model1.hessian_.dim_ = 2;
  model1.hessian_.format_ = HessianFormat::kTriangular;
  model1.hessian_.start_ = {0, 2, 3};
  model1.hessian_.index_ = {0, 1, 1};
  model1.hessian_.value_ = {-2, -1, -2};

  // max x0 + 2 x1 - 0.5 x2 + 0.5 x'Qx, Q = [-2 -1 0; -1 -3 1; 0 1 -2]
  // s.t. x0 + x1 + x2 <= 3, 0 <= x0, x1 <= 10, x2 = 2
  // optimum -2.5 at (0, 1, 2)
  HighsModel model2;
  model2.lp_.num_col_ = 3;
  model2.lp_.num_row_ = 1;
  model2.lp_.col_cost_ = {1, 2, -0.5};
  model2.lp_.col_lower_ = {0, 0, 2};
  model2.lp_.col_upper_ = {10, 10, 2};
  model2.lp_.row_lower_ = {-kHighsInf};
  model2.lp_.row_upper_ = {3};
  model2.lp_.a_matrix_.start_ = {0, 1, 2, 3};
  model2.lp_.a_matrix_.index_ = {0, 0, 0};
  model2.lp_.a_matrix_.value_ = {1, 1, 1};
  model2.hessian_.dim_ = 3;
  model2.hessian_.format_ = HessianFormat::kTriangular;
  model2.hessian_.start_ = {0, 2, 4, 5};
  model2.hessian_.index_ = {0, 1, 1, 2, 2};
  model2.hessian_.value_ = {-2, -1, -3, 1, -2};

  const std::vector<std::pair<HighsModel, double>> tests = {{model1, 1.0 / 3.0},
                                                            {model2, -2.5}};
  const double tol = 1e-6;

  auto solve = [](const HighsModel& model, HighsSolution& solution, double& obj,
                  HighsInt& iter) {
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", kHipoString);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("time_limit", 5);
    REQUIRE(h.passModel(model) == HighsStatus::kOk);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    solution = h.getSolution();
    obj = h.getObjectiveValue();
    iter = h.getInfo().ipm_iteration_count;
    h.resetThreadScheduler(true);
  };

  for (const auto& test : tests) {
    HighsModel max_model = test.first;
    max_model.lp_.sense_ = ObjSense::kMaximize;

    HighsModel min_model = test.first;
    min_model.lp_.sense_ = ObjSense::kMinimize;
    for (double& val : min_model.lp_.col_cost_) val = -val;
    for (double& val : min_model.hessian_.value_) val = -val;

    HighsSolution max_sol, min_sol;
    double max_obj, min_obj;
    HighsInt max_iter, min_iter;
    solve(max_model, max_sol, max_obj, max_iter);
    solve(min_model, min_sol, min_obj, min_iter);

    REQUIRE(std::abs(max_obj - test.second) < tol);
    REQUIRE(std::abs(max_obj + min_obj) < tol);
    REQUIRE(max_iter == min_iter);

    // primal values coincide, duals have opposite sign
    for (HighsInt i = 0; i < max_model.lp_.num_col_; ++i) {
      REQUIRE(std::abs(max_sol.col_value[i] - min_sol.col_value[i]) < tol);
      REQUIRE(std::abs(max_sol.col_dual[i] + min_sol.col_dual[i]) < tol);
    }
    for (HighsInt i = 0; i < max_model.lp_.num_row_; ++i) {
      REQUIRE(std::abs(max_sol.row_value[i] - min_sol.row_value[i]) < tol);
      REQUIRE(std::abs(max_sol.row_dual[i] + min_sol.row_dual[i]) < tol);
    }
  }
}

TEST_CASE("issue-3718", "[highs_hipo]") {
  // HiPO was stagnating, kktCheck accepted the solution anyway, but the
  // tolerance was slightly violated.

  Highs highs;
  highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  highs.setOptionValue("solve_relaxation", true);
  highs.setOptionValue("run_crossover", kHighsOffString);
  runHipoTest(highs, "3015.mps", -1.407998e+06);
  REQUIRE(highs.getInfo().primal_dual_objective_error < 1e-7);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3736", "[highs_hipo]") {
  // HiPO was stopping with a nan when using the uplooking factorisation.

  Highs highs;
  highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  highs.setOptionValue("run_crossover", kHighsOffString);
  highs.setOptionValue(kHipoFactorString, kHipoFactorUplooking);
  runHipoTest(highs, "3736.mps", 8, HighsModelStatus::kOptimal,
              kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3746", "[highs_hipo]") {
  // HiPO was reporting infeasible for these models

  Highs highs;
  highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  runHipoTest(highs, "3746-small.mps", 0, HighsModelStatus::kOptimal,
              kHighsOffString);
  runHipoTest(highs, "3746.mps", 0, HighsModelStatus::kOptimal,
              kHighsOffString);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3747", "[highs_hipo]") {
  // HiPO was not running the QP kkt check, so the optimal status was changed to
  // unknown.

  Highs highs;
  highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  runHipoTest(highs, "3747.mps", 1.05e11);
  highs.resetThreadScheduler(true);
}

TEST_CASE("issue-3864", "[highs_hipo]") {
  // Artificial bounds of large free variables moved at every iteration and
  // HiPO ended Unknown.

  Highs highs;
  highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  highs.setOptionValue("run_crossover", kHighsOffString);
  runHipoTest(highs, "3864.mps", -2.7527395840e+09);
  highs.resetThreadScheduler(true);
}

// A stop callback that returns nonzero stops the METIS and AMD orderings,
// which then fail. HiPO uses this for its time limit. The matrix is a grid
// Laplacian, large enough that both orderings check the callback
TEST_CASE("test-hipo-ordering-stop", "[highs_hipo]") {
  if (!HighsExternalApi::isAvailable<HighsExtras::metis>() ||
      !HighsExternalApi::isAvailable<HighsExtras::amd>())
    return;
  // Lower triangle, with the diagonal, in CSC format
  const hipo::Int m = 300;
  const hipo::Int n = m * m;
  std::vector<hipo::Int> ptr = {0};
  std::vector<hipo::Int> rows;
  for (hipo::Int k = 0; k < n; k++) {
    rows.push_back(k);
    if (k % m < m - 1) rows.push_back(k + 1);
    if (k + m < n) rows.push_back(k + m);
    ptr.push_back(static_cast<hipo::Int>(rows.size()));
  }
  const hipo::Int nz = static_cast<hipo::Int>(rows.size());
  std::vector<hipo::Int> perm(n);

  hipo::FHsolver FH;
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm.data(), false,
                          0) == 0);
  REQUIRE(FH.reorderAmd(n, nz, rows.data(), ptr.data(), perm.data(), false) ==
          0);

  FH.setStopCallback([](void*) { return 1; });
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm.data(), false,
                          0) != 0);
  REQUIRE(FH.reorderAmd(n, nz, rows.data(), ptr.data(), perm.data(), false) !=
          0);
}

TEST_CASE("test-hipo-parallel-metis", "[highs_hipo]") {
  // The METIS ordering is the same in serial and in parallel
  if (!HighsExternalApi::isAvailable<HighsExtras::metis>()) return;

  // A running scheduler keeps its number of threads, so restart it with 4
  HighsTaskExecutor::shutdown(true);
  highs::parallel::initialize_scheduler(4);

  // Lower triangle of a 2D grid, with the diagonal, in CSC format, large
  // enough for the subgraphs to be ordered in parallel
  const hipo::Int m = 300;
  const hipo::Int n = m * m;
  std::vector<hipo::Int> ptr = {0};
  std::vector<hipo::Int> rows;
  for (hipo::Int k = 0; k < n; k++) {
    rows.push_back(k);
    if (k % m < m - 1) rows.push_back(k + 1);
    if (k + m < n) rows.push_back(k + m);
    ptr.push_back(static_cast<hipo::Int>(rows.size()));
  }
  const hipo::Int nz = static_cast<hipo::Int>(rows.size());
  std::vector<hipo::Int> perm_serial(n);
  std::vector<hipo::Int> perm_parallel(n);

  hipo::FHsolver FH;
  FH.setParallelMetis(false);
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm_serial.data(),
                          false, 0) == 0);
  FH.setParallelMetis(true);
  REQUIRE(FH.reorderMetis(n, nz, rows.data(), ptr.data(), perm_parallel.data(),
                          false, 0) == 0);
  REQUIRE(perm_serial == perm_parallel);

  HighsTaskExecutor::shutdown(true);
}

// Full adjacency lists, without diagonal, of the graph with the given edges
static void fullGraph(hipo::Int n,
                      const std::vector<std::pair<hipo::Int, hipo::Int>>& edges,
                      std::vector<hipo::Int>& ptr,
                      std::vector<hipo::Int>& rows) {
  std::vector<std::set<hipo::Int>> adj(n);
  for (const auto& e : edges) {
    if (e.first == e.second) continue;
    adj[e.first].insert(e.second);
    adj[e.second].insert(e.first);
  }
  ptr.assign(1, 0);
  rows.clear();
  for (const auto& a : adj) {
    rows.insert(rows.end(), a.begin(), a.end());
    ptr.push_back(static_cast<hipo::Int>(rows.size()));
  }
}

TEST_CASE("test-hipo-graph-reduction", "[highs_hipo]") {
  using Edges = std::vector<std::pair<hipo::Int, hipo::Int>>;
  std::vector<hipo::Int> ptr, rows;
  hipo::GraphReduction reduction;

  // Paths, cycles and trees have an empty core, a clique is its own core
  const hipo::Int n = 50;
  Edges path, cycle, tree, clique;
  for (hipo::Int i = 1; i < n; i++) {
    path.push_back({i - 1, i});
    cycle.push_back({i, (i + 1) % n});
    tree.push_back({(i - 1) / 3, i});
    for (hipo::Int j = 0; j < i; j++) clique.push_back({i, j});
  }
  cycle.push_back({0, 1});
  for (const Edges& edges : {Edges{}, path, cycle, tree}) {
    fullGraph(n, edges, ptr, rows);
    reduction.run(n, ptr.data(), rows.data());
    REQUIRE(reduction.core().empty());
    REQUIRE(reduction.corePtr() == std::vector<hipo::Int>{0});
    REQUIRE(reduction.eliminated().size() == static_cast<size_t>(n));
  }
  fullGraph(n, clique, ptr, rows);
  reduction.run(n, ptr.data(), rows.data());
  REQUIRE(reduction.eliminated().empty());
  REQUIRE(reduction.corePtr() == ptr);
  REQUIRE(reduction.coreRows() == rows);

  // Random sparse graphs: compare with an elimination done with sets
  HighsRandom random(7);
  for (hipo::Int trial = 0; trial < 100; trial++) {
    const hipo::Int size = 1 + random.integer(60);
    Edges edges;
    const hipo::Int num_edges = random.integer(2 * size + 1);
    for (hipo::Int k = 0; k < num_edges; k++)
      edges.push_back({random.integer(size), random.integer(size)});
    fullGraph(size, edges, ptr, rows);
    reduction.run(size, ptr.data(), rows.data());

    std::vector<std::set<hipo::Int>> adj(size);
    for (hipo::Int v = 0; v < size; v++)
      adj[v].insert(rows.begin() + ptr[v], rows.begin() + ptr[v + 1]);
    for (hipo::Int v : reduction.eliminated()) {
      REQUIRE(adj[v].size() <= 2);
      for (hipo::Int u : adj[v]) {
        for (hipo::Int w : adj[v])
          if (u != w) adj[u].insert(w);
        adj[u].erase(v);
      }
      adj[v].clear();
    }

    // every vertex is either eliminated or in the core, once
    std::vector<hipo::Int> count(size, 0);
    for (hipo::Int v : reduction.eliminated()) count[v]++;
    for (hipo::Int v : reduction.core()) count[v]++;
    REQUIRE(count == std::vector<hipo::Int>(size, 1));

    const std::vector<hipo::Int>& core = reduction.core();
    for (size_t i = 0; i < core.size(); i++) {
      std::multiset<hipo::Int> found;
      for (hipo::Int p = reduction.corePtr()[i]; p < reduction.corePtr()[i + 1];
           p++)
        found.insert(core[reduction.coreRows()[p]]);
      REQUIRE(found.size() > 2);
      REQUIRE(found == std::multiset<hipo::Int>(adj[core[i]].begin(),
                                                adj[core[i]].end()));
    }
  }

  // Ordering of a graph with an empty core and of one that is its own core
  if (!HighsExternalApi::isAvailable<HighsExtras::metis>()) return;
  hipo::FHsolver FH;
  for (const Edges& edges : {tree, clique}) {
    fullGraph(n, edges, ptr, rows);
    std::vector<hipo::Int> perm(n, -1);
    REQUIRE(FH.reorderMetis(n, ptr.back(), rows.data(), ptr.data(), perm.data(),
                            true, 0) == 0);
    std::set<hipo::Int> distinct(perm.begin(), perm.end());
    REQUIRE(distinct.size() == static_cast<size_t>(n));
    REQUIRE(*distinct.begin() == 0);
    REQUIRE(*distinct.rbegin() == n - 1);
  }
}

// Number of edges that eliminating the vertices in the order perm adds
static size_t eliminationFill(const hipo::Int n,
                              const std::vector<hipo::Int>& ptr,
                              const std::vector<hipo::Int>& rows,
                              const std::vector<hipo::Int>& perm) {
  std::vector<std::set<hipo::Int>> adj(n);
  for (hipo::Int v = 0; v < n; v++)
    adj[v].insert(rows.begin() + ptr[v], rows.begin() + ptr[v + 1]);
  std::vector<bool> eliminated(n, false);
  size_t fill = 0;
  for (const hipo::Int v : perm) {
    std::vector<hipo::Int> later;
    for (const hipo::Int u : adj[v])
      if (!eliminated[u]) later.push_back(u);
    for (size_t i = 0; i < later.size(); i++)
      for (size_t j = i + 1; j < later.size(); j++)
        if (adj[later[i]].insert(later[j]).second) {
          adj[later[j]].insert(later[i]);
          fill++;
        }
    eliminated[v] = true;
  }
  return fill;
}

TEST_CASE("test-hipo-graph-reduction-ordering", "[highs_hipo]") {
  // reorderMetis orders the vertices of degree <= 2 that the graph reduction
  // eliminates first, in the order of the reduction, and gives METIS only
  // the core: a long path (empty core) is ordered without fill, which nested
  // dissection of the whole path does not do
  if (!HighsExternalApi::isAvailable<HighsExtras::metis>()) return;
  using Edges = std::vector<std::pair<hipo::Int, hipo::Int>>;
  std::vector<hipo::Int> ptr, rows;
  hipo::FHsolver FH;

  const hipo::Int n_path = 2000;
  Edges path;
  for (hipo::Int i = 1; i < n_path; i++) path.push_back({i - 1, i});
  fullGraph(n_path, path, ptr, rows);
  std::vector<hipo::Int> perm(n_path, -1);
  REQUIRE(FH.reorderMetis(n_path, ptr.back(), rows.data(), ptr.data(),
                          perm.data(), true, 0) == 0);
  REQUIRE(eliminationFill(n_path, ptr, rows, perm) == 0);

  // A grid with paths hanging from its corners: the paths come first in the
  // permutation, in the order of the reduction, then the grid
  const hipo::Int m = 20;
  const hipo::Int n_grid = m * m;
  const hipo::Int tail = 30;
  const hipo::Int n = n_grid + 4 * tail;
  Edges edges;
  for (hipo::Int k = 0; k < n_grid; k++) {
    if (k % m < m - 1) edges.push_back({k, k + 1});
    if (k + m < n_grid) edges.push_back({k, k + m});
  }
  const hipo::Int corner[4] = {0, m - 1, n_grid - m, n_grid - 1};
  for (hipo::Int c = 0; c < 4; c++) {
    hipo::Int previous = corner[c];
    for (hipo::Int i = 0; i < tail; i++) {
      const hipo::Int v = n_grid + c * tail + i;
      edges.push_back({previous, v});
      previous = v;
    }
  }
  fullGraph(n, edges, ptr, rows);
  hipo::GraphReduction reduction;
  reduction.run(n, ptr.data(), rows.data());
  const std::vector<hipo::Int>& eliminated = reduction.eliminated();
  REQUIRE(eliminated.size() >= static_cast<size_t>(4 * tail));
  perm.assign(n, -1);
  REQUIRE(FH.reorderMetis(n, ptr.back(), rows.data(), ptr.data(), perm.data(),
                          true, 0) == 0);
  REQUIRE(std::vector<hipo::Int>(
              perm.begin(), perm.begin() + eliminated.size()) == eliminated);
  std::set<hipo::Int> distinct(perm.begin(), perm.end());
  REQUIRE(distinct.size() == static_cast<size_t>(n));
  REQUIRE(*distinct.begin() == 0);
  REQUIRE(*distinct.rbegin() == n - 1);
}

TEST_CASE("test-hipo-linear-solver", "[highs_hipo]") {
  // problem size
  const HighsInt n = 5;
  const HighsInt nz = 10;

  // define the lower triangle in CSC format, with 0-based indexing
  HighsInt ptr[n + 1] = {0, 3, 5, 8, 9, 10};
  HighsInt rows[nz] = {0, 2, 3, 1, 2, 2, 3, 4, 3, 4};
  double vals[nz] = {5, 3, 4, 3, 2, 9, -1, 1, 8, 1};

  // matrix is spd, so expect all pivots to be positive
  HighsInt signs[n] = {1, 1, 1, 1, 1};

  // rhs and expected solution
  double rhs[n] = {1, 2, 3, 4, 5};
  const double lhs[n] = {0.457627118644068, 1.118644067796610,
                         -0.677966101694915, 0.186440677966102,
                         5.677966101694915};

  // initialise with default number of threads
  const int num_threads = 0;
  int initialise_status = FactorHighs_initialise(num_threads);
  if (initialise_status != 0) return;

  void* S = FactorHighs_symbolic_create();
  void* FH = FactorHighs_create();

  // set options
  const int logging_on = dev_run;
  FactorHighs_setLogging(FH, logging_on);

  const int block_size = 64;
  FactorHighs_setBlockSize(FH, block_size);

  const int pivoting_off = 0;
  FactorHighs_setPivoting(FH, pivoting_off);

  FactorHighs_setRegularisation(FH, 0.0, 0.0);

  const int parallel_tree = 1, parallel_node = 1;
  FactorHighs_setParallel(FH, parallel_tree, parallel_node);

  const int parallel_forward = 1, parallel_backward = 1, parallel_diag = 1;
  FactorHighs_setParallelSolve(FH, parallel_forward, parallel_backward,
                               parallel_diag);

  // compute ordering with metis
  HighsInt perm[n];
  HighsInt metis_status = FactorHighs_reorderMetis(FH, n, nz, rows, ptr, perm);
  REQUIRE(metis_status == 0);

  // perform analyse phase
  HighsInt analyse_status =
      FactorHighs_analyse(FH, S, n, nz, rows, ptr, signs, perm);
  REQUIRE(analyse_status == 0);

  // print extended statistics of symbolic factorisation
  int verbose = 1;
  FactorHighs_symbolic_print(FH, S, verbose);

  // factorise the matrix
  HighsInt factorise_status =
      FactorHighs_factorise(FH, S, n, nz, rows, ptr, vals);
  REQUIRE(factorise_status == 0);

  // compute the inertia of the factorisation
  HighsInt pos, neg, zero;
  double zero_tolerance = 1e-16;
  FactorHighs_inertia(FH, &pos, &neg, &zero, zero_tolerance);

  // triangular solve
  int solve_status = FactorHighs_solve(FH, rhs, 1);
  REQUIRE(solve_status == 0);

  // compute error
  double error = 0.0;
  for (int i = 0; i < n; ++i) error += fabs(rhs[i] - lhs[i]);
  REQUIRE(error < 1e-12);

  // terminate
  FactorHighs_symbolic_destroy(S);
  FactorHighs_destroy(FH);
  FactorHighs_terminate();
}

TEST_CASE("test-hipo-serial-blas", "[highs_hipo]") {
  // Test that HiPO forces OpenBLAS to run in serial, unless
  // hipo_serial_blas is false
  if (!HighsExternalApi::isAvailable<HighsExtras::blas>() ||
      !is_substring_case(HighsExtras::blas::getInfo()->provider, "openblas"))
    return;

  const int initial_threads = HighsExtras::blas::openblas_set_num_threads(0);

  Highs highs;
  bool hipo_serial_blas;
  highs.getOptionValue("hipo_serial_blas", hipo_serial_blas);
  REQUIRE(hipo_serial_blas);

  // By default, HiPO sets the number of OpenBLAS threads to 1
  const int multiple_threads = HighsExtras::blas::openblas_set_num_threads(2);
  runHipoTest(highs, "afiro.mps", -464.753);
  REQUIRE(HighsExtras::blas::openblas_set_num_threads(0) == 1);

  // OpenBLAS may be limited to a single thread, in which case the opt-out
  // cannot be observed
  if (multiple_threads > 1) {
    // With hipo_serial_blas false, HiPO leaves the number of threads
    // unchanged
    REQUIRE(HighsExtras::blas::openblas_set_num_threads(2) == multiple_threads);
    highs.setOptionValue("hipo_serial_blas", false);
    highs.clearSolver();
    runHipoTest(highs, "afiro.mps", -464.753);
    REQUIRE(HighsExtras::blas::openblas_set_num_threads(0) == multiple_threads);
  }

  HighsExtras::blas::openblas_set_num_threads(initial_threads);
  highs.resetThreadScheduler(true);
}

// gtopt fork: HiPO stops with "no progress" (tolerances it cannot meet), its
// IPX restart stops with no progress too. With ipm_no_progress_crossover
// (default true) IPX crossover runs from the final iterate and the simplex
// clean-up starts from that basis; with false the clean-up has no basis.
static void solveHipoNoProgress(Highs& h, const std::string& model,
                                const bool no_progress_crossover) {
  h.clearModel();
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("threads", 1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("run_crossover", kHighsOnString);
  h.setOptionValue("solve_relaxation", true);
  h.setOptionValue("primal_feasibility_tolerance", 1e-10);
  h.setOptionValue("dual_feasibility_tolerance", 1e-10);
  h.setOptionValue("ipm_optimality_tolerance", 1e-12);
  h.setOptionValue("start_crossover_tolerance", 1e-12);
  h.setOptionValue("ipm_no_progress_crossover", no_progress_crossover);
  // The adaptive engine converges on 3015 even with these tolerances
  h.setOptionValue("hipo_engine", kHipoEngineV1);
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/" + model;
  REQUIRE(h.readModel(filename) == HighsStatus::kOk);
  h.run();
}

TEST_CASE("hipo-no-progress-crossover", "[test_hipo]") {
  Highs h;
  const double optimal_objective = -1.4079979505e+06;
  // 3015: crossover is imprecise, simplex cleans up from its basis
  solveHipoNoProgress(h, "3015.mps", false);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().crossover_iteration_count == 0);
  const HighsInt legacy_simplex_iterations =
      h.getInfo().simplex_iteration_count;

  solveHipoNoProgress(h, "3015.mps", true);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(h.getInfo().objective_function_value - optimal_objective) <
          1e-6 * std::abs(optimal_objective));
  const HighsInt crossover_iterations = h.getInfo().crossover_iteration_count;
  const HighsInt simplex_iterations = h.getInfo().simplex_iteration_count;
  if (dev_run)
    printf("3015: legacy %d simplex; fixed %d crossover + %d simplex\n",
           int(legacy_simplex_iterations), int(crossover_iterations),
           int(simplex_iterations));
  REQUIRE(crossover_iterations > 0);
  REQUIRE(simplex_iterations + crossover_iterations <
          legacy_simplex_iterations);

  // issue-3634: crossover from the stalled iterate is optimal, no clean-up
  solveHipoNoProgress(h, "issue-3634.mps", true);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().basis_validity == kBasisValidityValid);
  REQUIRE(h.getInfo().crossover_iteration_count > 0);
  REQUIRE(h.getInfo().simplex_iteration_count == 0);
  REQUIRE(std::abs(h.getInfo().objective_function_value - 5.4694658164e+06) <
          1e-6 * 5.4694658164e+06);

  h.resetThreadScheduler(true);
}

// Solve with the adaptive engine, crossover on, HiPO stopped by an iteration
// limit as soon as it is optimal but before IPX would accept its point.
// Returns the log lines of the crossover shortcut
static std::string solveHipoShortcut(Highs& h, const std::string& model,
                                     const HighsInt iteration_limit,
                                     const double tolerance,
                                     const double max_work = 100,
                                     const double start_tolerance = 1e-12) {
  h.clearSolver();
  h.setOptionValue("output_flag", true);
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  h.setOptionValue("run_crossover", kHighsOnString);
  h.setOptionValue("timeless_log", kHighsOnString);
  h.setOptionValue("solve_relaxation", true);
  h.setOptionValue("start_crossover_tolerance", start_tolerance);
  h.setOptionValue("ipm_iteration_limit", iteration_limit);
  REQUIRE(h.setOptionValue("hipo_crossover_shortcut_tolerance", tolerance) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue("hipo_crossover_shortcut_cleanup_max_work",
                           max_work) == HighsStatus::kOk);
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/" + model;
  REQUIRE(h.readModel(filename) != HighsStatus::kError);
  std::string log;
  h.setCallback([&](int callback_type, const std::string& message,
                    const HighsCallbackOutput*, HighsCallbackInput*, void*) {
    if (callback_type != kCallbackLogging) return;
    if (message.find("shortcut") != std::string::npos ||
        message.find("Crossover start:") != std::string::npos ||
        message.find("IPM accepts the checked") != std::string::npos)
      log += message;
  });
  h.startCallback(kCallbackLogging);
  h.run();
  h.stopCallback(kCallbackLogging);
  return log;
}

static bool shortcutUsed(const std::string& log) {
  return log.find("Crossover shortcut used") != std::string::npos;
}

static bool shortcutUndone(const std::string& log) {
  return log.find("continue from the HiPO point without") != std::string::npos;
}

// The first iteration limit at which HiPO stops optimal with the shortcut
// used, or -1
static HighsInt shortcutIterationLimit(Highs& h, const std::string& model,
                                       const HighsInt from, const HighsInt to) {
  for (HighsInt limit = from; limit <= to; limit++)
    if (shortcutUsed(solveHipoShortcut(h, model, limit, 1e10))) return limit;
  return -1;
}

// The defaults since gtopt-1.16.1-dse.5 (the crossover shortcut was off in
// dse.10)
TEST_CASE("test-dse5-defaults", "[highs_hipo]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  double value;
  REQUIRE(h.getOptionValue("hipo_crossover_shortcut_tolerance", value) ==
          HighsStatus::kOk);
  REQUIRE(value == 1e-6);
  REQUIRE(h.getOptionValue("hipo_crossover_shortcut_cleanup_max_work", value) ==
          HighsStatus::kOk);
  REQUIRE(value == 100);
  REQUIRE(h.getOptionValue("dual_steepest_edge_initial_weights_max_work",
                           value) == HighsStatus::kOk);
  REQUIRE(value == 10);
  HighsInt weights;
  REQUIRE(h.getOptionValue("dual_steepest_edge_initial_weights", weights) ==
          HighsStatus::kOk);
  REQUIRE(weights == kDualSteepestEdgeInitialWeightsExact);
  std::string engine;
  REQUIRE(h.getOptionValue("hipo_engine", engine) == HighsStatus::kOk);
  REQUIRE(engine == kHipoEngineV1);
  // A MIP's LP solvers get the same values
  REQUIRE(h.getOptions().hipo_crossover_shortcut_tolerance == 1e-6);
  REQUIRE(h.getOptions().dual_steepest_edge_initial_weights_max_work == 10);
}

TEST_CASE("test-hipo-crossover-shortcut", "[highs_hipo]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  double value;
  h.getOptionValue("hipo_crossover_shortcut_tolerance", value);
  REQUIRE(value == 1e-6);
  h.getOptionValue("hipo_crossover_shortcut_cleanup_max_work", value);
  REQUIRE(value == 100);
  REQUIRE(h.setOptionValue("hipo_crossover_shortcut_tolerance", -1.0) ==
          HighsStatus::kError);
  REQUIRE(h.setOptionValue("hipo_crossover_shortcut_cleanup_max_work", -1.0) ==
          HighsStatus::kError);

  // 25fv47 stopped once optimal: IPX has no iteration left, so without the
  // shortcut there is no basis; with it, crossover starts from HiPO's point
  const HighsInt limit = shortcutIterationLimit(h, "25fv47.mps", 15, 40);
  REQUIRE(limit > 0);
  std::string log = solveHipoShortcut(h, "25fv47.mps", limit, 0);
  // Off: HiPO says nothing about the shortcut
  REQUIRE(log.find("Crossover shortcut") == std::string::npos);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kIterationLimit);
  const HighsInt off_ipm_iterations = h.getInfo().ipm_iteration_count;

  log = solveHipoShortcut(h, "25fv47.mps", limit, 1e-6);
  REQUIRE(shortcutUsed(log));
  REQUIRE(!shortcutUndone(log));
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().basis_validity == kBasisValidityValid);
  REQUIRE(h.getInfo().ipm_iteration_count == off_ipm_iterations);
  REQUIRE(h.getInfo().crossover_iteration_count > 0);
  REQUIRE(std::abs(h.getInfo().objective_function_value - 5.5018458883e+03) <
          1e-8 * 5.5018458883e+03);

  // A tolerance below the infeasibility after dropping: not used, as off
  log = solveHipoShortcut(h, "25fv47.mps", limit, 1e-12);
  REQUIRE(log.find("Crossover shortcut not used") != std::string::npos);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kIterationLimit);

  // Without the iteration limit HiPO reaches the crossover tolerance itself:
  // the shortcut is not used and the solve is the same as with it off
  solveHipoShortcut(h, "25fv47.mps", kHighsIInf, 0);
  const HighsSolution off_solution = h.getSolution();
  const HighsInfo off_info = h.getInfo();
  log = solveHipoShortcut(h, "25fv47.mps", kHighsIInf, 1e-6);
  REQUIRE(!shortcutUsed(log));
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().ipm_iteration_count == off_info.ipm_iteration_count);
  REQUIRE(h.getInfo().crossover_iteration_count ==
          off_info.crossover_iteration_count);
  REQUIRE(h.getSolution().col_value == off_solution.col_value);
  REQUIRE(h.getSolution().row_dual == off_solution.row_dual);

  // Infeasible LPs stay infeasible
  for (const std::string model : {"bgetam.mps", "forest6.mps", "klein1.mps"}) {
    solveHipoShortcut(h, model, kHighsIInf, 1e10);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
  }
  h.resetThreadScheduler(true);
}

// The work of the clean-up after the shortcut, from its log line, in
// multiples of the factorization work, or -1
static double shortcutCleanupWork(const std::string& log) {
  const std::string key = "work ";
  const size_t at = log.find("Clean-up after the HiPO crossover shortcut");
  if (at == std::string::npos) return -1;
  const size_t w = log.find(key, at);
  if (w == std::string::npos) return -1;
  return std::atof(log.c_str() + w + key.size());
}

// The number that follows key in the log, or -1
static double numberAfter(const std::string& log, const std::string& key) {
  const size_t at = log.find(key);
  return at == std::string::npos ? -1
                                 : std::atof(log.c_str() + at + key.size());
}

TEST_CASE("test-hipo-ipx-start-near-zero", "[highs_hipo]") {
  // HiPO ends with a slack of 2e-307. IPX took it as it was, z/x overflowed,
  // and the variable had scaling factor zero, like a fixed one: the IPX
  // iterations failed and, in dse.8, there was a solution but no basis. In a
  // build with asserts the solve was aborted
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 4;
  lp.col_cost_ = {0, 0, 0, 0.320159780133, 18.218073426, 0};
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, kHighsInf);
  lp.row_lower_ = {3.508122277543698, -59.342242152452229, 146.4691107680365,
                   149.97723310111846};
  lp.row_upper_ = {3.508122277543698, -59.342242152452229, kHighsInf,
                   149.97723310111846};
  const double a = -0.057883355926990135;
  const double b = 3.6704072799442611;
  const double c = -0.061010652302240544;
  const double d = 1.1575025627910973;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 3, 4, 5, 9};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 5, 5, 0, 1, 2};
  lp.a_matrix_.value_ = {a, b, c, -0.026812369676387515, d, d, a, b, c};
  Highs h;
  h.setOptionValue("log_to_console", dev_run);
  std::string log;
  h.setCallback([&](int callback_type, const std::string& message,
                    const HighsCallbackOutput*, HighsCallbackInput*,
                    void*) { log += message; });
  h.startCallback(kCallbackLogging);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  h.setOptionValue("run_crossover", kHighsOnString);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().basis_validity == kBasisValidityValid);
  REQUIRE(std::abs(h.getInfo().objective_function_value - 708.5908269) < 1e-5);
  REQUIRE(log.find("Running crossover") != std::string::npos);
  REQUIRE(log.find("IPX gave no basis") == std::string::npos);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-crossover-failure", "[highs_hipo]") {
  // Crossover fails on this badly scaled LP, both after the IPX iterations and
  // from HiPO's point. That ended the whole solve with "Solve error". HiPO
  // solves the LP, so the result is its solution whatever crossover and the
  // simplex clean-up do: here simplex finds the LP infeasible. With the
  // crossover shortcut on, that solution was lost and the status "Infeasible"
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/crossover-failure.lp";
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  h.setOptionValue("run_crossover", kHighsOnString);
  for (const double shortcut : {0.0, 1e-6}) {
    CAPTURE(shortcut);
    h.setOptionValue("hipo_crossover_shortcut_tolerance", shortcut);
    REQUIRE(h.readModel(model_file) != HighsStatus::kError);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
    REQUIRE(std::abs(h.getInfo().objective_function_value - 2411.14) < 0.1);
  }
  h.resetThreadScheduler(true);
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

TEST_CASE("test-hipo-no-endless-iterations", "[highs_hipo]") {
  // With the engine v1, the directions of some of these LPs leave the primal
  // residual as it is, although the steps are not short: HiPO did not end
  const HighsInt max_iter = 700;
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("threads", 1);
  HighsInt num_iter = 0;
  h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                    HighsCallbackInput* in, void*) {
    num_iter = std::max(num_iter, HighsInt(out->ipm_iteration_count));
    in->user_interrupt = num_iter > max_iter;
  });
  h.startCallback(kCallbackIpmInterrupt);
  for (const std::string engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    HighsInt num_endless = 0;
    h.setOptionValue("hipo_engine", engine);
    for (const HighsInt num_period : {4, 12})
      for (const HighsInt num_generator : {2, 6})
        for (const double exponent : {52.0, 58.0, 63.0})
          for (HighsInt seed = 1; seed <= 12; ++seed) {
            CAPTURE(engine, num_period, num_generator, exponent, seed);
            num_iter = 0;
            h.passModel(hugeValueLp(num_period, num_generator,
                                    std::pow(2.0, exponent), seed));
            h.run();
            if (num_iter > max_iter)
              num_endless++;
            else
              // the solve goes on after HiPO ends
              REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
          }
    CHECK(num_endless == 0);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-interrupt-in-correctors", "[highs_hipo]") {
  // The interrupt is checked in each iteration before the predictor, before
  // the correctors and before each corrector, and in the starting point
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("run_crossover", kHighsOffString);
  h.setOptionValue("threads", 1);
  h.readModel(std::string(HIGHS_DIR) + "/check/instances/adlittle.mps");
  std::vector<HighsInt> num_check;
  HighsInt stop_at = 0;
  HighsInt call = 0;
  h.setCallback([&](int, const std::string&, const HighsCallbackOutput* out,
                    HighsCallbackInput* in, void*) {
    const HighsInt iter = out->ipm_iteration_count;
    if (iter >= 0) {
      if (iter >= HighsInt(num_check.size())) num_check.resize(iter + 1);
      num_check[iter]++;
    }
    REQUIRE((stop_at == 0 || call < stop_at));
    in->user_interrupt = ++call == stop_at;
  });
  h.startCallback(kCallbackIpmInterrupt);
  for (const std::string engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    CAPTURE(engine);
    h.setOptionValue("hipo_engine", engine);
    num_check.clear();
    stop_at = call = 0;
    h.clearSolver();
    h.run();
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const HighsInt num_call = call;
    const HighsInt num_iter = h.getInfo().ipm_iteration_count;
    // before the solve, before, in and after the starting point, and before the
    // first iteration
    REQUIRE(num_check[0] == 5);
    // an iteration without correctors has three checks
    REQUIRE(*std::max_element(num_check.begin() + 1,
                              num_check.begin() + num_iter) > 3);
    for (stop_at = 1; stop_at <= num_call; ++stop_at) {
      CAPTURE(stop_at, num_call);
      call = 0;
      h.clearSolver();
      h.run();
      REQUIRE(call == stop_at);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kInterrupt);
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-nan-direction-near-optimum", "[highs_hipo]") {
  // The direction is nan near the optimal solution of these ill-conditioned
  // LPs, with both factorisations. That was an internal error, and the iterate
  // was lost
  Highs reader;
  reader.setOptionValue("output_flag", dev_run);
  reader.setOptionValue("small_matrix_value", 1e-12);
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/crossover-failure.lp";
  REQUIRE(reader.readModel(model_file) != HighsStatus::kError);
  HighsLp lp = reader.getLp();
  lp.integrality_.clear();
  for (const unsigned seed : {12, 56, 57, 70, 72, 82}) {
    for (const std::string presolve : {kHighsOffString, kHighsOnString}) {
      CAPTURE(seed, presolve);
      Highs h;
      h.setOptionValue("output_flag", dev_run);
      h.setOptionValue("threads", 1);
      h.setOptionValue("small_matrix_value", 1e-12);
      h.setOptionValue("solver", kHipoString);
      h.setOptionValue("presolve", presolve);
      REQUIRE(h.passModel(perturbedLp(lp, seed, 1e-12)) == HighsStatus::kOk);
      REQUIRE(h.run() != HighsStatus::kError);
      REQUIRE((h.getModelStatus() == HighsModelStatus::kOptimal ||
               h.getModelStatus() == HighsModelStatus::kUnknown));
      REQUIRE(h.getSolution().value_valid);
    }
  }
  reader.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-crossover-failure-after-shortcut", "[highs_hipo]") {
  // The LP of test-hipo-crossover-failure with other digits in six values. The
  // simplex clean-up after the crossover shortcut fails, and so does IPX when
  // it continues from HiPO's point. That ended the solve with "Solve error",
  // but without the shortcut the result is HiPO's solution
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/crossover-failure.lp";
  REQUIRE(h.readModel(model_file) != HighsStatus::kError);
  HighsInt row, col;
  REQUIRE(h.getColByName("x103", col) == HighsStatus::kOk);
  REQUIRE(h.getRowByName("r5", row) == HighsStatus::kOk);
  h.changeCoeff(row, col, 4.388756086922271);
  h.changeRowBounds(row, -300.5602002783988, -300.5602002783988);
  REQUIRE(h.getRowByName("r6", row) == HighsStatus::kOk);
  h.changeCoeff(row, col, 4.388756088364254);
  h.changeRowBounds(row, -346.8137654425386, -346.8137654425386);
  REQUIRE(h.getRowByName("r14", row) == HighsStatus::kOk);
  h.changeRowBounds(row, 233.6012585633135, 233.6012585633135);
  REQUIRE(h.getRowByName("r15", row) == HighsStatus::kOk);
  h.changeRowBounds(row, -23.58902099293426, -23.58902099293426);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  h.setOptionValue("run_crossover", kHighsOnString);
  h.setOptionValue("threads", 1);
  for (const double shortcut : {0.0, 1e-6}) {
    CAPTURE(shortcut);
    h.clearSolver();
    h.setOptionValue("hipo_crossover_shortcut_tolerance", shortcut);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(h.getInfo().primal_solution_status == kSolutionStatusFeasible);
    REQUIRE(std::abs(h.getInfo().objective_function_value - 2411.14) < 0.1);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-crossover-start-refused-by-ipx", "[highs_hipo]") {
  // HiPO and IPX measure the infeasibility after dropping in different norms.
  // With start_crossover_tolerance between the two values HiPO takes the point
  // as good for crossover, and IPX refuses it. Then IPX iterated from a
  // converged point, which on a large LP took minutes per iteration
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  HighsInt num_refused = 0;
  HighsInt num_accepted = 0;
  for (const std::string model :
       {"25fv47.mps", "80bau3b.mps", "greenbea.mps", "issue-3170.mps"}) {
    const HighsInt limit = shortcutIterationLimit(h, model, 5, 60);
    if (limit < 0) continue;
    std::string log = solveHipoShortcut(h, model, limit, 1e10);
    const double hipo_value = numberAfter(log, "infeasibility after dropping ");
    REQUIRE(hipo_value > 0);
    // HiPO's value has three digits in the log
    const double start_tolerance = 1.01 * hipo_value;

    solveHipoShortcut(h, model, limit, 0, 100, start_tolerance);
    const HighsModelStatus off_status = h.getModelStatus();
    const HighsInfo off_info = h.getInfo();
    const HighsSolution off_solution = h.getSolution();

    log = solveHipoShortcut(h, model, limit, 1e10, 100, start_tolerance);
    REQUIRE(log.find("Crossover start:") != std::string::npos);
    if (dev_run)
      printf("%s limit %d: off %s, on %s\n%s", model.c_str(), int(limit),
             h.modelStatusToString(off_status).c_str(),
             h.modelStatusToString(h.getModelStatus()).c_str(), log.c_str());
    if (shortcutUsed(log)) {
      // Refused by IPX: without the shortcut there is no iteration left, so no
      // basis. With it, crossover starts from the point
      num_refused++;
      REQUIRE(log.find("IPM accepts the checked") != std::string::npos);
      REQUIRE(off_status == HighsModelStatus::kIterationLimit);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(h.getInfo().basis_validity == kBasisValidityValid);
      REQUIRE(h.getInfo().ipm_iteration_count == limit);
      const double objective = h.getInfo().objective_function_value;

      // A clean-up without work goes back to the IPX iterations
      log = solveHipoShortcut(h, model, limit, 1e10, 0, start_tolerance);
      if (shortcutCleanupWork(log) > 0) {
        REQUIRE(shortcutUndone(log));
        REQUIRE(h.getModelStatus() == off_status);
      }

      // The optimum is that of the simplex solver
      h.clearSolver();
      h.setOptionValue("solver", kSimplexString);
      REQUIRE(h.run() == HighsStatus::kOk);
      REQUIRE(std::abs(h.getInfo().objective_function_value - objective) <
              1e-7 * (1 + std::abs(objective)));
    } else {
      // Accepted by both: the same solve as with the shortcut off
      num_accepted++;
      REQUIRE(log.find("IPM accepts the checked") == std::string::npos);
      REQUIRE(h.getModelStatus() == off_status);
      REQUIRE(h.getInfo().simplex_iteration_count ==
              off_info.simplex_iteration_count);
      REQUIRE(h.getInfo().crossover_iteration_count ==
              off_info.crossover_iteration_count);
      REQUIRE(h.getSolution().col_value == off_solution.col_value);
      REQUIRE(h.getSolution().row_dual == off_solution.row_dual);
    }
  }
  if (dev_run)
    printf("refused %d, accepted %d\n", int(num_refused), int(num_accepted));
  REQUIRE(num_refused > 0);

  // The same LP with the default tolerance, where both accept
  solveHipoShortcut(h, "25fv47.mps", kHighsIInf, 0, 100, 1e-8);
  const HighsInfo off_info = h.getInfo();
  const HighsSolution off_solution = h.getSolution();
  const std::string log =
      solveHipoShortcut(h, "25fv47.mps", kHighsIInf, 1e-6, 100, 1e-8);
  REQUIRE(!shortcutUsed(log));
  REQUIRE(h.getInfo().ipm_iteration_count == off_info.ipm_iteration_count);
  REQUIRE(h.getSolution().col_value == off_solution.col_value);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-crossover-shortcut-guard", "[highs_hipo]") {
  // issue-3170 stopped once optimal: crossover from HiPO's point is
  // imprecise, and the simplex clean-up finds the optimum
  Highs h;
  const std::string model = "issue-3170.mps";
  const HighsInt limit = shortcutIterationLimit(h, model, 5, 40);
  REQUIRE(limit > 0);
  solveHipoShortcut(h, model, limit, 0);
  const HighsModelStatus off_status = h.getModelStatus();
  REQUIRE(off_status == HighsModelStatus::kIterationLimit);

  std::string log = solveHipoShortcut(h, model, limit, 1e10);
  REQUIRE(shortcutUsed(log));
  REQUIRE(log.find("Clean-up after the HiPO crossover shortcut: Optimal") !=
          std::string::npos);
  REQUIRE(!shortcutUndone(log));
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(h.getInfo().objective_function_value + 2.2130138816e+07) <
          1e-8 * 2.2130138816e+07);

  // With no work allowed, the clean-up stops and IPX continues from HiPO's
  // point: the result is as with the shortcut off
  log = solveHipoShortcut(h, model, limit, 1e10, 0);
  REQUIRE(shortcutUsed(log));
  REQUIRE(shortcutUndone(log));
  REQUIRE(h.getModelStatus() == off_status);
  // HiPO did not run again
  REQUIRE(h.getInfo().ipm_iteration_count == limit);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-crossover-shortcut-fallback-basis", "[highs_hipo]") {
  // When the clean-up after the shortcut is given up, IPX and crossover find a
  // new basis. The simplex solver still had the basis of the clean-up it gave
  // up, and went on from there: on a week UC LP 38,939 more iterations and a
  // numerical error, where 181 were enough from the new basis
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/issue-3634.mps";
  const double objective = 5.4694658164e+06;
  // With tolerance 0.1 the new basis needs a clean-up too, with 0.01 not.
  // cost_scale_factor makes every simplex solve return an error
  for (const double tolerance : {1e-1, 1e-2}) {
    for (const HighsInt cost_scale_factor : {0, 2}) {
      if (tolerance == 1e-1 && cost_scale_factor) continue;
      CAPTURE(tolerance, cost_scale_factor);
      auto solve = [&](Highs& h, const double shortcut, const double work) {
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("solver", kHipoString);
        h.setOptionValue("hipo_engine", kHipoEngineAdaptive);
        h.setOptionValue("threads", 1);
        h.setOptionValue("presolve", kHighsOffString);
        h.setOptionValue("solve_relaxation", true);
        h.setOptionValue("run_crossover", kHighsOnString);
        h.setOptionValue("ipm_optimality_tolerance", tolerance);
        h.setOptionValue("start_crossover_tolerance", 1e-10);
        h.setOptionValue("hipo_crossover_shortcut_tolerance", shortcut);
        h.setOptionValue("hipo_crossover_shortcut_cleanup_max_work", work);
        h.setOptionValue("cost_scale_factor", cost_scale_factor);
        REQUIRE(h.readModel(model) == HighsStatus::kOk);
        REQUIRE(h.run() == HighsStatus::kOk);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(h.getInfo().basis_validity == kBasisValidityValid);
        REQUIRE(std::abs(h.getInfo().objective_function_value - objective) <
                1e-6 * objective);
      };
      Highs off, on;
      solve(off, 0, 100);
      solve(on, 1, 0);
      const HighsInt off_iterations = off.getInfo().simplex_iteration_count;
      REQUIRE((off_iterations > 0) == (tolerance == 1e-1));
      // The shortcut was used and given up, and then the same solve follows
      REQUIRE(on.getInfo().crossover_iteration_count > 0);
      REQUIRE(on.getInfo().simplex_iteration_count == off_iterations);
      REQUIRE(on.getBasis().col_status == off.getBasis().col_status);
      REQUIRE(on.getBasis().row_status == off.getBasis().row_status);
      REQUIRE(on.getSolution().row_dual == off.getSolution().row_dual);

      // The basis matrix is that of the basis returned
      std::vector<HighsInt> basic(on.getNumRow());
      REQUIRE(on.getBasicVariables(basic.data()) == HighsStatus::kOk);
      for (const HighsInt var : basic)
        REQUIRE((var >= 0 ? on.getBasis().col_status[var]
                          : on.getBasis().row_status[-1 - var]) ==
                HighsBasisStatus::kBasic);
      on.resetThreadScheduler(true);
    }
  }
}

TEST_CASE("test-hipo-crossover-shortcut-guard-work", "[highs_hipo]") {
  // The guard compares the work it reports: a limit below it stops the
  // clean-up and IPX continues from HiPO's point, a limit above it does not.
  // The work counts PRICE and the BTRANs of rejected CHUZR candidates, not only
  // FTRAN: on a week UC LP with about 1M rows the FTRAN-only count said 4
  // factorizations for a 30 min clean-up
  Highs h;
  const std::string model = "issue-3170.mps";
  const HighsInt limit = shortcutIterationLimit(h, model, 5, 40);
  REQUIRE(limit > 0);
  std::string log = solveHipoShortcut(h, model, limit, 1e10);
  REQUIRE(!shortcutUndone(log));
  const double work = shortcutCleanupWork(log);
  if (dev_run) printf("issue-3170 clean-up work: %g\n", work);
  REQUIRE(work > 0);

  log = solveHipoShortcut(h, model, limit, 1e10, 0.5 * work);
  REQUIRE(shortcutUndone(log));
  log = solveHipoShortcut(h, model, limit, 1e10, 2 * work);
  REQUIRE(!shortcutUndone(log));
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-engine", "[highs_hipo]") {
  // Both HiPO engines solve LPs and QPs, with and without crossover
  Highs highs;
  REQUIRE(highs.setOptionValue("hipo_engine", "unknown") ==
          HighsStatus::kError);
  std::string engine;
  highs.getOptionValue("hipo_engine", engine);
  REQUIRE(engine == kHipoEngineV1);

  for (const std::string& value : {kHipoEngineV1, kHipoEngineAdaptive}) {
    REQUIRE(highs.setOptionValue("hipo_engine", value) == HighsStatus::kOk);
    for (const std::string& crossover : {kHighsOnString, kHighsOffString}) {
      highs.setOptionValue("run_crossover", crossover);
      runHipoTest(highs, "afiro.mps", -4.647531e+02);
      runHipoTest(highs, "25fv47.mps", 5.501846e+03);
      runHipoTest(highs, "80bau3b.mps", 9.872242e+05);
      runHipoTest(highs, "greenbea.mps", -7.255525e+07);
    }
    highs.setOptionValue("run_crossover", kHighsOffString);
    runHipoTest(highs, "qjh.lp", -5.25);
  }
  highs.resetThreadScheduler(true);
}

// Multi-period dispatch on a network with free angles and a storage with a
// large bound. In the middle period the demand exceeds the capacity of all
// generators by shortage, or is below it if shortage is negative.
static HighsLp networkLp(const HighsInt num_bus, const HighsInt num_period,
                         const double shortage, const double large_bound) {
  // deterministic on every platform
  unsigned seed = 12345;
  auto random = [&](double lo, double up) {
    seed = seed * 1103515245u + 12345u;
    return lo + (up - lo) * ((seed >> 16) & 0x7fff) / 32767.0;
  };
  auto randomBus = [&]() {
    return static_cast<HighsInt>(random(0, 0.999) * num_bus);
  };
  struct Generator {
    HighsInt bus;
    double capacity, cost;
  };
  struct Line {
    HighsInt from, to;
    double capacity, reactance;
  };
  std::vector<Generator> generators;
  std::vector<Line> lines;
  double capacity = 0;
  for (HighsInt i = 0; i < num_bus / 2; i++) {
    const HighsInt bus = randomBus();
    const double cap = random(10, 100);
    const double cost = random(5, 90);
    generators.push_back({bus, cap, cost});
    capacity += cap;
  }
  for (HighsInt i = 0; i < 2 * num_bus; i++) {
    const HighsInt from = i < num_bus ? i : randomBus();
    const HighsInt to = i < num_bus ? (i + 1) % num_bus : randomBus();
    const double cap = random(30, 80);
    const double reactance = random(0.005, 0.2);
    if (from != to) lines.push_back({from, to, cap, reactance});
  }
  std::vector<double> weight(num_bus);
  double sum_weight = 0;
  for (double& w : weight) sum_weight += w = random(0, 1);

  const double storage_power = 5;
  const HighsInt num_line = static_cast<HighsInt>(lines.size());
  const HighsInt rows_per_period = num_bus + num_line + 1;
  HighsLp lp;
  lp.num_row_ = rows_per_period * num_period;
  lp.row_lower_.assign(lp.num_row_, 0);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  auto addCol = [&](double cost, double lower, double upper,
                    const std::vector<std::pair<HighsInt, double>>& entries) {
    lp.col_cost_.push_back(cost);
    lp.col_lower_.push_back(lower);
    lp.col_upper_.push_back(upper);
    for (const auto& entry : entries) {
      lp.a_matrix_.index_.push_back(entry.first);
      lp.a_matrix_.value_.push_back(entry.second);
    }
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    lp.num_col_++;
  };
  for (HighsInt t = 0; t < num_period; t++) {
    const HighsInt bus_row = t * rows_per_period;
    const HighsInt line_row = bus_row + num_bus;
    const HighsInt storage_row = line_row + num_line;
    const double demand = t == num_period / 2
                              ? capacity + storage_power + shortage
                              : 0.6 * capacity;
    for (HighsInt b = 0; b < num_bus; b++)
      lp.row_lower_[bus_row + b] = demand * weight[b] / sum_weight;
    for (const Generator& g : generators)
      addCol(g.cost, 0, g.capacity, {{bus_row + g.bus, 1}});
    std::vector<std::vector<std::pair<HighsInt, double>>> angle(num_bus);
    for (HighsInt i = 0; i < num_line; i++) {
      const Line& l = lines[i];
      addCol(0, -l.capacity, l.capacity,
             {{bus_row + l.from, -1},
              {bus_row + l.to, 1},
              {line_row + i, l.reactance}});
      angle[l.from].push_back({line_row + i, -1});
      angle[l.to].push_back({line_row + i, 1});
    }
    for (HighsInt b = 0; b < num_bus; b++)
      addCol(0, -kHighsInf, kHighsInf, angle[b]);
    if (t + 1 < num_period)
      addCol(0, 0, large_bound,
             {{storage_row, 1}, {storage_row + rows_per_period, -1}});
    else
      addCol(0, 0, large_bound, {{storage_row, 1}});
    addCol(0, -storage_power, storage_power, {{storage_row, 1}, {bus_row, 1}});
  }
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  return lp;
}

TEST_CASE("test-hipo-infeasible-network", "[highs_hipo]") {
  // The problem is only slightly infeasible compared to its largest bound, so
  // the certificate must not be judged against that bound.
  const HighsInt num_bus = 40;
  const HighsInt num_period = 48;
  for (const double large_bound : {1e4, 1e7, 1e9}) {
    for (const double shortage : {1e-2, 1.0, -2000.0}) {
      for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
        CAPTURE(large_bound, shortage, presolve);
        Highs highs;
        highs.setOptionValue("output_flag", dev_run);
        highs.setOptionValue("solver", kHipoString);
        highs.setOptionValue("hipo_engine", "adaptive");
        highs.setOptionValue("run_crossover", kHighsOffString);
        highs.setOptionValue("presolve", presolve);
        REQUIRE(highs.passModel(networkLp(num_bus, num_period, shortage,
                                          large_bound)) == HighsStatus::kOk);
        REQUIRE(highs.run() == HighsStatus::kOk);

        Highs simplex;
        simplex.setOptionValue("output_flag", dev_run);
        REQUIRE(simplex.passModel(highs.getLp()) == HighsStatus::kOk);
        REQUIRE(simplex.run() == HighsStatus::kOk);
        REQUIRE(highs.getModelStatus() == simplex.getModelStatus());

        if (shortage > 0) {
          REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
          // recognised while the ipm is still converging
          REQUIRE(highs.getInfo().ipm_iteration_count <= 20);
        }
      }
    }
  }
}

// num_chain copies of
//  min x_0 + ... + x_n
//  s.t. x_0 >= rhs, x_k / gain >= x_{k-1}, x >= 0, x_n <= last_upper
// whose only solution has x_k = rhs * gain^k. The iterates of an IPM start
// near 1, so they look like those of an infeasible LP for many iterations.
// Column big, of no use, sets the largest bound of the LP. If transposed, the
// LP is the dual of the above, so its duals are large
static HighsLp growingChainLp(const HighsInt num_chain, const HighsInt n,
                              const double gain, const double last_upper,
                              const double big, const bool transposed) {
  const HighsInt dim = num_chain * (n + 1);
  std::vector<double> cost(dim, 1.0), rhs(dim, 0.0), upper(dim, kHighsInf);
  // the matrix by columns, and by rows
  std::vector<std::vector<std::pair<HighsInt, double>>> column(dim), row(dim);
  auto add = [&](const HighsInt i, const HighsInt j, const double value) {
    column[j].push_back({i, value});
    row[i].push_back({j, value});
  };
  for (HighsInt c = 0; c < num_chain; c++) {
    const HighsInt first = c * (n + 1);
    rhs[first] = c + 1;
    add(first, first, 1);
    for (HighsInt k = 1; k <= n; k++) {
      add(first + k, first + k, 1 / gain);
      add(first + k, first + k - 1, -1);
    }
    upper[first + n] = last_upper;
  }
  HighsLp lp;
  lp.num_col_ = dim;
  lp.num_row_ = dim;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  for (const auto& entries : transposed ? row : column) {
    for (const auto& entry : entries) {
      lp.a_matrix_.index_.push_back(entry.first);
      lp.a_matrix_.value_.push_back(entry.second);
    }
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
  }
  lp.col_lower_.assign(dim, 0);
  if (transposed) {
    for (double& v : rhs) v = -v;
    lp.col_cost_ = rhs;
    lp.col_upper_.assign(dim, kHighsInf);
    lp.row_lower_.assign(dim, -kHighsInf);
    lp.row_upper_ = cost;
  } else {
    lp.col_cost_ = cost;
    lp.col_upper_ = upper;
    lp.row_lower_ = rhs;
    lp.row_upper_.assign(dim, kHighsInf);
  }
  if (big > 0) {
    lp.num_col_++;
    lp.col_cost_.push_back(1);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(big);
    lp.a_matrix_.index_.push_back(0);
    lp.a_matrix_.value_.push_back(transposed ? -1e-3 : 1e-9 * 2);
    lp.a_matrix_.start_.push_back(
        static_cast<HighsInt>(lp.a_matrix_.index_.size()));
  }
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  return lp;
}

TEST_CASE("test-hipo-large-solution-not-infeasible", "[highs_hipo]") {
  // Points of the size of the iterate, or of the bounds, may be excluded while
  // the LP has a much larger solution: HiPO must not claim infeasibility
  const HighsInt num_chain = 2;
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    for (const bool transposed : {false, true}) {
      for (const HighsInt n : {4, 6}) {
        for (const double gain : {10.0, 100.0}) {
          for (const double big : {0.0, 1e7}) {
            for (const std::string& crossover :
                 {kHighsOnString, kHighsOffString}) {
              CAPTURE(engine, transposed, n, gain, big, crossover);
              const HighsLp lp = growingChainLp(num_chain, n, gain, kHighsInf,
                                                big, transposed);
              Highs highs;
              highs.setOptionValue("output_flag", dev_run);
              highs.setOptionValue("solver", kHipoString);
              highs.setOptionValue("hipo_engine", engine);
              highs.setOptionValue("run_crossover", crossover);
              highs.setOptionValue("presolve", kHighsOffString);
              REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
              REQUIRE(highs.run() != HighsStatus::kError);
              const HighsModelStatus status = highs.getModelStatus();
              // Without crossover there is no simplex clean-up
              if (crossover == kHighsOnString)
                REQUIRE(status == HighsModelStatus::kOptimal);
              else
                REQUIRE((status == HighsModelStatus::kOptimal ||
                         status == HighsModelStatus::kUnknown));
              if (status != HighsModelStatus::kOptimal) continue;
              // The simplex optimum
              Highs simplex;
              simplex.setOptionValue("output_flag", dev_run);
              simplex.setOptionValue("solver", kSimplexString);
              REQUIRE(simplex.passModel(lp) == HighsStatus::kOk);
              REQUIRE(simplex.run() == HighsStatus::kOk);
              const double objective = simplex.getObjectiveValue();
              REQUIRE(std::fabs(highs.getObjectiveValue() - objective) <
                      1e-6 * std::fabs(objective));
            }
          }
        }
      }
    }
  }
}

TEST_CASE("issue-4013", "[highs_hipo]") {
  // Feasible LPs that HiPO found infeasible, since their solutions are much
  // larger than their bounds
  HighsLp lp;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1, 1};
  lp.col_lower_ = {0, 0, 0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf, kHighsInf, kHighsInf};
  lp.row_lower_ = {1, 0, 0};
  lp.row_upper_ = {kHighsInf, kHighsInf, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 7};
  lp.a_matrix_.index_ = {1, 3, 1, 3, 0, 1, 3};
  lp.a_matrix_.value_ = {-3, 0.01, -2, 0.02, 0.03, 0.1, -9};
  // x_0 >= 1, 0.01 x_k >= x_{k-1}
  HighsLp chain;
  chain.num_col_ = 5;
  chain.num_row_ = 5;
  chain.col_cost_.assign(5, 1);
  chain.col_lower_.assign(5, 0);
  chain.col_upper_.assign(5, kHighsInf);
  chain.row_lower_ = {1, 0, 0, 0, 0};
  chain.row_upper_.assign(5, kHighsInf);
  chain.a_matrix_.format_ = MatrixFormat::kRowwise;
  chain.a_matrix_.start_ = {0, 1, 3, 5, 7, 9};
  chain.a_matrix_.index_ = {0, 0, 1, 1, 2, 2, 3, 3, 4};
  chain.a_matrix_.value_ = {1, -1, 0.01, -1, 0.01, -1, 0.01, -1, 0.01};
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    for (const std::string& presolve : {kHighsOnString, kHighsOffString}) {
      for (const bool use_chain : {false, true}) {
        CAPTURE(engine, presolve, use_chain);
        Highs highs;
        highs.setOptionValue("output_flag", dev_run);
        highs.setOptionValue("solver", kHipoString);
        highs.setOptionValue("hipo_engine", engine);
        highs.setOptionValue("presolve", presolve);
        REQUIRE(highs.passModel(use_chain ? chain : lp) == HighsStatus::kOk);
        REQUIRE(highs.run() == HighsStatus::kOk);
        REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
        const double objective = use_chain ? 101010101 : 30100;
        REQUIRE(std::fabs(highs.getObjectiveValue() - objective) <
                1e-6 * objective);
      }
    }
  }
}

TEST_CASE("test-hipo-cleanup-large-solution", "[highs_hipo]") {
  // The LP is feasible, with primal values that grow a thousandfold from one
  // row to the next. Primal simplex finds it infeasible: as the clean-up after
  // crossover, dual simplex has to confirm that
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/cleanup-large-solution.mps";
  Highs simplex;
  simplex.setOptionValue("output_flag", dev_run);
  REQUIRE(simplex.readModel(model) == HighsStatus::kOk);
  REQUIRE(simplex.run() == HighsStatus::kOk);
  REQUIRE(simplex.getModelStatus() == HighsModelStatus::kOptimal);
  const double objective = simplex.getObjectiveValue();
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    CAPTURE(engine);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", kHipoString);
    highs.setOptionValue("hipo_engine", engine);
    highs.setOptionValue("presolve", kHighsOffString);
    REQUIRE(highs.setOptionValue("ipm_cleanup_simplex_strategy",
                                 HighsInt{kSimplexStrategyPrimal}) ==
            HighsStatus::kOk);
    REQUIRE(highs.readModel(model) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getObjectiveValue() - objective) <
            1e-6 * std::fabs(objective));
  }
}

TEST_CASE("test-hipo-nearly-dependent-rows", "[highs_hipo]") {
  // x - y = 1, x - (1 - 1e-8) y = 2 has the solution y = 1e8, x = 1e8 + 1, but
  // the factorisation of IPX finds the rows dependent and inconsistent
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {1, 2};
  lp.row_upper_ = {1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, -1, -(1 - 1e-8)};
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    CAPTURE(engine);
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", kHipoString);
    highs.setOptionValue("hipo_engine", engine);
    highs.setOptionValue("run_crossover", kHighsOffString);
    highs.setOptionValue("presolve", kHighsOffString);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() != HighsStatus::kError);
    const HighsModelStatus status = highs.getModelStatus();
    REQUIRE((status == HighsModelStatus::kOptimal ||
             status == HighsModelStatus::kUnknown));
  }
}

TEST_CASE("test-hipo-large-values-infeasible", "[highs_hipo]") {
  // The same chains with an upper bound that makes them infeasible: there is a
  // proof, so HiPO alone finds it. Without crossover there is no clean-up
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    for (const HighsInt n : {2, 4}) {
      for (const double gain : {10.0, 100.0}) {
        CAPTURE(engine, n, gain);
        Highs highs;
        highs.setOptionValue("output_flag", dev_run);
        highs.setOptionValue("solver", kHipoString);
        highs.setOptionValue("hipo_engine", engine);
        highs.setOptionValue("run_crossover", kHighsOffString);
        highs.setOptionValue("presolve", kHighsOffString);
        REQUIRE(highs.passModel(growingChainLp(
                    2, n, gain, 0.5 * std::pow(gain, n), 0, false)) ==
                HighsStatus::kOk);
        REQUIRE(highs.run() == HighsStatus::kOk);
        REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
      }
    }
  }
}

TEST_CASE("test-infeasibility-proof", "[highs_hipo]") {
  // x_0 >= 1, x_1 / 1000 >= x_0, ... : each ray leaves an entry on the last
  // column, which has no upper bound
  const double tol = 1e-7;
  const HighsInt n = 3;
  const std::vector<double> ray = {1, 1, 1e-3, 1e-6};
  const std::vector<double> point(n + 1, 1.0);
  {
    const InfeasibilityProof proof = InfeasibilityProof::primal(
        growingChainLp(1, n, 1e3, kHighsInf, 0, false), tol);
    const RayEvidence evidence = proof.check(ray, point);
    REQUIRE(!evidence.proven);
    REQUIRE(evidence.local);
    REQUIRE(proof.impliedUpper()[n] == kHighsInf);
    // Either sign of the ray will do
    const RayEvidence opposite = proof.check({-1, -1, -1e-3, -1e-6}, point);
    REQUIRE(!opposite.proven);
    REQUIRE(opposite.local);
    // The implied lower bounds hold for the solution
    for (HighsInt k = 0; k <= n; k++)
      REQUIRE(proof.impliedLower()[k] <= std::pow(1e3, k));
  }
  for (const double upper : {0.5e9, 2e9}) {
    // Solutions need x_3 >= 1e9
    const InfeasibilityProof proof = InfeasibilityProof::primal(
        growingChainLp(1, n, 1e3, upper, 0, false), tol);
    REQUIRE(proof.check(ray, point).proven == (upper < 1e9));
    REQUIRE(!proof.check({0, 0, 0, 0}, point).proven);
    REQUIRE(!proof.check({kHighsInf, 0, 0, 0}, point).proven);
  }
  {
    // x_0 - x_1 >= 1, x_1 - x_0 >= 0, x free: infeasible, and the ray (1, 1)
    // cancels both free columns
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 2;
    lp.col_cost_ = {0, 0};
    lp.col_lower_ = {-kHighsInf, -kHighsInf};
    lp.col_upper_ = {kHighsInf, kHighsInf};
    lp.row_lower_ = {1, 0};
    lp.row_upper_ = {kHighsInf, kHighsInf};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 2;
    lp.a_matrix_.start_ = {0, 2, 4};
    lp.a_matrix_.index_ = {0, 1, 0, 1};
    lp.a_matrix_.value_ = {1, -1, -1, 1};
    const InfeasibilityProof proof = InfeasibilityProof::primal(lp, tol);
    REQUIRE(proof.check({1, 1}, {0, 0}).proven);
    REQUIRE(proof.check({1, 1 + 1e-14}, {0, 0}).proven);
    // An approximate ray is corrected, but not one that is far from a ray
    REQUIRE(proof.check({1, 1 + 1e-5}, {0, 0}).proven);
    REQUIRE(!proof.check({1, 2}, {0, 0}).proven);
    // (1 + 1e-5) x_1 - x_0 >= 0: now x_1 = 1e5 is feasible, and the same rays
    // exclude only the points near 0
    lp.a_matrix_.value_ = {1, -1, -1, 1 + 1e-5};
    const InfeasibilityProof feasible = InfeasibilityProof::primal(lp, tol);
    for (const double ray_1 : {1.0, 1 + 1e-14, 1 + 1e-5, 1 / (1 + 1e-5)}) {
      REQUIRE(!feasible.check({1, ray_1}, {0, 0}).proven);
      REQUIRE(feasible.check({1, ray_1}, {0, 0}).local);
    }
  }
  {
    // min -x_0 - x_1 s.t. x_0 - x_1 <= 1, x >= 0 is unbounded along (0, 1),
    // and (1, 0.5) is not a ray
    HighsLp lp;
    lp.num_col_ = 2;
    lp.num_row_ = 1;
    lp.col_cost_ = {-1, -1};
    lp.col_lower_ = {0, 0};
    lp.col_upper_ = {kHighsInf, kHighsInf};
    lp.row_lower_ = {-kHighsInf};
    lp.row_upper_ = {1};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = 2;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_ = {0, 1, 2};
    lp.a_matrix_.index_ = {0, 0};
    lp.a_matrix_.value_ = {1, -1};
    REQUIRE(
        InfeasibilityProof::dual(lp, nullptr, tol).check({0, 1}, {0}).proven);
    lp.sense_ = ObjSense::kMaximize;
    REQUIRE(
        !InfeasibilityProof::dual(lp, nullptr, tol).check({0, 1}, {0}).proven);
    lp.sense_ = ObjSense::kMinimize;
    // With an objective + x_1^2 / 2 it is bounded along (0, 1)
    HighsHessian hessian;
    hessian.dim_ = 2;
    hessian.format_ = HessianFormat::kTriangular;
    hessian.start_ = {0, 0, 1};
    hessian.index_ = {1};
    hessian.value_ = {1};
    const InfeasibilityProof qp = InfeasibilityProof::dual(lp, &hessian, tol);
    REQUIRE(!qp.check({0, 1}, {0, 0, 0}).proven);
    REQUIRE(!qp.check({1, 1}, {0, 0, 0}).proven);
  }
}

TEST_CASE("test-hipo-inf-norms", "[highs_hipo]") {
  // Same value as the plain loop, for lengths around the vector lanes, the
  // chunks and the serial/parallel threshold, wherever the maximum is
  const double nan = std::numeric_limits<double>::quiet_NaN();
  HighsTaskExecutor::shutdown(true);
  highs::parallel::initialize_scheduler(4);
  for (hipo::Int n :
       {hipo::Int{0}, hipo::Int{1}, hipo::Int{15}, hipo::Int{16}, hipo::Int{17},
        hipo::kVectorChunk + 1, hipo::kVectorParallelMin,
        hipo::kVectorParallelMin + 7, 3 * hipo::kVectorParallelMin + 5}) {
    std::vector<double> small(n), first(n), last(n), with_nan(n), zero(n);
    for (hipo::Int i = 0; i < n; i++)
      small[i] = first[i] = last[i] = with_nan[i] =
          (i % 2 ? -1.0 : 1.0) * double(i % 97) / 97;
    if (n > 0) {
      first[0] = -3.0;
      last[n - 1] = -5.0;
      with_nan[n / 2] = nan;
      if (n > 1) with_nan[n - 1] = 7.0;
    }
    auto plain = [](const std::vector<double>& x) {
      double norm = 0.0;
      for (double v : x) norm = std::max(norm, std::fabs(v));
      return norm;
    };
    const auto norms =
        hipo::infNorms<5>(n, {{small.data(), first.data(), last.data(),
                               with_nan.data(), zero.data()}});
    REQUIRE(norms[0] == plain(small));
    REQUIRE(norms[1] == plain(first));
    REQUIRE(norms[2] == plain(last));
    REQUIRE(norms[3] == plain(with_nan));
    REQUIRE(norms[4] == 0.0);
    REQUIRE(hipo::infNorm(last) == plain(last));
    REQUIRE(hipo::infNorm(with_nan) == plain(with_nan));
  }
  HighsTaskExecutor::shutdown(true);
}

TEST_CASE("test-hipo-parallel-vectors", "[highs_hipo]") {
  // Long enough for the vector operations to be split among threads, which
  // must not change the result
  const HighsLp lp = networkLp(200, 100, -2000.0, 1e7);
  REQUIRE(lp.num_col_ > hipo::kVectorParallelMin);
  HighsSolution solution[2];
  HighsInt iterations[2];
  for (HighsInt k = 0; k < 2; k++) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", kHipoString);
    highs.setOptionValue("hipo_engine", "adaptive");
    highs.setOptionValue("run_crossover", kHighsOffString);
    highs.setOptionValue("presolve", kHighsOffString);
    highs.resetThreadScheduler(true);
    highs.setOptionValue("threads", k == 0 ? 2 : 4);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    solution[k] = highs.getSolution();
    iterations[k] = highs.getInfo().ipm_iteration_count;
    highs.resetThreadScheduler(true);
  }
  REQUIRE(iterations[0] == iterations[1]);
  REQUIRE(solution[0].col_value == solution[1].col_value);
  REQUIRE(solution[0].row_dual == solution[1].row_dual);
}

TEST_CASE("test-hipo-ordering-log-timeless", "[highs_hipo]") {
  // HiPO logs each ordering it tries with its times, but not with
  // timeless_log, whose log must not depend on the run
  for (const std::string timeless : {kHighsOffString, kHighsOnString}) {
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("solver", kHipoString);
    highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
    highs.setOptionValue("timeless_log", timeless);
    // The orderings are logged at development level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelInfo);
    std::vector<std::string> finished;
    highs.setCallback([&](int callback_type, const std::string& message,
                          const HighsCallbackOutput*, HighsCallbackInput*,
                          void*) {
      if (callback_type != kCallbackLogging) return;
      if (message.find("Finished ") != std::string::npos)
        finished.push_back(message);
    });
    highs.startCallback(kCallbackLogging);
    REQUIRE(highs.readModel(std::string(HIGHS_DIR) +
                            "/check/instances/25fv47.mps") == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(!finished.empty());
    for (const std::string& line : finished) {
      CAPTURE(line);
      REQUIRE((line.find(": ordering ") != std::string::npos) ==
              (timeless == kHighsOffString));
      REQUIRE((line.find(", symbolic ") != std::string::npos) ==
              (timeless == kHighsOffString));
    }
    highs.resetThreadScheduler(true);
  }
}

TEST_CASE("test-hipo-log-callback-one-thread", "[highs_hipo]") {
  // The orderings run in parallel, but the log callback of the user is never
  // called by two threads at once
  Highs::resetGlobalScheduler(true);
  Highs highs;
  highs.setOptionValue("output_flag", true);
  highs.setOptionValue("log_to_console", dev_run);
  highs.setOptionValue("threads", 4);
  highs.setOptionValue("parallel", kHighsOnString);
  highs.setOptionValue("solver", kHipoString);
  highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
  highs.setOptionValue("run_crossover", kHighsOffString);
  highs.setOptionValue("log_dev_level", kHighsLogDevLevelInfo);
  std::atomic<int> inside{0};
  std::atomic<int> overlaps{0};
  int orderings = 0;
  highs.setCallback([&](int callback_type, const std::string& message,
                        const HighsCallbackOutput*, HighsCallbackInput*,
                        void*) {
    if (callback_type != kCallbackLogging) return;
    if (inside.fetch_add(1) != 0) overlaps++;
    if (message.find("Running ") != std::string::npos) {
      orderings++;
      // Long enough for the next ordering to start
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    inside.fetch_sub(1);
  });
  highs.startCallback(kCallbackLogging);
  REQUIRE(highs.readModel(std::string(HIGHS_DIR) +
                          "/check/instances/25fv47.mps") == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(orderings >= 2);
  REQUIRE(overlaps == 0);
  Highs::resetGlobalScheduler(true);
}

TEST_CASE("test-hipo-engine-dispatch", "[highs_hipo]") {
  // hipo_engine selects the engine that runs: each logs its name
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("solver", kHipoString);
    highs.setOptionValue("run_crossover", kHighsOffString);
    REQUIRE(highs.setOptionValue("hipo_engine", engine) == HighsStatus::kOk);
    std::vector<std::string> engine_lines;
    highs.setCallback([&](int callback_type, const std::string& message,
                          const HighsCallbackOutput*, HighsCallbackInput*,
                          void*) {
      if (callback_type != kCallbackLogging) return;
      if (message.find("Engine:") != std::string::npos)
        engine_lines.push_back(message);
    });
    highs.startCallback(kCallbackLogging);
    REQUIRE(highs.readModel(std::string(HIGHS_DIR) +
                            "/check/instances/afiro.mps") == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    CAPTURE(engine);
    REQUIRE(engine_lines.size() == 1);
    // the line comes in a block of the log
    const std::string& block = engine_lines[0];
    std::istringstream line(block.substr(block.find("Engine:")));
    std::string label, name;
    line >> label >> name;
    REQUIRE(label == "Engine:");
    REQUIRE(name == engine);
    highs.resetThreadScheduler(true);
  }
}

// IPX iterations at a feasible and optimal iterate that waits only for the
// residuals after dropping to reach start_crossover_tolerance: with
// ipm_crossover_start_max_optimal_iterations = k, crossover starts after k
static std::string solveCrossoverStartLimit(
    Highs& h, const std::string& model, const std::string& solver,
    const HighsInt max_optimal_iter, const double residual_factor = 1e6) {
  h.clearSolver();
  h.setOptionValue("output_flag", true);
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("solver", solver);
  h.setOptionValue("hipo_engine", kHipoEngineV1);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("run_crossover", kHighsOnString);
  h.setOptionValue("timeless_log", kHighsOnString);
  REQUIRE(h.setOptionValue("ipm_crossover_start_max_optimal_iterations",
                           max_optimal_iter) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("ipm_crossover_start_max_residual_factor",
                           residual_factor) == HighsStatus::kOk);
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/" + model;
  REQUIRE(h.readModel(filename) != HighsStatus::kError);
  std::string log;
  h.setCallback([&](int callback_type, const std::string& message,
                    const HighsCallbackOutput*, HighsCallbackInput*, void*) {
    if (callback_type != kCallbackLogging) return;
    if (message.find("IPM stopped optimal after") != std::string::npos ||
        message.find("Running crossover") != std::string::npos ||
        message.find("Status crossover") != std::string::npos)
      log += message;
  });
  h.startCallback(kCallbackLogging);
  h.run();
  h.stopCallback(kCallbackLogging);
  return log;
}

TEST_CASE("test-ipx-crossover-start-max-optimal-iterations", "[highs_hipo]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  HighsInt value;
  REQUIRE(h.getOptionValue("ipm_crossover_start_max_optimal_iterations",
                           value) == HighsStatus::kOk);
  REQUIRE(value == -1);
  REQUIRE(h.setOptionValue("ipm_crossover_start_max_optimal_iterations", -2) ==
          HighsStatus::kError);
  double factor;
  REQUIRE(h.getOptionValue("ipm_crossover_start_max_residual_factor", factor) ==
          HighsStatus::kOk);
  REQUIRE(factor == 10);

  // Where IPX (standalone, or HiPO's crossover with IPX) iterates at a
  // feasible and optimal iterate before the residuals after dropping are
  // below start_crossover_tolerance (presolve off)
  struct Case {
    std::string solver;
    std::string model;
    double objective;
    std::vector<HighsInt> limits;
  };
  const std::vector<Case> cases = {
      {kIpxString, "80bau3b.mps", 9.8722419241e+05, {0, 1}},
      {kHipoString, "bandm.mps", -1.5862801845e+02, {0}},
  };
  for (const Case& c : cases) {
    // No limit: IPX iterates until the residuals after dropping are below
    // start_crossover_tolerance
    std::string log = solveCrossoverStartLimit(h, c.model, c.solver, -1);
    CAPTURE(c.solver, c.model, log);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(log.find("IPM stopped optimal after") == std::string::npos);
    const HighsInt unlimited_iterations = h.getInfo().ipm_iteration_count;
    for (const HighsInt k : c.limits) {
      log = solveCrossoverStartLimit(h, c.model, c.solver, k);
      CAPTURE(k, log, h.getInfo().ipm_iteration_count, unlimited_iterations);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::abs(h.getInfo().objective_function_value - c.objective) <
              1e-8 * std::abs(c.objective));
      REQUIRE(log.find("IPM stopped optimal after " + std::to_string(k) +
                       " iterations") != std::string::npos);
      REQUIRE(h.getInfo().ipm_iteration_count < unlimited_iterations);
    }
    // Residual factor 1: the limit applies only where IPX stops anyway
    log = solveCrossoverStartLimit(h, c.model, c.solver, 0, 1.0);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(log.find("IPM stopped optimal after") == std::string::npos);
    REQUIRE(h.getInfo().ipm_iteration_count == unlimited_iterations);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-no-best-iterate", "[highs_hipo]") {
  // Upstream issue 3748: with bounds beyond the default infinite bound, no
  // iterate has a finite violation, so none is saved as the best one, and HiPO
  // read empty vectors when it went back to it
  for (const std::string engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    for (const bool centrality_overflow : {true, false}) {
      HighsLp lp;
      if (centrality_overflow) {
        // min 1e19 x + y, x + y >= 1, 0 <= x <= 1e300, y free
        lp.num_col_ = 2;
        lp.col_cost_ = {1e19, 1};
        lp.col_lower_ = {0, -kHighsInf};
        lp.col_upper_ = {1e300, kHighsInf};
        lp.a_matrix_.start_ = {0, 1, 2};
        lp.a_matrix_.index_ = {0, 0};
        lp.a_matrix_.value_ = {1, 1};
      } else {
        // min 1000 x + y + 1e-6 z, x + y + 1e-8 z >= 1, 0 <= x <= 1e306,
        // y free, z >= 0
        lp.num_col_ = 3;
        lp.col_cost_ = {1000, 1, 1e-6};
        lp.col_lower_ = {0, -kHighsInf, 0};
        lp.col_upper_ = {1e306, kHighsInf, kHighsInf};
        lp.a_matrix_.start_ = {0, 1, 2, 3};
        lp.a_matrix_.index_ = {0, 0, 0};
        lp.a_matrix_.value_ = {1, 1, 1e-8};
      }
      lp.num_row_ = 1;
      lp.row_lower_ = {1};
      lp.row_upper_ = {kHighsInf};

      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      REQUIRE(highs.setOptionValue("infinite_bound", kHighsInf) ==
              HighsStatus::kOk);
      highs.setOptionValue("presolve", kHighsOffString);
      highs.setOptionValue("solver", kHipoString);
      REQUIRE(highs.setOptionValue("hipo_engine", engine) == HighsStatus::kOk);
      REQUIRE(highs.passModel(lp) != HighsStatus::kError);
      // The LP is outside what the solver can scale: any status without a
      // wrong claim is right, but it must return
      highs.run();
      const HighsModelStatus status = highs.getModelStatus();
      REQUIRE(status != HighsModelStatus::kInfeasible);
      REQUIRE(status != HighsModelStatus::kUnbounded);
      if (status == HighsModelStatus::kOptimal)
        REQUIRE(highs.getInfo().objective_function_value ==
                Approx(1).epsilon(1e-6));
    }
  }
}

TEST_CASE("test-hipo-double-swap", "[highs_hipo]") {
  // Pivoting could swap the same column twice while only the last swap was
  // recorded, so the solve used a wrong permutation, and HiPO failed with NaN
  for (const std::string engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", kHipoString);
    REQUIRE(highs.setOptionValue("hipo_engine", engine) == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("hipo_system", kHipoAugmentedString) ==
            HighsStatus::kOk);
    REQUIRE(highs.readModel(std::string(HIGHS_DIR) +
                            "/check/instances/hipo-double-swap.mps") ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value -
                      1419.10341768) < 1e-4);
  }
}

// Access to the private members of the solvers of both engines that the next
// tests need. The arguments of an explicit instantiation are not subject to
// access checks.
namespace {
template <typename Tag, typename Tag::type member>
struct SolverAccess {
  friend typename Tag::type access(Tag) { return member; }
};
#define HIPO_SOLVER_ACCESS(engine, tag, member_type, member) \
  struct tag {                                               \
    using type = member_type engine::Solver::*;              \
    friend type access(tag);                                 \
  };                                                         \
  template struct SolverAccess<tag, &engine::Solver::member>;
HIPO_SOLVER_ACCESS(hipo, SolverModel, hipo::Model, model_)
HIPO_SOLVER_ACCESS(hipo, SolverIterate, std::unique_ptr<hipo::Iterate>, it_)
HIPO_SOLVER_ACCESS(hipo, SolverInfo, hipo::Info, info_)
HIPO_SOLVER_ACCESS(hipo, SolverControlsTag, hipo::SolverControls, controls_)
HIPO_SOLVER_ACCESS(hipo, SolverNumCol, hipo::Int, n_)
HIPO_SOLVER_ACCESS(hipo, SolverAlphaPrimal, double, alpha_primal_)
HIPO_SOLVER_ACCESS(hipo, SolverAlphaDual, double, alpha_dual_)
HIPO_SOLVER_ACCESS(hipo_v1, V1Model, hipo_v1::Model, model_)
HIPO_SOLVER_ACCESS(hipo_v1, V1Iterate, std::unique_ptr<hipo_v1::Iterate>, it_)
HIPO_SOLVER_ACCESS(hipo_v1, V1Info, hipo_v1::Info, info_)
HIPO_SOLVER_ACCESS(hipo_v1, V1Regul, hipo_v1::Regularisation, regul_)
HIPO_SOLVER_ACCESS(hipo_v1, V1NumCol, hipo_v1::Int, n_)
HIPO_SOLVER_ACCESS(hipo_v1, V1AlphaPrimal, double, alpha_primal_)
HIPO_SOLVER_ACCESS(hipo_v1, V1AlphaDual, double, alpha_dual_)
#undef HIPO_SOLVER_ACCESS
struct SolverStepSizes {
  using type = void (hipo::Solver::*)();
  friend type access(SolverStepSizes);
};
template struct SolverAccess<SolverStepSizes, &hipo::Solver::stepSizes>;
struct V1StepSizes {
  using type = void (hipo_v1::Solver::*)();
  friend type access(V1StepSizes);
};
template struct SolverAccess<V1StepSizes, &hipo_v1::Solver::stepSizes>;

// The arguments are the pointers to the private members of Solver
template <typename Solver, typename Iterate, typename Model, typename It,
          typename Info, typename Controls, typename NumCol, typename Alpha,
          typename StepSizes>
void testStepWithinBoundary(Model model_, It it_, Info info_,
                            Controls controls_, NumCol n_, Alpha alpha_primal_,
                            Alpha alpha_dual_, StepSizes stepSizes) {
  // One component blocks the primal step and another one the dual step. All
  // other complementarity products are zero, so the target of the Mehrotra
  // heuristic is negligible, and the step that reaches it is the exact step to
  // the boundary. The step must stay within the damped step to the boundary,
  // otherwise rounding can make the blocking component negative.
  const HighsInt num_col = 1000;
  const double damp = 1.0 - 1e3 * std::numeric_limits<double>::epsilon();

  for (const bool lower : {true, false}) {
    HighsLp lp;
    lp.num_col_ = num_col;
    lp.num_row_ = 1;
    lp.col_cost_.assign(num_col, 1.0);
    lp.col_lower_.assign(num_col, lower ? 0.0 : -kHighsInf);
    lp.col_upper_.assign(num_col, lower ? kHighsInf : 0.0);
    lp.row_lower_ = {1.0};
    lp.row_upper_ = {1.0};
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_col_ = num_col;
    lp.a_matrix_.num_row_ = 1;
    lp.a_matrix_.start_.resize(num_col + 1);
    for (HighsInt i = 0; i <= num_col; ++i) lp.a_matrix_.start_[i] = i;
    lp.a_matrix_.index_.assign(num_col, 0);
    lp.a_matrix_.value_.assign(num_col, 1.0);

    Solver solver;
    REQUIRE(solver.load(lp, HighsHessian()) == 0);
    auto& model = solver.*model_;
    REQUIRE(model.n() == num_col);
    solver.*n_ = model.n();
    std::unique_ptr<Iterate>& it = solver.*it_;
    it.reset(new Iterate(model, solver.*info_, solver.*controls_));

    std::vector<double>& x = lower ? it->xl : it->xu;
    std::vector<double>& z = lower ? it->zl : it->zu;
    std::vector<double>& dx = lower ? it->delta.xl : it->delta.xu;
    std::vector<double>& dz = lower ? it->delta.zl : it->delta.zu;

    HighsRandom random(1);
    HighsInt num_negative = 0;
    HighsInt num_beyond = 0;
    HighsInt num_short = 0;
    for (HighsInt draw = 0; draw < 2000; ++draw) {
      it->clearIter();
      it->delta.clear();
      x[0] = 1.0 + random.fraction();
      z[0] = 1.0 + random.fraction();
      x[1] = 1.0 + random.fraction();
      z[1] = 1.0 + random.fraction();
      dx[0] = -x[0] * (1.5 + random.fraction());
      dz[1] = -z[1] * (1.5 + random.fraction());
      const double safe_primal = -(x[0] * damp) / dx[0];
      const double safe_dual = -(z[1] * damp) / dz[1];

      (solver.*stepSizes)();
      const double alpha_primal = solver.*alpha_primal_;
      const double alpha_dual = solver.*alpha_dual_;

      // a few units of rounding, far below the damping of 1000 units
      const double slack = 1.0 + 8 * std::numeric_limits<double>::epsilon();
      if (alpha_primal > safe_primal * slack || alpha_dual > safe_dual * slack)
        ++num_beyond;
      if (alpha_primal < 0.9 * safe_primal || alpha_dual < 0.9 * safe_dual)
        ++num_short;
      it->makeStep(alpha_primal, alpha_dual);
      if (x[0] < 0.0 || z[1] < 0.0) ++num_negative;
    }
    REQUIRE(num_negative == 0);
    REQUIRE(num_beyond == 0);
    REQUIRE(num_short == 0);
  }
}
}  // namespace

TEST_CASE("test-hipo-step-within-boundary", "[highs_hipo]") {
  testStepWithinBoundary<hipo::Solver, hipo::Iterate>(
      access(SolverModel()), access(SolverIterate()), access(SolverInfo()),
      access(SolverControlsTag()), access(SolverNumCol()),
      access(SolverAlphaPrimal()), access(SolverAlphaDual()),
      access(SolverStepSizes()));
}

TEST_CASE("test-hipo-v1-step-within-boundary", "[highs_hipo]") {
  testStepWithinBoundary<hipo_v1::Solver, hipo_v1::Iterate>(
      access(V1Model()), access(V1Iterate()), access(V1Info()),
      access(V1Regul()), access(V1NumCol()), access(V1AlphaPrimal()),
      access(V1AlphaDual()), access(V1StepSizes()));
}

// Runs HiPO on lp and returns the log
static std::string solveLdltBackend(Highs& h, const HighsLp& lp,
                                    const std::string& backend,
                                    const HighsInt threads,
                                    const std::string& engine) {
  h.resetThreadScheduler(true);
  h.setOptionValue("output_flag", true);
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("solver", kHipoString);
  h.setOptionValue("hipo_engine", engine);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("run_crossover", kHighsOffString);
  h.setOptionValue("timeless_log", kHighsOnString);
  h.setOptionValue("threads", threads);
  REQUIRE(h.setOptionValue(kHipoLdltBackendString, backend) ==
          HighsStatus::kOk);
  std::string log;
  h.setCallback([&](int callback_type, const std::string& message,
                    const HighsCallbackOutput*, HighsCallbackInput*, void*) {
    if (callback_type == kCallbackLogging) log += message;
  });
  h.startCallback(kCallbackLogging);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  h.run();
  h.stopCallback(kCallbackLogging);
  return log;
}

// Feasible and bounded LP: b = A * x0 with x0 between the bounds, and
// c = A^T * y0 + z0. Many short columns, some free, one dense, and repeated
// rows, so that the unregularised systems are singular.
static HighsLp makeLdltLp(const HighsInt num_row, const HighsInt num_col,
                          const HighsInt seed) {
  HighsRandom random(seed);
  HighsLp lp;
  const HighsInt distinct = num_row - 3;
  lp.num_row_ = num_row;
  lp.num_col_ = num_col;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = num_col;
  lp.a_matrix_.num_row_ = num_row;
  std::vector<double> activity(num_row, 0.0), y0(num_row, 0.0);
  for (HighsInt i = 0; i < distinct; ++i) y0[i] = random.real(-1, 1);
  for (HighsInt j = 0; j < num_col; ++j) {
    std::set<HighsInt> rows;
    const HighsInt len = j == 0 ? distinct : random.integer(1, 8);
    while (static_cast<HighsInt>(rows.size()) < len)
      rows.insert(j == 0 ? rows.size() : random.integer(0, distinct));
    // rows distinct, ... repeat rows 0, ...
    for (HighsInt k = 0; k < num_row - distinct; ++k)
      if (rows.count(k)) rows.insert(distinct + k);
    const double x0 = random.fraction() < 0.5 ? 0.0 : random.real(0, 10);
    std::vector<double> value(num_row, 0.0);
    double cost = 0.0;
    for (HighsInt i : rows) {
      value[i] = i < distinct
                     ? random.real(-1, 1) * std::pow(10., random.integer(0, 4))
                     : value[i - distinct];
      lp.a_matrix_.index_.push_back(i);
      lp.a_matrix_.value_.push_back(value[i]);
      activity[i] += value[i] * x0;
      cost += value[i] * y0[i];
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    const bool is_free = j % 17 == 3;
    lp.col_lower_.push_back(is_free ? -kHighsInf : 0.0);
    lp.col_upper_.push_back(j % 5 == 1 ? 10.0 : kHighsInf);
    if (is_free) lp.col_upper_.back() = kHighsInf;
    lp.col_cost_.push_back(cost +
                           (is_free || x0 > 0 ? 0.0 : random.real(0, 1)));
  }
  lp.row_lower_ = activity;
  lp.row_upper_ = activity;
  return lp;
}

TEST_CASE("test-hipo-ldlt-backend-option", "[highs_hipo]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.getOptions().hipo_ldlt_backend == kHipoLdltNative);
  REQUIRE(h.setOptionValue(kHipoLdltBackendString, "other") ==
          HighsStatus::kError);
#ifdef HIGHS_WITH_GTLU
  const HighsStatus expected = HighsStatus::kOk;
#else
  const HighsStatus expected = HighsStatus::kError;
#endif
  REQUIRE(h.setOptionValue(kHipoLdltBackendString, kHipoLdltGtlu) == expected);
  REQUIRE(h.setOptionValue(kHipoLdltBackendString, kHipoLdltNativeReduced) ==
          expected);
  REQUIRE(h.setOptionValue(kHipoLdltBackendString, kHipoLdltAuto) ==
          HighsStatus::kOk);

  // v1 has only its own factorisation
  const HighsLp lp = makeLdltLp(30, 80, 1);
  const std::string log =
      solveLdltBackend(h, lp, kHipoLdltAuto, 1, kHipoEngineV1);
  REQUIRE(log.find("is ignored by hipo_engine = v1") != std::string::npos);
  REQUIRE(log.find("LDL^T backend:") == std::string::npos);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ldlt-backend", "[highs_hipo]") {
  std::vector<std::string> backends = {kHipoLdltNative, kHipoLdltAuto};
#ifdef HIGHS_WITH_GTLU
  backends.push_back(kHipoLdltGtlu);
  backends.push_back(kHipoLdltNativeReduced);
#endif
  Highs h;
  for (HighsInt seed = 1; seed <= 3; ++seed) {
    const HighsLp lp = makeLdltLp(60 * seed, 200 * seed, seed);
    double objective = 0.0;
    for (const std::string& backend : backends) {
      CAPTURE(seed, backend);
      const std::string log =
          solveLdltBackend(h, lp, backend, 1, kHipoEngineAdaptive);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(log.find("Switching LDL^T backend") == std::string::npos);
      const double value = h.getInfo().objective_function_value;
      if (backend == kHipoLdltNative) objective = value;
      REQUIRE(std::fabs(value - objective) <=
              1e-6 * (1.0 + std::fabs(objective)));
      if (backend == kHipoLdltGtlu)
        REQUIRE(log.find("gtlu (") != std::string::npos);
      if (backend == kHipoLdltNativeReduced)
        REQUIRE(log.find("FactorHighs on the reduced system") !=
                std::string::npos);
      if (backend == kHipoLdltNative)
        REQUIRE(log.find("LDL^T backend:") == std::string::npos);
    }
  }
  h.resetThreadScheduler(true);
}

#ifdef HIGHS_WITH_GTLU
TEST_CASE("test-hipo-ldlt-backend-instances", "[highs_hipo]") {
  for (const std::string& backend : {kHipoLdltGtlu, kHipoLdltNativeReduced}) {
    CAPTURE(backend);
    Highs h;
    h.setOptionValue("hipo_engine", kHipoEngineAdaptive);
    h.setOptionValue(kHipoLdltBackendString, backend);
    runHipoTest(h, "afiro.mps", -464.753);
    runHipoTest(h, "adlittle.mps", 2.2549e5);
    runHipoTest(h, "80bau3b.mps", 9.8722e5);
    // separable and general quadratic objectives
    runHipoTest(h, "qptestnw.lp", -6.4500);
    runHipoTest(h, "qjh.lp", -5.2500);
    runHipoTest(h, "primal1.mps", -3.501296e-2);
    runHipoTest(h, "klein1.mps", 0, HighsModelStatus::kInfeasible, "off");
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("test-hipo-ldlt-backend-auto", "[highs_hipo]") {
  // auto uses gtlu if the reduction removes most columns, unless the reduced
  // system is small or its factor close to dense
  auto makeLp = [](HighsInt num_row, HighsInt short_columns,
                   HighsInt long_columns, bool banded) {
    HighsRandom random(1);
    HighsLp lp;
    lp.num_row_ = num_row;
    lp.num_col_ = short_columns + long_columns;
    lp.a_matrix_.format_ = MatrixFormat::kColwise;
    lp.a_matrix_.num_row_ = num_row;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.row_lower_.assign(num_row, 0.0);
    for (HighsInt j = 0; j < lp.num_col_; ++j) {
      const HighsInt len = j < short_columns ? 2 : 6;
      std::set<HighsInt> rows;
      rows.insert(j % num_row);
      while (static_cast<HighsInt>(rows.size()) < len)
        rows.insert(banded ? (j + rows.size()) % num_row
                           : random.integer(0, num_row));
      for (HighsInt i : rows) {
        const double value = random.real(0.5, 2);
        lp.a_matrix_.index_.push_back(i);
        lp.a_matrix_.value_.push_back(value);
        lp.row_lower_[i] += value;
      }
      lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
      lp.col_cost_.push_back(random.real(1, 2));
    }
    lp.col_lower_.assign(lp.num_col_, 0.0);
    lp.col_upper_.assign(lp.num_col_, kHighsInf);
    lp.row_upper_.assign(num_row, kHighsInf);
    return lp;
  };
  Highs h;
  auto usesGtlu = [&](const HighsLp& lp) {
    const std::string log =
        solveLdltBackend(h, lp, kHipoLdltAuto, 1, kHipoEngineAdaptive);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    const bool gtlu = log.find("gtlu (") != std::string::npos;
    const bool native = log.find("FactorHighs (auto)") != std::string::npos;
    REQUIRE(gtlu != native);
    return gtlu;
  };
  REQUIRE(usesGtlu(makeLp(5000, 10000, 0, true)));
  // small
  REQUIRE(!usesGtlu(makeLp(500, 1000, 0, true)));
  // few columns to eliminate, with those of the row activities
  REQUIRE(!usesGtlu(makeLp(2000, 1000, 5000, true)));
  // dense factor
  REQUIRE(!usesGtlu(makeLp(600, 4000, 3600, false)));
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ldlt-backend-failure", "[highs_hipo]") {
  // FactorHighs takes over if gtlu fails, in the starting point or later
  struct FailAt {
    explicit FailAt(HighsInt k) { hipo::GtluSolver::test_fail_at = k; }
    ~FailAt() { hipo::GtluSolver::test_fail_at = 0; }
  };
  const HighsLp lp = makeLdltLp(120, 400, 2);
  Highs h;
  solveLdltBackend(h, lp, kHipoLdltNative, 1, kHipoEngineAdaptive);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double objective = h.getInfo().objective_function_value;
  solveLdltBackend(h, lp, kHipoLdltGtlu, 1, kHipoEngineAdaptive);
  REQUIRE(h.getInfo().ipm_iteration_count > 6);
  for (const HighsInt fail_at : {1, 2, 6}) {
    for (const HighsInt threads : {1, 4}) {
      CAPTURE(fail_at, threads);
      FailAt fail(fail_at);
      const std::string log =
          solveLdltBackend(h, lp, kHipoLdltGtlu, threads, kHipoEngineAdaptive);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      const std::string message = "Switching LDL^T backend to FactorHighs";
      const size_t first = log.find(message);
      REQUIRE(first != std::string::npos);
      REQUIRE(log.find(message, first + 1) == std::string::npos);
      REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <=
              1e-6 * (1.0 + std::fabs(objective)));
    }
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ldlt-backend-deterministic", "[highs_hipo]") {
  // gtlu gives the same bits for any number of threads. The LP is large enough
  // for vector operations and panels to be shared among threads.
  const HighsLp lp = makeLdltLp(2500, 12000, 7);
  HighsSolution first;
  HighsInt iterations = 0;
  for (const HighsInt threads : {1, 2, 4}) {
    CAPTURE(threads);
    Highs h;
    solveLdltBackend(h, lp, kHipoLdltGtlu, threads, kHipoEngineAdaptive);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    if (threads == 1) {
      first = h.getSolution();
      iterations = h.getInfo().ipm_iteration_count;
    }
    REQUIRE(h.getInfo().ipm_iteration_count == iterations);
    REQUIRE(h.getSolution().col_value == first.col_value);
    REQUIRE(h.getSolution().row_dual == first.row_dual);
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("test-hipo-ldlt-backend-normal-equations", "[highs_hipo]") {
  // the backends need the augmented system
  Highs h;
  h.setOptionValue(kHipoSystemString, kHipoNormalEqString);
  const HighsLp lp = makeLdltLp(30, 80, 2);
  const std::string log =
      solveLdltBackend(h, lp, kHipoLdltGtlu, 1, kHipoEngineAdaptive);
  REQUIRE(log.find("ignored with normal equations") != std::string::npos);
  REQUIRE(log.find("LDL^T backend:") == std::string::npos);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ldlt-backend-double-double", "[highs_hipo]") {
  // Rows 2k and 2k+1 share a column that is basic in one scaling, and rows 2k+1
  // and 2k+2 another. Everything else in the rows is far below its 1x1 pivot.
  const hipo::Int m = 80;
  HighsLp lp;
  lp.num_row_ = m;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_row_ = m;
  std::vector<double> scaling, other_scaling;
  auto column = [&](const std::vector<HighsInt>& rows, double first,
                    double second) {
    for (HighsInt i : rows) {
      lp.a_matrix_.index_.push_back(i);
      lp.a_matrix_.value_.push_back(1.0 + 0.1 * i);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    scaling.push_back(first);
    other_scaling.push_back(second);
  };
  const double basic = 1e-10, nonbasic = 1e7;
  for (HighsInt i = 0; i < m; ++i) column({i}, nonbasic, nonbasic);
  for (HighsInt i = 0; i + 1 < m; ++i)
    column({i, i + 1}, i % 2 ? nonbasic : basic, i % 2 ? basic : nonbasic);
  const HighsInt n = scaling.size();
  lp.num_col_ = lp.a_matrix_.num_col_ = n;
  lp.col_cost_.assign(n, 1.0);
  lp.col_lower_.assign(n, 0.0);
  lp.col_upper_.assign(n, kHighsInf);
  lp.row_lower_.assign(m, 1.0);
  lp.row_upper_ = lp.row_lower_;

  HighsTaskExecutor::shutdown(true);
  highs::parallel::initialize_scheduler(1);
  hipo::Model model;
  REQUIRE(model.init(lp, HighsHessian()) == 0);
  REQUIRE(model.n() == n);
  REQUIRE(model.m() == m);
  hipo::Options options;
  options.ordering = kHipoAmdString;
  options.ldlt_backend = kHipoLdltGtlu;
  hipo::SolverControls controls;
  controls.reg_p_factor.assign(n, 1.0);
  controls.reg_d_factor.assign(m, 1.0);
  hipo::Info info;
  hipo::Logger logger;
  hipo::Control control;
  hipo::Iterate iterate(model, info, controls);
  iterate.history.append();
  hipo::KktMatrix kkt(model, controls, info, logger, options);
  hipo::GtluSolver solver(hipo::GtluSolver::Engine::kGtlu, kkt, options, model,
                          controls, info, iterate, logger, control);
  REQUIRE(solver.setup() == 0);

  // largest error of the solution, for a solution of ones
  auto error = [&]() {
    std::vector<double> bx(n, 0.0), by(m, 0.0), x(n), y(m);
    for (HighsInt j = 0; j < n + m; ++j)
      for (HighsInt el = kkt.ptrAS[j]; el < kkt.ptrAS[j + 1]; ++el) {
        const HighsInt i = kkt.rowsAS[el];
        const double v = kkt.valAS[el];
        (i < n ? bx[i] : by[i - n]) += v;
        if (i != j) bx[j] += v;
      }
    for (HighsInt j = 0; j < n; ++j) bx[j] -= controls.regP(j);
    for (HighsInt i = 0; i < m; ++i) by[i] += controls.regD(i);
    REQUIRE(solver.solveAS(bx, by, x, y) == 0);
    double worst = 0.0;
    for (double v : x) worst = std::max(worst, std::fabs(v - 1.0));
    for (double v : y) worst = std::max(worst, std::fabs(v - 1.0));
    return worst;
  };

  REQUIRE(solver.factorAS(scaling) == 0);
  const double before = error();
  // not if the factor does not fit in the memory limit
  using Safer = hipo::LinearSolver::Safer;
  const double memory_limit = options.memory_limit;
  options.memory_limit = 1.0;
  REQUIRE(solver.saferFactorisation() == Safer::kOtherSolver);
  REQUIRE(solver.valid_);
  options.memory_limit = memory_limit;

  REQUIRE(solver.saferFactorisation() == Safer::kRefactorise);
  REQUIRE(solver.factorAS(scaling) == 0);
  const double after = error();
  CAPTURE(before, after);
  REQUIRE(before > 1e-2);
  REQUIRE(after < 1e-6);
  hipo::FactorInfo factor_info;
  solver.getFactorInfo(factor_info);
  REQUIRE(factor_info.num_neg == n);
  REQUIRE(factor_info.num_pos == m);

  // there is nothing better, and the next matrix is factorised in double
  REQUIRE(solver.saferFactorisation() == Safer::kNone);
  auto digits = [&](const std::vector<double>& theta) {
    solver.clear();
    REQUIRE(solver.factorAS(theta) == 0);
    return error() < 1e-6;
  };
  REQUIRE(!digits(other_scaling));
  // after a second failure in a row double-double stays for one more, after a
  // third one for three more
  for (const HighsInt more : {1, 3}) {
    CAPTURE(more);
    REQUIRE(solver.saferFactorisation() == Safer::kRefactorise);
    for (HighsInt k = 0; k <= more; ++k) REQUIRE(digits(scaling));
    REQUIRE(!digits(scaling));
  }
  // a plain factorisation that was not repeated starts from the beginning
  REQUIRE(!digits(scaling));
  REQUIRE(solver.saferFactorisation() == Safer::kRefactorise);
  REQUIRE(digits(scaling));
  REQUIRE(!digits(scaling));
  // option hipo_double_double_retry stays in double-double
  REQUIRE(solver.saferFactorisation() == Safer::kRefactorise);
  solver.alwaysDoubleDouble();
  for (HighsInt k = 0; k < 4; ++k) REQUIRE(digits(scaling));
  HighsTaskExecutor::shutdown(true);
}

TEST_CASE("test-hipo-ldlt-backend-true-matrix", "[highs_hipo]") {
  // Two equal rows: the second pivot cancels and is replaced. The matrix that
  // refinement uses must not contain the replacement.
  const HighsInt m = 2, n = 4;
  HighsLp lp;
  lp.num_row_ = lp.a_matrix_.num_row_ = m;
  lp.num_col_ = lp.a_matrix_.num_col_ = n;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  for (HighsInt j = 0; j < n; ++j) {
    for (HighsInt i = 0; i < m; ++i) {
      lp.a_matrix_.index_.push_back(i);
      lp.a_matrix_.value_.push_back(1.0 + 0.1 * j);
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
  }
  lp.col_cost_.assign(n, 1.0);
  lp.col_lower_.assign(n, 0.0);
  lp.col_upper_.assign(n, kHighsInf);
  lp.row_lower_.assign(m, 1.0);
  lp.row_upper_ = lp.row_lower_;

  HighsTaskExecutor::shutdown(true);
  highs::parallel::initialize_scheduler(1);
  hipo::Model model;
  REQUIRE(model.init(lp, HighsHessian()) == 0);
  hipo::Options options;
  options.ordering = kHipoAmdString;
  options.ldlt_backend = kHipoLdltGtlu;
  hipo::SolverControls controls;
  controls.reg_p_factor.assign(n, 1.0);
  controls.reg_d_factor.assign(m, 1.0);
  hipo::Info info;
  hipo::Logger logger;
  hipo::Control control;
  hipo::Iterate iterate(model, info, controls);
  iterate.history.append();
  hipo::KktMatrix kkt(model, controls, info, logger, options);
  hipo::GtluSolver solver(hipo::GtluSolver::Engine::kGtlu, kkt, options, model,
                          controls, info, iterate, logger, control);
  REQUIRE(solver.setup() == 0);
  // the rows are 1e10 times their regularisation times 1/eps
  REQUIRE(solver.factorAS(std::vector<double>(n, 1e-18)) == 0);

  std::vector<double> Rp, Rd;
  solver.getReg(Rp, Rd);
  for (HighsInt j = 0; j < n; ++j) REQUIRE(Rp[j] == controls.regP(j));
  for (HighsInt i = 0; i < m; ++i) REQUIRE(Rd[i] == controls.regD(i));
  HighsTaskExecutor::shutdown(true);
}

// Few positive variables, each in two rows: their tiny pivots spoil the rows
// near the solution
static HighsLp makeSpoiledLp(const HighsInt seed = 1) {
  const HighsInt m = 60, n = 120;
  HighsRandom random(seed);
  HighsLp lp;
  lp.num_row_ = m;
  lp.num_col_ = n;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_row_ = m;
  lp.a_matrix_.num_col_ = n;
  std::vector<double> activity(m, 0.0), y(m);
  for (double& v : y) v = random.real(-1, 1);
  for (HighsInt j = 0; j < n; ++j) {
    std::set<HighsInt> rows;
    while (rows.size() < 2) rows.insert(random.integer(0, m));
    double x = 0.0;
    if (random.fraction() < 0.05) {
      x = random.real(1, 10);
      x *= std::pow(10., random.integer(0, 3));
    }
    double cost = x > 0 ? 0.0 : random.real(0, 1);
    double value = 1.0;
    for (HighsInt i : rows) {
      lp.a_matrix_.index_.push_back(i);
      lp.a_matrix_.value_.push_back(value);
      activity[i] += value * x;
      cost += value * y[i];
      value = -value;
    }
    lp.a_matrix_.start_.push_back(lp.a_matrix_.index_.size());
    lp.col_cost_.push_back(cost);
  }
  lp.col_lower_.assign(n, 0.0);
  lp.col_upper_.assign(n, kHighsInf);
  lp.row_lower_ = activity;
  lp.row_upper_ = activity;

  return lp;
}

TEST_CASE("test-hipo-ldlt-backend-double-double-run", "[highs_hipo]") {
  const HighsLp lp = makeSpoiledLp();
  Highs h;
  h.setOptionValue("log_dev_level", 1);
  solveLdltBackend(h, lp, kHipoLdltNative, 1, kHipoEngineAdaptive);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double objective = h.getInfo().objective_function_value;
  HighsSolution first;
  for (const HighsInt threads : {1, 4}) {
    CAPTURE(threads);
    const std::string log =
        solveLdltBackend(h, lp, kHipoLdltGtlu, threads, kHipoEngineAdaptive);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
    // also for errors that would not need another solver
    const std::string message = "Safer factorisation, componentwise error ";
    double smallest = 1.0;
    for (size_t at = log.find(message); at != std::string::npos;
         at = log.find(message, at + 1))
      smallest = std::min(smallest, std::stod(log.substr(at + message.size())));
    REQUIRE(smallest <= 1e-6);
    REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <=
            1e-6 * (1.0 + std::fabs(objective)));
    if (threads == 1) first = h.getSolution();
    REQUIRE(h.getSolution().col_value == first.col_value);
    REQUIRE(h.getSolution().row_dual == first.row_dual);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-ldlt-backend-double-double-too-large", "[highs_hipo]") {
  // FactorHighs takes over if the factor is too large for double-double
  struct MaxFlops {
    const double old = hipo::GtluSolver::test_double_double_max_flops;
    explicit MaxFlops(double limit) {
      hipo::GtluSolver::test_double_double_max_flops = limit;
    }
    ~MaxFlops() { hipo::GtluSolver::test_double_double_max_flops = old; }
  };
  const HighsLp lp = makeSpoiledLp();
  Highs h;
  h.setOptionValue("log_dev_level", 1);
  solveLdltBackend(h, lp, kHipoLdltNative, 1, kHipoEngineAdaptive);
  const double objective = h.getInfo().objective_function_value;
  MaxFlops none(1.0);
  const std::string log =
      solveLdltBackend(h, lp, kHipoLdltGtlu, 1, kHipoEngineAdaptive);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <=
          1e-6 * (1.0 + std::fabs(objective)));
  // once, after an error above 1e-6 and not before
  const std::string message = "Safer factorisation, componentwise error ";
  HighsInt num_messages = 0;
  for (size_t at = log.find(message); at != std::string::npos;
       at = log.find(message, at + 1), ++num_messages)
    REQUIRE(std::stod(log.substr(at + message.size())) > 1e-6);
  REQUIRE(num_messages > 0);
  const std::string takeover = "Switching LDL^T backend to FactorHighs";
  const size_t first = log.find(takeover);
  REQUIRE(first != std::string::npos);
  REQUIRE(log.find(takeover, first + 1) == std::string::npos);
  h.resetThreadScheduler(true);
}

TEST_CASE("test-hipo-double-double-retry", "[highs_hipo]") {
  // the native factorisation, on either system, moves to double-double
  struct FailAt {
    explicit FailAt(HighsInt k) { hipo::GtluSolver::test_fail_at = k; }
    ~FailAt() { hipo::GtluSolver::test_fail_at = 0; }
  };
  Highs h;
  h.setOptionValue("log_dev_level", 1);
  REQUIRE(!h.getOptions().hipo_double_double_retry);
  for (const std::string& system : {kHipoNormalEqString, kHipoAugmentedString})
    for (const std::string& factor :
         {kHipoFactorMultifrontal, kHipoFactorUplooking}) {
      CAPTURE(system, factor);
      // seeds with inaccurate directions: in the last iteration alone with the
      // augmented system
      const HighsLp lp = makeSpoiledLp(system == kHipoNormalEqString ? 1 : 2);
      h.setOptionValue(kHipoSystemString, system);
      h.setOptionValue(kHipoFactorString, factor);
      h.setOptionValue(kHipoDoubleDoubleRetryString, false);
      std::string log =
          solveLdltBackend(h, lp, kHipoLdltNative, 1, kHipoEngineAdaptive);
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(log.find("Safer factorisation") == std::string::npos);
      const double objective = h.getInfo().objective_function_value;
      h.setOptionValue(kHipoDoubleDoubleRetryString, true);
      // the native factorisation comes back if double-double fails, at once or
      // later, with the system that it had
      for (const HighsInt fail_at : {0, 1, 2}) {
        CAPTURE(fail_at);
        if (fail_at == 2 && system == kHipoAugmentedString) continue;
        FailAt fail(fail_at);
        log = solveLdltBackend(h, lp, kHipoLdltNative, 1, kHipoEngineAdaptive);
        REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
        // on a line of its own, besides the one of the iteration
        const std::string message = "\nSafer factorisation, ";
        const size_t at = log.find(message);
        REQUIRE(at != std::string::npos);
        // it is the last change of factorisation
        if (fail_at == 0)
          REQUIRE(log.find(message, at + 1) == std::string::npos);
        REQUIRE((log.find("back to the native") != std::string::npos) ==
                (fail_at > 0));
        REQUIRE(std::fabs(h.getInfo().objective_function_value - objective) <=
                1e-6 * (1.0 + std::fabs(objective)));
      }
    }
  h.resetThreadScheduler(true);
}
#endif
