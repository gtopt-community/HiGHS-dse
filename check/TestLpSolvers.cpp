#include <cstring>
#include <fstream>
#include <new>
#include <stdexcept>
#include <thread>

#include "HCheckConfig.h"
#include "Highs.h"
#include "PerturbedLp.h"
#include "catch.hpp"
#include "lp_data/HighsSolve.h"
#include "simplex/HApp.h"

const bool dev_run = false;

void testDualObjective(const std::string model) {
  HighsStatus return_status;

  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  highs.readModel(model_file);
  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);
  double dual_objective;
  return_status = highs.getDualObjectiveValue(dual_objective);
  REQUIRE(return_status == HighsStatus::kOk);
  double primal_objective = highs.getInfo().objective_function_value;
  double relative_primal_dual_gap =
      std::fabs(primal_objective - dual_objective) /
      std::max(1.0, std::fabs(primal_objective));
  REQUIRE(relative_primal_dual_gap < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("simplex-work-limit-over-solves", "[highs_lp_solver]") {
  // The clean-up after a crossover can be several simplex solves, first of the
  // scaled LP and then of the unscaled one. The work of each solve was counted
  // from zero, so that the limit and the log saw only the last one, and the
  // loops of primal simplex over all variables were not counted at all
  // Each row bounds the sum of 10 columns, so a tableau row and column are
  // short and an iteration does little but choose the column
  const HighsInt num_row = 300;
  HighsLp lp;
  lp.num_row_ = num_row;
  lp.num_col_ = 10 * num_row;
  lp.row_lower_.assign(num_row, -kHighsInf);
  lp.row_upper_.assign(num_row, 1);
  lp.a_matrix_.start_ = {0};
  for (HighsInt j = 0; j < lp.num_col_; j++) {
    lp.col_cost_.push_back(-1 - (7 * j) % 11);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(kHighsInf);
    lp.a_matrix_.index_.push_back(j / 10);
    lp.a_matrix_.value_.push_back(1);
    lp.a_matrix_.start_.push_back(j + 1);
  }
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;

  HighsOptions options;
  options.output_flag = dev_run;
  options.simplex_strategy = kSimplexStrategyPrimal;
  HighsBasis basis;
  HighsSolution solution;
  HighsInfo info;
  info.simplex_iteration_count = 0;
  HighsCallback callback(nullptr);
  HighsTimer timer;
  HighsProfiling profiling;
  highs::parallel::initialize_scheduler(1);
  profiling.initialize(timer, false);
  HEkk ekk;
  ekk.setPointers(&callback, &options, &timer);
  HighsLpSolverObject solver(lp, basis, solution, info, ekk, callback, options,
                             timer);
  solver.setProfiling(&profiling);

  ekk.startWorkAccumulation(kHighsInf);
  REQUIRE(solveLpSimplex(solver) == HighsStatus::kOk);
  REQUIRE(solver.model_status_ == HighsModelStatus::kOptimal);
  const double iterations = info.simplex_iteration_count;
  REQUIRE(iterations >= num_row);
  const double unit = ekk.solve_work_unit_;
  const double first_work = ekk.solveWork();
  REQUIRE(ekk.solve_untimed_work_ > iterations * (lp.num_col_ + lp.num_row_));
  // The second solve starts from the optimal basis and has little to do
  auto changeCost = [&]() {
    lp.col_cost_[0] -= 100;
    ekk.updateStatus(LpAction::kNewCosts);
    REQUIRE(solveLpSimplex(solver) == HighsStatus::kOk);
    REQUIRE(solver.model_status_ == HighsModelStatus::kOptimal);
  };
  changeCost();
  REQUIRE(ekk.solveWork() >= first_work);
  REQUIRE(ekk.solve_work_unit_ == unit);
  ekk.stopWorkAccumulation();
  // Other solves count from zero
  changeCost();
  REQUIRE(ekk.solveWork() < first_work);

  // The limit stops the solve
  HEkk limited;
  limited.setPointers(&callback, &options, &timer);
  HighsBasis no_basis;
  HighsLpSolverObject limited_solver(lp, no_basis, solution, info, limited,
                                     callback, options, timer);
  limited_solver.setProfiling(&profiling);
  limited.startWorkAccumulation(0.5 * first_work / unit);
  solveLpSimplex(limited_solver);
  REQUIRE(limited.solve_work_limit_reached_);
  REQUIRE(limited_solver.model_status_ == HighsModelStatus::kIterationLimit);
  Highs::resetThreadScheduler(true);
}

TEST_CASE("mip-with-lp-solver", "[highs_lp_solver]") {
  // When solving the relaxation of a MIP. Exposed #1406
  HighsStatus status;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/small_mip.mps";
  status = highs.readModel(filename);
  REQUIRE(status == HighsStatus::kOk);
  highs.setOptionValue("solver", kIpmString);
  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective-upper-bound", "[highs_lp_solver]") {
  std::string filename;
  HighsStatus status;
  HighsModelStatus model_status;
  bool bool_status;
  const double min_objective_function_value = -11.6389290663705;
  const double max_objective_function_value = 111.650960689315;
  const double smaller_min_objective_bound = -110.0;
  const double larger_min_objective_bound = -45.876;
  const double use_max_objective_bound = 150.0;
  double save_objective_bound;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsInfo& info = highs.getInfo();

  //  status = highs.setOptionValue("log_dev_level",
  //  kHighsLogDevLevelVerbose);
  //  highs.setOptionValue("log_dev_level", 3);
  //  highs.setOptionValue("highs_analysis_level", 4);

  double error;
  filename = std::string(HIGHS_DIR) + "/check/instances/e226.mps";
  status = highs.readModel(filename);
  REQUIRE(status == HighsStatus::kOk);

  auto testHeader = [&](const std::string& text,
                        const double* objective_bound = nullptr) {
    std::string line =
        objective_bound
            ? highsFormatToString("%s %11.4g", text.c_str(), *objective_bound)
            : text;
    if (dev_run) highsPrintStringAsHeading(line);
  };

  // Solve vanilla
  testHeader("Solving vanilla LP");
  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  error = fabs((info.objective_function_value - min_objective_function_value) /
               min_objective_function_value);
  if (dev_run) printf("\nOptimal objective value error = %g\n", error);
  REQUIRE(error < 1e-14);

  // Set dual objective value upper bound after saving the default value
  status = highs.getOptionValue("objective_bound", save_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.setOptionValue("objective_bound", larger_min_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  testHeader(
      "Solving LP with presolve, and larger dual objective value upper bound "
      "of ",
      &larger_min_objective_bound);
  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  // Switch off presolve
  status = highs.setOptionValue("presolve", "off");
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  // This larger dual objective value upper bound is satisfied during phase 2
  testHeader(
      "Solving LP without presolve, and larger dual objective value upper "
      "bound of ",
      &larger_min_objective_bound);
  status = highs.clearSolver();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  // Solve again
  // This smaller dual objective value upper bound is satisfied at the start of
  // phase 2
  testHeader(
      "Solving LP without presolve, and smaller dual objective value upper "
      "bound of ",
      &smaller_min_objective_bound);
  status = highs.setOptionValue("objective_bound", smaller_min_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  // Solve as maximization and ensure that the dual objective value upper bound
  // is used
  bool_status =
      highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk;
  REQUIRE(bool_status);

  status = highs.setOptionValue("objective_bound", use_max_objective_bound);
  REQUIRE(status == HighsStatus::kOk);

  // Solve again
  testHeader(
      "Solving LP as maximization without presolve, and dual objective value "
      "upper bound of ",
      &use_max_objective_bound);
  status = highs.setBasis();
  REQUIRE(status == HighsStatus::kOk);

  status = highs.run();
  REQUIRE(status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kObjectiveBound);

  highs.resetThreadScheduler(true);
}

TEST_CASE("blending-lp-ipm", "[highs_lp_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-8, -10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {80, 120};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 2, 4};
  highs.passModel(lp);
  highs.setOptionValue("solver", kIpmString);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.run();
  HighsInfo info = highs.getInfo();
  if (dev_run) {
    printf("Num primal infeasibilities = %d\n",
           int(info.num_primal_infeasibilities));
    printf("Max primal infeasibility   = %g\n", info.max_primal_infeasibility);
    printf("Sum primal infeasibilities = %g\n",
           info.sum_primal_infeasibilities);
    printf("Num   dual infeasibilities = %d\n",
           int(info.num_dual_infeasibilities));
    printf("Max   dual infeasibility   = %g\n", info.max_dual_infeasibility);
    printf("Sum   dual infeasibilities = %g\n", info.sum_dual_infeasibilities);
  }
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective-max", "[highs_lp_solver]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.sense_ = ObjSense::kMaximize;
  lp.offset_ = 10;
  lp.col_cost_ = {8, 10};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {80, 120};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, 2, 4};
  highs.passModel(lp);
  highs.run();
  double dual_objective;
  HighsStatus return_status = highs.getDualObjectiveValue(dual_objective);
  REQUIRE(return_status == HighsStatus::kOk);
  double primal_objective = highs.getInfo().objective_function_value;
  double relative_primal_dual_gap =
      std::fabs(primal_objective - dual_objective) /
      std::max(1.0, std::fabs(primal_objective));
  REQUIRE(relative_primal_dual_gap < 1e-12);

  highs.resetThreadScheduler(true);
}

TEST_CASE("dual-objective", "[highs_lp_solver]") {
  testDualObjective("avgas");
  testDualObjective("adlittle");
  testDualObjective("etamacro");
  testDualObjective("stair");
}

void testStandardForm(const HighsLp& lp) {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsInt sense = HighsInt(lp.sense_);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  //  highs.writeSolution("", kSolutionStylePretty);
  double required_objective_function_value =
      highs.getInfo().objective_function_value;

  HighsInt num_col;
  HighsInt num_row;
  HighsInt num_nz;
  double offset;
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kOk);

  std::vector<double> cost(num_col);
  std::vector<double> rhs(num_row);
  std::vector<HighsInt> start(num_col + 1);
  std::vector<HighsInt> index(num_nz);
  std::vector<double> value(num_nz);
  REQUIRE(highs.getStandardFormLp(num_col, num_row, num_nz, offset, cost.data(),
                                  rhs.data(), start.data(), index.data(),
                                  value.data()) == HighsStatus::kOk);

  HighsLp standard_form_lp;
  standard_form_lp.num_col_ = num_col;
  standard_form_lp.num_row_ = num_row;
  standard_form_lp.offset_ = offset;
  standard_form_lp.col_cost_ = cost;
  standard_form_lp.col_lower_.assign(num_col, 0);
  standard_form_lp.col_upper_.assign(num_col, kHighsInf);
  standard_form_lp.row_lower_ = rhs;
  standard_form_lp.row_upper_ = rhs;
  standard_form_lp.a_matrix_.start_ = start;
  standard_form_lp.a_matrix_.index_ = index;
  standard_form_lp.a_matrix_.value_ = value;
  REQUIRE(highs.passModel(standard_form_lp) == HighsStatus::kOk);
  // highs.writeModel("");
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
  highs.writeSolution("", kSolutionStylePretty);
  double objective_function_value =
      sense * highs.getInfo().objective_function_value;
  double objective_difference =
      std::fabs(objective_function_value - required_objective_function_value) /
      std::max(1.0, std::fabs(required_objective_function_value));
  REQUIRE(objective_difference < 1e-10);
  const bool look_at_presolved_lp = false;
  if (look_at_presolved_lp) {
    // Strange that presolve doesn't convert the constraints
    //
    // Ax-s = b; s >= 0 into Ax >= b
    REQUIRE(highs.passModel(standard_form_lp) == HighsStatus::kOk);
    REQUIRE(highs.presolve() == HighsStatus::kOk);
    HighsLp presolved_lp = highs.getPresolvedLp();
    REQUIRE(highs.passModel(presolved_lp) == HighsStatus::kOk);
    highs.writeModel("");
  }

  highs.resetThreadScheduler(true);
}

void testStandardFormModel(const std::string model) {
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  ;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.readModel(model_file);
  HighsLp lp = highs.getLp();
  testStandardForm(lp);

  highs.resetThreadScheduler(true);
}

TEST_CASE("standard-form-mps", "[highs_lp_solver]") {
  testStandardFormModel("avgas");
  testStandardFormModel("afiro");
}

TEST_CASE("standard-form-lp", "[highs_lp_solver]") {
  HighsLp lp;
  lp.offset_ = -0.5;
  lp.num_col_ = 4;
  lp.num_row_ = 3;
  lp.col_cost_ = {1, 1, 1, -1};
  lp.col_lower_ = {1, -kHighsInf, -kHighsInf, -1};
  lp.col_upper_ = {kHighsInf, kHighsInf, 2, 3};
  lp.row_lower_ = {0, 1, -kHighsInf};
  lp.row_upper_ = {4, kHighsInf, 4};
  lp.a_matrix_.start_ = {0, 2, 4, 6, 8};
  lp.a_matrix_.index_ = {0, 2, 0, 1, 1, 2, 0, 2};
  lp.a_matrix_.value_ = {1, 1, 1, 1, 1, 1, 1, 1};

  testStandardForm(lp);
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);

  std::vector<HighsInt> index;
  std::vector<double> value;
  // Add a fixed column and a fixed row, and maximize
  highs.passModel(lp);
  index = {0, 1, 2};
  value = {-1, 1, -1};
  REQUIRE(highs.addCol(-2.0, 1.0, 1.0, 3, index.data(), value.data()) ==
          HighsStatus::kOk);
  index = {0, 1, 2, 3};
  value = {-2, -1, 1, 3};
  REQUIRE(highs.addRow(1.0, 1.0, 4, index.data(), value.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.changeObjectiveSense(ObjSense::kMaximize) == HighsStatus::kOk);
  if (dev_run)
    printf(
        "\nNow test by adding a fixed column and a fixed row, and "
        "maximizing\n");
  testStandardForm(highs.getLp());

  highs.resetThreadScheduler(true);
}

TEST_CASE("standard-form-empty-lp", "[highs_lp_solver]") {
  // Exposed that standard_form_valid_ was not initialised if a model
  // had not been loaded - ie empty or built
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  HighsInt num_col;
  HighsInt num_row;
  HighsInt num_nz;
  double offset;
  REQUIRE(h.getStandardFormLp(num_col, num_row, num_nz, offset) ==
          HighsStatus::kOk);
  REQUIRE(num_col == 0);
  REQUIRE(num_row == 0);
  REQUIRE(num_nz == 0);
}

TEST_CASE("simplex-stats-fresh-highs", "[highs_lp_solver]") {
  // Construct Highs in memory whose bytes are all 1, so that an
  // uninitialized simplex stats validity flag would typically read as true
  void* buffer = ::operator new(sizeof(Highs));
  std::memset(buffer, 1, sizeof(Highs));
  Highs* highs = new (buffer) Highs();
  // Simplex stats not valid before run()
  const HighsSimplexStats simplex_stats = highs->getSimplexStats();
  highs->~Highs();
  ::operator delete(buffer);
  REQUIRE(!simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count == 0);
  REQUIRE(simplex_stats.num_invert == 0);
  REQUIRE(simplex_stats.row_DSE_density == 0);
}

TEST_CASE("simplex-stats", "[highs_lp_solver]") {
  Highs h;
  const HighsSimplexStats& simplex_stats = h.getSimplexStats();
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count == 0);
  REQUIRE(simplex_stats.num_invert == 1);
  REQUIRE(simplex_stats.last_invert_num_el > 0);
  REQUIRE(simplex_stats.last_factored_basis_num_el > 0);
  REQUIRE(simplex_stats.col_aq_density == 0);
  REQUIRE(simplex_stats.row_ep_density == 0);
  REQUIRE(simplex_stats.row_ap_density == 0);
  REQUIRE(simplex_stats.row_DSE_density == 0);
  if (dev_run) h.reportSimplexStats(stdout);

  h.clearSolver();
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(simplex_stats.valid);
  REQUIRE(simplex_stats.iteration_count > 0);
  REQUIRE(simplex_stats.num_invert > 0);
  REQUIRE(simplex_stats.last_invert_num_el > 0);
  REQUIRE(simplex_stats.last_factored_basis_num_el > 0);
  REQUIRE(simplex_stats.col_aq_density > 0);
  REQUIRE(simplex_stats.row_ep_density > 0);
  REQUIRE(simplex_stats.row_ap_density > 0);
  REQUIRE(simplex_stats.row_DSE_density > 0);
  if (dev_run) h.reportSimplexStats(stdout);

  h.resetThreadScheduler(true);
}

TEST_CASE("use_warm_start", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.run();
  HighsInt required_iteration_count = h.getInfo().simplex_iteration_count;
  h.setOptionValue("use_warm_start", false);
  h.run();
  HighsInt iteration_count = h.getInfo().simplex_iteration_count;
  REQUIRE(iteration_count == required_iteration_count);

  h.resetThreadScheduler(true);
}

bool fileExists(const std::string& file_name) {
  std::ifstream infile(file_name);
  return static_cast<bool>(infile.good());
}

TEST_CASE("highs-files-lp", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string write_solution_file = test_name + ".sol";
  const std::string write_basis_file = test_name + ".bas";
  const std::string write_model_file = test_name + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue("solution_file", write_solution_file);
  h.setOptionValue("write_basis_file", write_basis_file);
  h.setOptionValue("write_model_file", write_model_file);

  h.run();

  REQUIRE(fileExists(write_model_file));
  REQUIRE(fileExists(write_solution_file));
  REQUIRE(fileExists(write_basis_file));

  h.setOptionValue("solution_file", "");
  h.setOptionValue("write_basis_file", "");
  h.setOptionValue("write_model_file", "");

  h.setOptionValue("read_basis_file", write_basis_file);

  REQUIRE(h.readModel(write_model_file) == HighsStatus::kOk);

  h.run();

  REQUIRE(h.getInfo().simplex_iteration_count == 0);

  std::remove(write_model_file.c_str());
  std::remove(write_solution_file.c_str());
  std::remove(write_basis_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("highs-files-mip", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string write_solution_file = test_name + ".sol";
  const std::string write_basis_file = test_name + ".bas";
  const std::string write_model_file = test_name + ".mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/flugpl.mps";
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  h.setOptionValue("solution_file", write_solution_file);
  h.setOptionValue("write_model_file", write_model_file);

  h.run();

  REQUIRE(fileExists(write_model_file));
  REQUIRE(fileExists(write_solution_file));

  h.setOptionValue("solution_file", "");
  h.setOptionValue("write_model_file", "");

  REQUIRE(h.readModel(write_model_file) == HighsStatus::kOk);
  h.setOptionValue("read_solution_file", write_solution_file);
  HighsStatus run_status = h.run();

  REQUIRE(run_status == HighsStatus::kOk);

  std::remove(write_model_file.c_str());
  std::remove(write_solution_file.c_str());

  h.resetThreadScheduler(true);
}

/*
TEST_CASE("highs-debug-level", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";

  h.readModel(model_file);
  h.setOptionValue("solver", kIpmString);
  h.setOptionValue("highs_debug_level",  1);
  h.run();
  h.setOptionValue("highs_debug_level",  2);
  h.run();
  h.setOptionValue("highs_debug_level",  3);
  h.run();
  h.resetThreadScheduler(true);
}
*/
TEST_CASE("solver-string", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.setOptionValue(kSolverString, "fred") == HighsStatus::kError);
  REQUIRE(h.setOptionValue(kSolverString, kHighsChooseString) ==
          HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kSimplexString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);

#ifdef HIPO
  REQUIRE(h.setOptionValue(kSolverString, kHipoString) == HighsStatus::kOk);
#else
  REQUIRE(h.setOptionValue(kSolverString, kHipoString) == HighsStatus::kError);
#endif
  REQUIRE(h.setOptionValue(kSolverString, kIpxString) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue(kSolverString, kPdlpString) == HighsStatus::kOk);
}

TEST_CASE("choose-lp-solver", "[highs_lp_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(h.setOptionValue(kSolverString, kPdlpString) == HighsStatus::kOk);
  h.run();
  REQUIRE(h.getInfo().pdlp_iteration_count > 0);

  REQUIRE(h.setOptionValue(kSolverString, kIpmString) == HighsStatus::kOk);
  // h.setOptionValue("output_flag", true);
  h.run();
  REQUIRE(h.getInfo().ipm_iteration_count > 0);

  h.resetThreadScheduler(true);
}

TEST_CASE("releaseMemory", "[highs_lp_solver]") {
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  // First solve
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double first_objective = h.getInfo().objective_function_value;

  // Release memory and verify we can solve again
  REQUIRE(h.releaseMemory() == HighsStatus::kOk);

  // Second solve on a different model
  std::string model_file2 =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(h.readModel(model_file2) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  double second_objective = h.getInfo().objective_function_value;

  // Verify objectives are different (different problems)
  REQUIRE(first_objective != second_objective);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-2300", "[highs_lp_solver]") {
  // After presolve, the only dual infeasibility at the start is that
  // of a free nonbasic variable. Dual phase 2 is forced, hands over to
  // dual phase 1 without iterating, and phase 1 must not then use the
  // list of free variables that phase 2 created
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/issue-2300.mps";
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  if (dev_run) h.setOptionValue("log_dev_level", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const double optimal_objective = 4.0735475989e-04;
  REQUIRE(std::fabs(h.getInfo().objective_function_value - optimal_objective) <
          1e-12);

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3564", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "min\n obj: +230.9345703125 x12 \nst\n r0: +0.34375 x1 +0.03125 x3 "
          ">= -849.4453125\n r4: +0.015625 x0 +224 x6 = +76.37109375\n r9: "
          "+2.75 x1 +84 x3 -0.0283203125 x6 +72 x12 = -1445.8564453125\n "
          "r17lo: -0.0390625 x0 +452 x3 >= -6094.146484375\n r17up: -0.0390625 "
          "x0 +452 x3 <= -6058.146484375\nbounds\n -2 <= x0\n -inf <= x1 <= "
          "9\n x3 free\n x6 free\n -inf <= x12 <= 39\nend\n");
  fclose(file);
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("log_dev_level", 1);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kUnbounded);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3726-lp", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".lp";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "Maximize\nobj: 5 x + 4 y + 3 z\nSubject To\nc1: 2 x + 3 y + z <= "
          "5\nc2: 4 x + y + 2 z <= 11\nc3: 3 x + 4 y + 2 z <= 8\nBounds\nx <= "
          "10\ny <= 10\nz <= 10\n"
          "End\n");

  fclose(file);

  Highs h;
  std::string text;
  auto testObjectiveBound = [&](const double objective_bound,
                                const HighsModelStatus require_model_status) {
    h.clearSolver();
    std::string line =
        highsFormatToString("%s %11.4g", text.c_str(), objective_bound);
    if (dev_run) highsPrintStringAsHeading(line);
    h.setOptionValue("objective_bound", objective_bound);
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == require_model_status);
  };

  h.setOptionValue("output_flag", dev_run);
  //  h.setOptionValue("log_dev_level", 3);
  //  h.setOptionValue("highs_analysis_level", 4);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  const double optimal_objective_value = h.getObjectiveValue();
  const double attainable_objective_bound = 20;
  const double unattainable_objective_bound = 10;
  REQUIRE(attainable_objective_bound > optimal_objective_value);
  REQUIRE(unattainable_objective_bound < optimal_objective_value);

  text = "Solving max LP with attainable objective bound of ";
  testObjectiveBound(attainable_objective_bound,
                     HighsModelStatus::kObjectiveBound);
  text = "Solving max LP with unattainable objective bound of ";
  testObjectiveBound(unattainable_objective_bound, HighsModelStatus::kOptimal);

  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

const std::vector<std::string> solvers{kPdlpString, kHiPdlpString, kIpxString
#ifdef HIPO
                                       ,
                                       kHipoString
#endif
};

TEST_CASE("issue-3715", "[highs_lp_solver]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  std::string model_file = test_name + ".mps";
  FILE* file = fopen(model_file.c_str(), "w");
  fprintf(file, "%s",
          "NAME small2\nROWS\n N obj\n E s0\n E s1\n E s2\n E d0\n E d1\n E "
          "d2\n E d3\nCOLUMNS\n    f0_0 obj 9\n    f0_0 s0 1\n    f0_0 d0 1\n  "
          "  f0_1 obj 4\n    f0_1 s0 1\n    f0_1 d1 1\n    f0_2 obj 7\n    "
          "f0_2 s0 1\n    f0_2 d2 1\n    f0_3 obj 1\n    f0_3 s0 1\n    f0_3 "
          "d3 1\n    f1_0 obj 8\n    f1_0 s1 1\n    f1_0 d0 1\n    f1_1 obj "
          "8\n    f1_1 s1 1\n    f1_1 d1 1\n    f1_2 obj 8\n    f1_2 s1 1\n    "
          "f1_2 d2 1\n    f1_3 obj 7\n    f1_3 s1 1\n    f1_3 d3 1\n    f2_0 "
          "obj 8\n    f2_0 s2 1\n    f2_0 d0 1\n    f2_1 obj 4\n    f2_1 s2 "
          "1\n    f2_1 d1 1\n    f2_2 obj 7\n    f2_2 s2 1\n    f2_2 d2 1\n    "
          "f2_3 obj 2\n    f2_3 s2 1\n    f2_3 d3 1\nRHS\n    rhs s0 7267\n    "
          "rhs s1 14623\n    rhs s2 6263\n    rhs d0 7615\n    rhs d1 5870\n   "
          " rhs d2 6327\n    rhs d3 8341\n    rhs obj 147155\nENDATA\n");
  fclose(file);

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("run_crossover", kHighsOffString);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.readModel(model_file) == HighsStatus::kOk);
  for (auto& solver : solvers) {
    h.setOptionValue("solver", solver);
    std::string line = highsFormatToString("Solving with %s", solver.c_str());
    if (dev_run) highsPrintStringAsHeading(line);
    h.clearSolver();
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  }
  std::remove(model_file.c_str());

  h.resetThreadScheduler(true);
}

TEST_CASE("issue-3756", "[highs_lp_solver]") {
  // An LP passed with mods records left from another model (as the
  // MIP solver's LP relaxation inherits them) must not have them
  // undone when the solve makes mods of its own
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {kHighsInf, 1};
  lp.col_lower_ = {1, 0};
  lp.col_upper_ = {3, 4};
  lp.row_lower_ = {2};
  lp.row_upper_ = {kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  // Stale infinite cost record for column 1
  lp.mods_.save_inf_cost_variable_index = {1};
  lp.mods_.save_inf_cost_variable_cost = {5};
  lp.mods_.save_inf_cost_variable_lower = {-1};
  lp.mods_.save_inf_cost_variable_upper = {-1};
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  const HighsLp& incumbent_lp = h.getLp();
  REQUIRE(incumbent_lp.col_cost_[0] == kHighsInf);
  REQUIRE(incumbent_lp.col_lower_[0] == 1);
  REQUIRE(incumbent_lp.col_upper_[0] == 3);
  REQUIRE(incumbent_lp.col_cost_[1] == 1);
  REQUIRE(incumbent_lp.col_lower_[1] == 0);
  REQUIRE(incumbent_lp.col_upper_[1] == 4);

  h.resetThreadScheduler(true);
}

TEST_CASE("ipm-cleanup-simplex-strategy", "[highs_lp_solver]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  // 4 (primal, default), -1 keeps simplex_strategy, -2 is auto; otherwise
  // a simplex strategy
  REQUIRE(h.getOptions().ipm_cleanup_simplex_strategy ==
          kSimplexStrategyPrimal);
  REQUIRE(h.setOptionValue("ipm_cleanup_simplex_strategy",
                           kIpmCleanupSimplexStrategyAuto) == HighsStatus::kOk);
  REQUIRE(h.setOptionValue("ipm_cleanup_simplex_strategy",
                           kIpmCleanupSimplexStrategyAuto - 1) ==
          HighsStatus::kError);
  REQUIRE(h.setOptionValue("ipm_cleanup_simplex_strategy",
                           kSimplexStrategyMax + 1) == HighsStatus::kError);
  REQUIRE(h.getOptions().ipm_cleanup_near_optimal_max_primal_infeasibility ==
          1e-3);
  REQUIRE(h.setOptionValue("ipm_cleanup_near_optimal_max_primal_infeasibility",
                           -1.0) == HighsStatus::kError);
#ifdef HIPO
  // The crossover of HiPO's v1 engine on these relaxations is imprecise, so
  // HiGHS cleans up with simplex: every clean-up strategy, with the default
  // and with a large near-optimal threshold of the dual simplex, must reach
  // the same optimum and leave simplex_strategy as it was.
  //
  // threads = 1 below: an earlier test may have left the scheduler with
  // more threads, which makes run() refuse the option
  Highs::resetThreadScheduler();
  for (const std::string model : {"3015", "issue-3170"}) {
    const std::string model_file =
        std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
    double objective0 = 0;
    bool first = true;
    for (const double near_optimal : {1e-3, 1e3}) {
      for (HighsInt strategy = kIpmCleanupSimplexStrategyAuto;
           strategy <= kSimplexStrategyMax; strategy++) {
        Highs highs;
        highs.setOptionValue("output_flag", dev_run);
        highs.setOptionValue("solver", kHipoString);
        highs.setOptionValue("hipo_engine", kHipoEngineV1);
        highs.setOptionValue("presolve", kHighsOffString);
        highs.setOptionValue("threads", 1);
        highs.setOptionValue("solve_relaxation", true);
        REQUIRE(highs.setOptionValue("ipm_cleanup_simplex_strategy",
                                     strategy) == HighsStatus::kOk);
        REQUIRE(highs.setOptionValue(
                    "ipm_cleanup_near_optimal_max_primal_infeasibility",
                    near_optimal) == HighsStatus::kOk);
        REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);
        const HighsInt simplex_strategy = highs.getOptions().simplex_strategy;
        const double perturbation =
            highs.getOptions().dual_simplex_cost_perturbation_multiplier;
        highs.run();
        // auto may switch off the cost perturbation for the clean-up only
        REQUIRE(highs.getOptions().dual_simplex_cost_perturbation_multiplier ==
                perturbation);
        REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
        REQUIRE(highs.getBasis().valid);
        REQUIRE(highs.getInfo().simplex_iteration_count > 0);
        REQUIRE(highs.getOptions().simplex_strategy == simplex_strategy);
        // The clean-up's threshold is not left for later solves
        REQUIRE(
            highs.getOptions().simplex_near_optimal_max_primal_infeasibility ==
            1e-3);
        const double objective = highs.getInfo().objective_function_value;
        if (first) objective0 = objective;
        first = false;
        REQUIRE(std::fabs(objective - objective0) <=
                1e-7 * std::max(1.0, std::fabs(objective0)));
      }
    }
  }
#endif
  // An LP solved by simplex alone is unaffected by the threshold
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  double objective0 = 0;
  for (const double near_optimal : {1e-3, 1e3}) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("ipm_cleanup_near_optimal_max_primal_infeasibility",
                         near_optimal);
    REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = highs.getInfo().objective_function_value;
    if (near_optimal == 1e-3) objective0 = objective;
    REQUIRE(std::fabs(objective - objective0) <=
            1e-7 * std::max(1.0, std::fabs(objective0)));
  }
}

TEST_CASE("ipm-cleanup-options-reach-cleanup", "[highs_lp_solver]") {
#ifdef HIPO
  // The simplex clean-up after an imprecise IPM crossover runs with
  // ipm_cleanup_simplex_strategy as its simplex strategy and
  // ipm_cleanup_near_optimal_max_primal_infeasibility as its near-optimal
  // threshold, which are then restored. Both are read from the log callback
  // on the first message after HiGHS says that it cleans up
  Highs::resetThreadScheduler();
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/3015.mps";
  for (const HighsInt strategy : {HighsInt{-1}, HighsInt{kSimplexStrategyDual},
                                  HighsInt{kSimplexStrategyPrimal}}) {
    for (const double near_optimal : {1e-3, 7.0}) {
      Highs highs;
      highs.setOptionValue("output_flag", true);
      highs.setOptionValue("log_to_console", dev_run);
      highs.setOptionValue("solver", kHipoString);
      highs.setOptionValue("hipo_engine", kHipoEngineV1);
      highs.setOptionValue("presolve", kHighsOffString);
      highs.setOptionValue("threads", 1);
      highs.setOptionValue("solve_relaxation", true);
      REQUIRE(highs.setOptionValue("ipm_cleanup_simplex_strategy", strategy) ==
              HighsStatus::kOk);
      REQUIRE(highs.setOptionValue(
                  "ipm_cleanup_near_optimal_max_primal_infeasibility",
                  near_optimal) == HighsStatus::kOk);
      REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);
      const HighsInt simplex_strategy = highs.getOptions().simplex_strategy;
      bool cleanup = false;
      HighsInt seen_strategy = -2;
      double seen_near_optimal = -1;
      highs.setCallback([&](int callback_type, const std::string& message,
                            const HighsCallbackOutput*, HighsCallbackInput*,
                            void*) {
        if (callback_type != kCallbackLogging) return;
        if (message.find("IPM solution is imprecise, so clean up") !=
            std::string::npos) {
          cleanup = true;
          return;
        }
        if (cleanup && seen_strategy == -2) {
          seen_strategy = highs.getOptions().simplex_strategy;
          seen_near_optimal =
              highs.getOptions().simplex_near_optimal_max_primal_infeasibility;
        }
      });
      highs.startCallback(kCallbackLogging);
      highs.run();
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      // The crossover of HiPO's v1 engine on 3015 is imprecise
      REQUIRE(cleanup);
      REQUIRE(seen_strategy == (strategy < 0 ? simplex_strategy : strategy));
      REQUIRE(seen_near_optimal == near_optimal);
      REQUIRE(highs.getOptions().simplex_strategy == simplex_strategy);
      REQUIRE(
          highs.getOptions().simplex_near_optimal_max_primal_infeasibility ==
          1e-3);
    }
  }
  Highs::resetThreadScheduler();
#endif
}

TEST_CASE("ipm-cleanup-bound-perturbation", "[highs_lp_solver]") {
  // The crossover basis has a few primal infeasibilities. Primal simplex
  // perturbed the bounds, which made many of the degenerate basic variables
  // infeasible too: on a week UC LP 12 infeasibilities became 69,447, and the
  // clean-up took 68,000 iterations instead of 600
  const std::string option = "ipm_cleanup_primal_bound_perturbation_multiplier";
  Highs h;
  REQUIRE(h.setOptionValue("output_flag", dev_run) == HighsStatus::kOk);
  REQUIRE(h.getOptions().ipm_cleanup_primal_bound_perturbation_multiplier == 0);
  REQUIRE(h.setOptionValue(option, -1.0) == HighsStatus::kError);
#ifdef HIPO
  Highs::resetThreadScheduler();
  for (const std::string model : {"gesa2", "egout"}) {
    // Limit, multiplier of the user: the smaller one holds
    HighsInt iterations[3];
    double objective[3];
    const double value[3][2] = {{0, 1}, {1, 1}, {1, 0}};
    for (HighsInt k = 0; k < 3; k++) {
      Highs highs;
      highs.setOptionValue("output_flag", dev_run);
      highs.setOptionValue("solver", kHipoString);
      highs.setOptionValue("hipo_engine", kHipoEngineAdaptive);
      highs.setOptionValue("presolve", kHighsOffString);
      highs.setOptionValue("threads", 1);
      highs.setOptionValue("solve_relaxation", true);
      highs.setOptionValue("ipm_cleanup_simplex_strategy",
                           kSimplexStrategyPrimal);
      // Crossover starts far from the optimal face
      highs.setOptionValue("ipm_optimality_tolerance", 1e-1);
      highs.setOptionValue("start_crossover_tolerance", 1.0);
      REQUIRE(highs.setOptionValue(option, value[k][0]) == HighsStatus::kOk);
      REQUIRE(
          highs.setOptionValue("primal_simplex_bound_perturbation_multiplier",
                               value[k][1]) == HighsStatus::kOk);
      REQUIRE(highs.readModel(std::string(HIGHS_DIR) + "/check/instances/" +
                              model + ".mps") == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      // Restored after the clean-up
      REQUIRE(highs.getOptions().primal_simplex_bound_perturbation_multiplier ==
              value[k][1]);
      iterations[k] = highs.getInfo().simplex_iteration_count;
      objective[k] = highs.getInfo().objective_function_value;
    }
    CAPTURE(model, iterations[0], iterations[1]);
    REQUIRE(iterations[0] > 0);
    REQUIRE(3 * iterations[0] < iterations[1]);
    REQUIRE(iterations[2] == iterations[0]);
    REQUIRE(std::fabs(objective[0] - objective[1]) <=
            1e-7 * std::fabs(objective[0]));
  }
  Highs::resetThreadScheduler();
#endif
}

TEST_CASE("ipm-cleanup-strategy-needs-basis", "[highs_lp_solver]") {
  // IPX finds that this LP is unbounded or infeasible, so it does not run
  // crossover, and simplex finds which one without a crossover basis: it must
  // use simplex_strategy, rather than ipm_cleanup_simplex_strategy
  // min -x0 - x1 s.t. x0 - x1 <= 1, x0 - 2 x1 <= 4, x >= 0
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {-1, -1};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {kHighsInf, kHighsInf};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {1, 4};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 1, -1, -2};
  for (const HighsInt cleanup_strategy :
       {kIpmCleanupSimplexStrategyAuto, HighsInt{-1},
        HighsInt{kSimplexStrategyPrimal}}) {
    CAPTURE(cleanup_strategy);
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("solver", kIpxString);
    highs.setOptionValue("presolve", kHighsOffString);
    REQUIRE(highs.setOptionValue("simplex_strategy",
                                 HighsInt{kSimplexStrategyDual}) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("ipm_cleanup_simplex_strategy",
                                 cleanup_strategy) == HighsStatus::kOk);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    bool cleanup = false;
    HighsInt seen_strategy = -2;
    highs.setCallback([&](int callback_type, const std::string& message,
                          const HighsCallbackOutput*, HighsCallbackInput*,
                          void*) {
      if (callback_type != kCallbackLogging) return;
      if (message.find("without a basis (no crossover basis)") !=
          std::string::npos) {
        cleanup = true;
        return;
      }
      if (cleanup &&
          message.find("Clean-up strategy auto") == std::string::npos &&
          seen_strategy == -2)
        seen_strategy = highs.getOptions().simplex_strategy;
    });
    highs.startCallback(kCallbackLogging);
    highs.run();
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnbounded);
    REQUIRE(cleanup);
    REQUIRE(seen_strategy == kSimplexStrategyDual);
    REQUIRE(highs.getOptions().simplex_strategy == kSimplexStrategyDual);
  }
}

TEST_CASE("ipm-cleanup-auto-strategy", "[highs_lp_solver]") {
  // min x0 + 2 x1 s.t. 1 <= x0 + x1 <= 5, 0 <= x <= 10: one basis per
  // branch of the auto clean-up strategy
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {1, 2};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {10, 10};
  lp.row_lower_ = {1};
  lp.row_upper_ = {5};
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0, 1, 2};
  lp.a_matrix_.index_ = {0, 0};
  lp.a_matrix_.value_ = {1, 1};
  HighsOptions options;
  options.output_flag = dev_run;
  auto make = [](std::vector<double> col_value, double row_value,
                 std::vector<double> col_dual, double row_dual,
                 std::vector<HighsBasisStatus> col_status,
                 HighsBasisStatus row_status, HighsSolution& solution,
                 HighsBasis& basis) {
    solution.col_value = col_value;
    solution.row_value = {row_value};
    solution.col_dual = col_dual;
    solution.row_dual = {row_dual};
    solution.value_valid = true;
    solution.dual_valid = true;
    basis.col_status = col_status;
    basis.row_status = {row_status};
    basis.valid = true;
  };
  HighsSolution solution;
  HighsBasis basis;
  bool perturb_costs = false;
  // Primal feasible, x0 dual infeasible: x1 = 1 basic, y = 2
  make({0, 1}, 1, {-1, 0}, 2,
       {HighsBasisStatus::kLower, HighsBasisStatus::kBasic},
       HighsBasisStatus::kLower, solution, basis);
  REQUIRE(ipmCleanupAutoStrategy(options, lp, solution, basis, perturb_costs,
                                 dev_run) == kSimplexStrategyPrimal);
  REQUIRE(perturb_costs);
  // Dual feasible, row below its lower bound: slack basic, x = 0
  make({0, 0}, 0, {1, 2}, 0,
       {HighsBasisStatus::kLower, HighsBasisStatus::kLower},
       HighsBasisStatus::kBasic, solution, basis);
  REQUIRE(ipmCleanupAutoStrategy(options, lp, solution, basis, perturb_costs,
                                 dev_run) == kSimplexStrategyDual);
  REQUIRE(!perturb_costs);
  // Neither: x0 at its upper bound with a positive reduced cost, row above
  // its upper bound: primal simplex
  make({10, 0}, 10, {1, 2}, 0,
       {HighsBasisStatus::kUpper, HighsBasisStatus::kLower},
       HighsBasisStatus::kBasic, solution, basis);
  REQUIRE(ipmCleanupAutoStrategy(options, lp, solution, basis, perturb_costs,
                                 dev_run) == kSimplexStrategyPrimal);
  REQUIRE(perturb_costs);
  // Neither, with a small primal infeasibility (row 1e-5 below its lower
  // bound, as a crossover basis can be) and x0 dual infeasible: primal
  // simplex
  make({0, 1 - 1e-5}, 1 - 1e-5, {-1, 0}, 2,
       {HighsBasisStatus::kLower, HighsBasisStatus::kBasic},
       HighsBasisStatus::kLower, solution, basis);
  REQUIRE(ipmCleanupAutoStrategy(options, lp, solution, basis, perturb_costs,
                                 dev_run) == kSimplexStrategyPrimal);
  REQUIRE(perturb_costs);
  // No basis: primal simplex
  basis.valid = false;
  REQUIRE(ipmCleanupAutoStrategy(options, lp, solution, basis, perturb_costs,
                                 dev_run) == kSimplexStrategyPrimal);
  REQUIRE(perturb_costs);
}

// Infeasible LP in which dual simplex can reject num_copy rows after each of
// num_pivot basis changes:
//
// x = u - v + sum(z) + 2e-9 * sum(w), 0.1u - 0.1v >= 0.1, z_j >= 0.01
//
// y_k = 1000 * x, x <= 0.5, y_k <= 0.5
//
// with z >= 0 and w <= 0, but w >= -1e6 only as a row, so that the rays for
// the rows of y have coefficients of -2e-6 for w. They are 2e-10 relative to
// the largest value of the ray
static HighsLp stallLp(const HighsInt num_copy, const HighsInt num_pivot,
                       const HighsInt num_w) {
  const HighsInt x = 0, u = 1, v = 2, w = 3, z = w + num_w, y = z + num_pivot;
  const HighsInt row_x = 0, row_u = 1, row_w = 2, row_z = row_w + num_w,
                 row_y = row_z + num_pivot;
  HighsLp lp;
  lp.num_col_ = y + num_copy;
  lp.num_row_ = row_y + num_copy;
  lp.col_cost_.assign(lp.num_col_, 0);
  lp.col_lower_.assign(lp.num_col_, 0);
  lp.col_upper_.assign(lp.num_col_, 0.5);
  lp.row_lower_.assign(lp.num_row_, 0);
  lp.row_upper_.assign(lp.num_row_, 0);
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_.assign(1, 0);
  std::vector<HighsInt>& index = lp.a_matrix_.index_;
  std::vector<double>& value = lp.a_matrix_.value_;
  auto add = [&](const HighsInt row, const double row_value) {
    index.push_back(row);
    value.push_back(row_value);
  };
  auto endCol = [&]() { lp.a_matrix_.start_.push_back(index.size()); };
  // x
  add(row_x, 1);
  for (HighsInt k = 0; k < num_copy; k++) add(row_y + k, -1000);
  endCol();
  // u and v
  lp.col_cost_[u] = 1;
  lp.col_upper_[u] = kHighsInf;
  add(row_x, -1);
  add(row_u, 0.1);
  endCol();
  lp.col_upper_[v] = 1;
  add(row_x, 1);
  add(row_u, -0.1);
  endCol();
  lp.row_lower_[row_u] = 0.1;
  lp.row_upper_[row_u] = kHighsInf;
  for (HighsInt i = 0; i < num_w; i++) {
    lp.col_lower_[w + i] = -kHighsInf;
    lp.col_upper_[w + i] = 0;
    add(row_x, -2e-9);
    add(row_w + i, 1);
    endCol();
    lp.row_lower_[row_w + i] = -1e6;
    lp.row_upper_[row_w + i] = kHighsInf;
  }
  for (HighsInt j = 0; j < num_pivot; j++) {
    lp.col_cost_[z + j] = 1;
    lp.col_upper_[z + j] = 1;
    add(row_x, -1);
    add(row_z + j, 1);
    endCol();
    lp.row_lower_[row_z + j] = 0.01;
    lp.row_upper_[row_z + j] = kHighsInf;
  }
  for (HighsInt k = 0; k < num_copy; k++) {
    add(row_y + k, 1);
    endCol();
  }
  return lp;
}

static void setStallOptions(Highs& highs) {
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  highs.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
}

TEST_CASE("dual-simplex-large-ray", "[highs_lp_solver]") {
  // The ray that proves infeasibility has values of 1e4, so an absolute
  // tolerance for its small coefficients rejected it: all the num_copy rows
  // were tried after each basis change, and the model status was unknown
  const HighsInt num_copy = 200;
  const HighsInt num_pivot = 200;
  Highs highs;
  setStallOptions(highs);
  // No help from primal simplex
  highs.setOptionValue("dual_simplex_stall_limit", kHighsIInf);
  highs.setOptionValue("dual_simplex_stall_use_primal", false);
  REQUIRE(highs.passModel(stallLp(num_copy, num_pivot, 1)) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);

  // Without the row w >= -1e6, the LP is feasible with w = -5e8. The ray is
  // the same, but no proof
  HighsLp lp = stallLp(1, 0, 1);
  const HighsInt x = 0, w = 3, y = 4, row_w = 2;
  lp.row_lower_[row_w] = -kHighsInf;
  for (const bool use_primal : {false, true}) {
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    highs.setOptionValue("dual_simplex_stall_use_primal", use_primal);
    highs.run();
    REQUIRE(highs.getModelStatus() != HighsModelStatus::kInfeasible);
  }
  // Now y_k <= 998 needs x <= 0.998 although u - v >= 1, and w = -4e5 is enough
  lp.col_upper_[x] = 1;
  lp.col_upper_[y] = 998;
  lp.a_matrix_.value_[lp.a_matrix_.start_[w]] = -5e-9;
  for (const bool use_primal : {false, true}) {
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    highs.setOptionValue("dual_simplex_stall_use_primal", use_primal);
    highs.run();
    REQUIRE(highs.getModelStatus() != HighsModelStatus::kInfeasible);
  }
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

  // Another feasible LP with very large primal values
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/cleanup-large-solution.mps";
  for (const bool use_primal : {false, true}) {
    REQUIRE(highs.readModel(model) == HighsStatus::kOk);
    highs.setOptionValue("dual_simplex_stall_use_primal", use_primal);
    highs.run();
    REQUIRE(highs.getModelStatus() != HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("dual-simplex-stall", "[highs_lp_solver]") {
  // With 10 columns w, the coefficients of the ray for columns with an
  // infinite bound are too large for a proof, so the rows are rejected
  const HighsInt num_copy = 200;
  const HighsInt num_pivot = 200;
  Highs highs;
  setStallOptions(highs);
  REQUIRE(highs.passModel(stallLp(num_copy, num_pivot, 10)) ==
          HighsStatus::kOk);

  // Without primal simplex, the limit stops the solve after few of the
  // num_pivot basis changes that dual simplex would do
  highs.setOptionValue("dual_simplex_stall_limit", 500);
  highs.setOptionValue("dual_simplex_stall_use_primal", false);
  REQUIRE(highs.run() == HighsStatus::kWarning);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnknown);
  const HighsInt stall_iteration_count =
      highs.getInfo().simplex_iteration_count;
  highs.clearSolver();
  highs.setOptionValue("dual_simplex_stall_limit", kHighsIInf);
  REQUIRE(highs.run() == HighsStatus::kWarning);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kUnknown);
  REQUIRE(stall_iteration_count <
          highs.getInfo().simplex_iteration_count - num_pivot / 2);

  // Primal simplex gives the right status, whether the limit has been
  // reached, or all rows have been rejected
  highs.setOptionValue("dual_simplex_stall_use_primal", true);
  for (const HighsInt limit : {HighsInt{0}, HighsInt{500}, kHighsIInf}) {
    highs.clearSolver();
    highs.setOptionValue("dual_simplex_stall_limit", limit);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
  }
}

TEST_CASE("dual-simplex-stall-pami", "[highs_lp_solver]") {
  // Dual simplex with multiple iterations rejected basis changes for ever
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);
  highs.setOptionValue("solver", kSimplexString);
  highs.setOptionValue("simplex_strategy", kSimplexStrategyDualMulti);
  // Only so that a failure ends
  highs.setOptionValue("time_limit", 60.0);
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/klein1.mps";
  REQUIRE(highs.readModel(model) == HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kInfeasible);
}

TEST_CASE("dual-simplex-phase-1-unbounded", "[highs_lp_solver]") {
  // The only entry of the pivotal row in dual phase 1 is too small for the
  // ratio test, so phase 1 seems unbounded. The result used to be an error
  for (const double value : {1e-9, 9e-10, 5e-10, 2e-10}) {
    for (const HighsInt strategy :
         {kSimplexStrategyDualPlain, kSimplexStrategyDualTasks,
          kSimplexStrategyDualMulti}) {
      for (const bool use_primal : {true, false}) {
        HighsLp lp;
        lp.num_col_ = 1;
        lp.num_row_ = 1;
        lp.col_cost_ = {1};
        lp.col_lower_ = {-kHighsInf};
        lp.col_upper_ = {kHighsInf};
        lp.row_lower_ = {-1};
        lp.row_upper_ = {1};
        lp.a_matrix_.format_ = MatrixFormat::kColwise;
        lp.a_matrix_.start_ = {0, 1};
        lp.a_matrix_.index_ = {0};
        lp.a_matrix_.value_ = {value};
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("presolve", kHighsOffString);
        h.setOptionValue("small_matrix_value", 1e-12);
        h.setOptionValue("simplex_scale_strategy", 0);
        h.setOptionValue("simplex_strategy", strategy);
        h.setOptionValue("dual_simplex_stall_use_primal", use_primal);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        REQUIRE(h.run() != HighsStatus::kError);
        const HighsModelStatus status = h.getModelStatus();
        if (use_primal) {
          // The optimal value is -1 / value, that is unbounded with entries
          // below the pivot tolerance
          REQUIRE((status == HighsModelStatus::kOptimal ||
                   status == HighsModelStatus::kUnbounded));
        } else {
          REQUIRE(status == HighsModelStatus::kUnknown);
        }
      }
    }
  }
}

TEST_CASE("dual-simplex-reject-rows-bailout", "[highs_lp_solver]") {
  // min sum x_k  s.t.  x_0 >= -1, x_k - x_{k-1} >= -1, x >= 0. In the basis of
  // structurals all rows are infeasible, and the exact weight of row k is k +
  // 1, so with unit weights nearly all rows are rejected in the first
  // iteration. This must notice the time limit and the user interrupt
  const HighsInt num_row = 2000;
  HighsLp lp;
  lp.num_col_ = num_row;
  lp.num_row_ = num_row;
  lp.col_cost_.assign(num_row, 1);
  lp.col_lower_.assign(num_row, 0);
  lp.col_upper_.assign(num_row, kHighsInf);
  lp.row_lower_.assign(num_row, -1);
  lp.row_upper_.assign(num_row, kHighsInf);
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt k = 0; k < num_row; k++) {
    if (k > 0) {
      lp.a_matrix_.index_.push_back(k - 1);
      lp.a_matrix_.value_.push_back(-1);
    }
    lp.a_matrix_.index_.push_back(k);
    lp.a_matrix_.value_.push_back(1);
    lp.a_matrix_.start_.push_back(HighsInt(lp.a_matrix_.index_.size()));
  }
  HighsBasis basis;
  basis.valid = true;
  basis.col_status.assign(num_row, HighsBasisStatus::kBasic);
  basis.row_status.assign(num_row, HighsBasisStatus::kLower);
  struct Interrupt {
    HighsInt at;
    HighsInt calls;
  };
  auto callback = [](int callback_type, const std::string&,
                     const HighsCallbackOutput*, HighsCallbackInput* data_in,
                     void* user_callback_data) {
    if (callback_type != kCallbackSimplexInterrupt) return;
    Interrupt& interrupt = *static_cast<Interrupt*>(user_callback_data);
    if (++interrupt.calls >= interrupt.at) data_in->user_interrupt = true;
  };
  for (const HighsInt at : {HighsInt{1}, HighsInt{5}, kHighsIInf}) {
    Interrupt interrupt{at, 0};
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("solver", kSimplexString);
    // One weight reaches the limit, so all are one
    h.setOptionValue("dual_steepest_edge_initial_weights_max_work", 0.0);
    REQUIRE(h.passModel(lp) == HighsStatus::kOk);
    REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
    h.setCallback(callback, &interrupt);
    REQUIRE(h.startCallback(kCallbackSimplexInterrupt) == HighsStatus::kOk);
    h.run();
    if (at < kHighsIInf) {
      REQUIRE(h.getModelStatus() == HighsModelStatus::kInterrupt);
      REQUIRE(h.getInfo().simplex_iteration_count == 0);
      REQUIRE(interrupt.calls == at);
    } else {
      REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(h.getInfo().objective_function_value) < 1e-6);
    }
  }
}

TEST_CASE("issue-4016", "[highs_lp_solver]") {
  // PAMI chose a row again that had been made taboo, without an iteration, so
  // only a time limit ended the solve. dual_simplex_stall_limit hides this, so
  // it is off. The skipped updates are counted with their log message
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/klein1.mps";
  for (const bool use_primal : {false, true}) {
    HighsInt num_skip = 0;
    Highs h;
    h.setOptionValue("log_to_console", dev_run);
    h.setOptionValue("log_dev_level", kHighsLogDevLevelVerbose);
    h.setOptionValue("presolve", kHighsOffString);
    h.setOptionValue("solver", kSimplexString);
    h.setOptionValue("simplex_strategy", kSimplexStrategyDualMulti);
    h.setOptionValue("dual_simplex_stall_limit", kHighsIInf);
    h.setOptionValue("dual_simplex_stall_use_primal", use_primal);
    h.setCallback([&](int, const std::string& message,
                      const HighsCallbackOutput*, HighsCallbackInput*, void*) {
      if (message.find("PAMI skipping majorUpdate") == std::string::npos)
        return;
      if (++num_skip > 1000) throw std::runtime_error("PAMI loops");
    });
    h.startCallback(kCallbackLogging);
    REQUIRE(h.readModel(model) == HighsStatus::kOk);
    REQUIRE_NOTHROW(h.run());
    REQUIRE(num_skip < 100);
    // Without a proof for any row, the status is unknown
    if (use_primal)
      REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    else
      REQUIRE((h.getModelStatus() == HighsModelStatus::kInfeasible ||
               h.getModelStatus() == HighsModelStatus::kUnknown));
    h.resetThreadScheduler(true);
  }
}

TEST_CASE("issue-4017", "[highs_lp_solver]") {
  // The initial dual steepest edge weights take one BTRAN per row, and the time
  // limit was not checked meanwhile. Here it is reached just before the first
  // weight, so none should be computed
  //
  // min sum x_k  s.t.  x_0 >= 1, x_k - x_{k-1} >= 1, x >= 0
  const HighsInt num_row = 1000;
  Highs h;
  h.setOptionValue("log_to_console", dev_run);
  h.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("solver", kSimplexString);
  for (HighsInt k = 0; k < num_row; k++) {
    h.addVar(0, kHighsInf);
    h.changeColCost(k, 1);
    const HighsInt index[2] = {k, k - 1};
    const double value[2] = {1, -1};
    // The last row makes the last column negative in the starting basis
    h.addRow(k < num_row - 1 ? 1 : -2.0 * num_row, kHighsInf, k ? 2 : 1, index,
             value);
  }
  HighsBasis basis;
  basis.valid = true;
  basis.col_status.assign(num_row, HighsBasisStatus::kBasic);
  basis.row_status.assign(num_row, HighsBasisStatus::kLower);
  REQUIRE(h.setBasis(basis) == HighsStatus::kOk);
  const double time_limit = 1;
  h.setOptionValue("time_limit", time_limit);
  bool compute = false;
  bool stop = false;
  h.setCallback([&](int, const std::string& message, const HighsCallbackOutput*,
                    HighsCallbackInput*, void*) {
    if (message.find("so compute steepest edge weights") != std::string::npos) {
      compute = true;
      std::this_thread::sleep_for(std::chrono::duration<double>(time_limit));
    }
    if (message.find("Computed 0 of 1000 steepest edge weights before the time "
                     "limit") != std::string::npos)
      stop = true;
  });
  h.startCallback(kCallbackLogging);
  h.run();
  REQUIRE(h.getModelStatus() == HighsModelStatus::kTimeLimit);
  REQUIRE(compute);
  REQUIRE(stop);
  // Without the limit
  h.stopCallback(kCallbackLogging);
  h.setOptionValue("time_limit", kHighsInf);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
}

TEST_CASE("issue-4018", "[highs_lp_solver]") {
  // sum_j 5e-9 x_j - 1000 z >= 1,  0 <= x_j <= 1,  z >= 0
  //
  // All pivots in the only row are too small relative to it. They were removed
  // one by one, with a new ratio test for each
  const HighsInt num_small = 200;
  HighsLp lp;
  lp.num_col_ = num_small + 1;
  lp.num_row_ = 1;
  lp.a_matrix_.format_ = MatrixFormat::kColwise;
  lp.a_matrix_.start_ = {0};
  for (HighsInt j = 0; j <= num_small; j++) {
    const bool small = j < num_small;
    lp.col_cost_.push_back(small ? 1 + j : 0);
    lp.col_lower_.push_back(0);
    lp.col_upper_.push_back(small ? 1 : kHighsInf);
    lp.a_matrix_.index_.push_back(0);
    lp.a_matrix_.value_.push_back(small ? 5e-9 : -1000);
    lp.a_matrix_.start_.push_back(j + 1);
  }
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.row_lower_ = {1};
  lp.row_upper_ = {kHighsInf};

  // The simplex solver on its own, for the number of ratio tests repeated
  HighsOptions options;
  options.output_flag = dev_run;
  options.simplex_scale_strategy = kSimplexScaleStrategyOff;
  HighsBasis basis;
  HighsSolution solution;
  HighsInfo info;
  info.simplex_iteration_count = 0;
  HighsCallback callback(nullptr);
  HighsTimer timer;
  HighsProfiling profiling;
  highs::parallel::initialize_scheduler(1);
  profiling.initialize(timer, false);
  HEkk ekk;
  ekk.setPointers(&callback, &options, &timer);
  HighsLpSolverObject solver(lp, basis, solution, info, ekk, callback, options,
                             timer);
  solver.setProfiling(&profiling);
  REQUIRE(solveLpSimplex(solver) == HighsStatus::kOk);
  REQUIRE(solver.model_status_ == HighsModelStatus::kInfeasible);
  REQUIRE(ekk.analysis_.num_remove_pivot_from_pack > 0);
  REQUIRE(ekk.analysis_.num_remove_pivot_from_pack < 5);
  Highs::resetThreadScheduler(true);
}

// Three equality rows that are dependent but for a small difference delta in
// the bounds and coefficients of 1e-6. The proof of infeasibility multiplies
// each row by 1e6, so its gap is about 1e6 * delta, but every row and bound can
// be satisfied within delta / 3
static HighsLp nearlyDependentRowsLp(const double delta) {
  HighsLp lp;
  lp.num_col_ = 6;
  lp.num_row_ = 3;
  lp.col_cost_.assign(6, 1);
  lp.col_lower_.assign(6, 0);
  lp.col_upper_.assign(6, kHighsInf);
  lp.col_upper_[4] = 1;
  lp.row_lower_ = {1, 2, 3 + 1e-6 + delta};
  lp.row_upper_ = lp.row_lower_;
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 10};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
  lp.a_matrix_.value_ = {1, -1, 1, -1, 1, -1, 1, -1, 1e-6, -1e-6};
  return lp;
}

TEST_CASE("infeasible-needs-proof-within-tolerance", "[highs_lp_solver]") {
  for (const double delta : {1e-11, 1e-6}) {
    for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
      for (const HighsInt scale : {0, 2}) {
        for (const HighsInt strategy :
             {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
          CAPTURE(delta, presolve, scale, strategy);
          Highs h;
          h.setOptionValue("output_flag", dev_run);
          h.setOptionValue("solver", kSimplexString);
          h.setOptionValue("presolve", presolve);
          h.setOptionValue("simplex_scale_strategy", scale);
          h.setOptionValue("simplex_strategy", strategy);
          REQUIRE(h.passModel(nearlyDependentRowsLp(delta)) ==
                  HighsStatus::kOk);
          REQUIRE(h.run() != HighsStatus::kError);
          if (delta > 1e-7) {
            REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
          } else {
            REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
          }
          // A proof that fails doesn't lead to cycling
          REQUIRE(h.getInfo().simplex_iteration_count < 50);
        }
      }
    }
  }
}

TEST_CASE("infeasible-by-about-the-tolerance", "[highs_lp_solver]") {
  // x0 >= 1, x0 <= x1 <= ... <= x7 <= 1 - gap. With gap 9 * r * 1e-7, the least
  // possible violation of the rows is r times the tolerance. The proof doesn't
  // depend on the scaling of the first row
  const HighsInt num_col = 8;
  for (const double row_scale : {1.0, 1e4}) {
    for (const double ratio : {0.5, 0.9, 1.1, 2.0, 1000.0}) {
      for (const std::string& presolve : {kHighsOffString, kHighsOnString}) {
        for (const bool stall_use_primal : {false, true}) {
          CAPTURE(row_scale, ratio, presolve, stall_use_primal);
          HighsLp lp;
          lp.num_col_ = num_col;
          lp.num_row_ = num_col + 1;
          lp.col_cost_.assign(num_col, 1);
          lp.col_lower_.assign(num_col, 0);
          lp.col_upper_.assign(num_col, kHighsInf);
          lp.a_matrix_.format_ = MatrixFormat::kRowwise;
          lp.a_matrix_.start_ = {0, 1};
          lp.a_matrix_.index_ = {0};
          lp.a_matrix_.value_ = {row_scale};
          lp.row_lower_ = {row_scale};
          for (HighsInt i = 1; i < num_col; i++) {
            lp.a_matrix_.index_.insert(lp.a_matrix_.index_.end(), {i, i - 1});
            lp.a_matrix_.value_.insert(lp.a_matrix_.value_.end(), {1, -1});
            lp.a_matrix_.start_.push_back(2 * i + 1);
            lp.row_lower_.push_back(0);
          }
          lp.a_matrix_.index_.push_back(num_col - 1);
          lp.a_matrix_.value_.push_back(-1);
          lp.a_matrix_.start_.push_back(2 * num_col);
          lp.row_lower_.push_back(-1 +
                                  1e-7 * ratio * (num_col + 1 / row_scale));
          lp.row_upper_.assign(num_col + 1, kHighsInf);
          Highs h;
          h.setOptionValue("output_flag", dev_run);
          h.setOptionValue("solver", kSimplexString);
          h.setOptionValue("presolve", presolve);
          h.setOptionValue("dual_simplex_stall_use_primal", stall_use_primal);
          REQUIRE(h.passModel(lp) == HighsStatus::kOk);
          REQUIRE(h.run() != HighsStatus::kError);
          REQUIRE((h.getModelStatus() == HighsModelStatus::kInfeasible) ==
                  (ratio > 1));
          REQUIRE(h.getInfo().simplex_iteration_count < 200);
        }
      }
    }
  }
}

TEST_CASE("mip-node-without-infeasibility-proof", "[highs_lp_solver]") {
  // With the binary y = x6 at 1, the first three rows are dependent but for a
  // difference of delta / 2, so there is a solution within a sixth of the
  // feasibility tolerance. The node is the best, with objective -29 rather than
  // 3.5 for y = 0, so it must neither be pruned as infeasible nor get lost. The
  // last row, x0 >= 10y, and the options stop heuristics from finding it
  const double delta = 1e-7;
  HighsLp lp;
  lp.num_col_ = 7;
  lp.num_row_ = 4;
  lp.col_cost_ = {1, 1, 1, 1, 1, 1, -50};
  lp.col_lower_.assign(7, 0);
  lp.col_upper_.assign(7, kHighsInf);
  lp.col_upper_[4] = 1;
  lp.col_upper_[6] = 1;
  lp.integrality_.assign(7, HighsVarType::kContinuous);
  lp.integrality_[6] = HighsVarType::kInteger;
  lp.row_lower_ = {1, 2, 3 + delta / 2, 0};
  lp.row_upper_ = {1, 2, 3 + delta / 2, kHighsInf};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  lp.a_matrix_.start_ = {0, 2, 4, 11, 13};
  lp.a_matrix_.index_ = {0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 0, 6};
  lp.a_matrix_.value_ = {1,  -1,    1,      -1,     1, -1, 1,
                         -1, delta, -delta, -delta, 1, -10};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("presolve", kHighsOffString);
  h.setOptionValue("mip_heuristic_effort", 0.0);
  for (const std::string heuristic :
       {"feasibility_jump", "rins", "rens", "root_reduced_cost", "zi_round",
        "shifting"})
    REQUIRE(h.setOptionValue("mip_heuristic_run_" + heuristic, false) ==
            HighsStatus::kOk);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(std::abs(h.getInfo().objective_function_value + 29) < 1e-4);
}

TEST_CASE("infeasible-with-proof-to-rounding", "[highs_lp_solver]") {
  // The last equality is the sum of the first, scaled by 1e-4, and the second
  // but for 1e-6 * (z - w) and a right-hand side that is larger by 1e-6 * (1 +
  // gap), where z <= 1. The multipliers of the proof are 1e6, and 100 for the
  // scaled row, so the least violation is gap / (2e6 + 102). The product of the
  // multipliers and the matrix isn't exactly zero for the free direction of a
  // and b, but only due to rounding
  const double multiplier_sum = 2e6 + 102;
  for (const double ratio : {0.75, 1.5, 3.0, 15.0}) {
    HighsLp lp;
    lp.num_col_ = 7;
    lp.num_row_ = 4;
    lp.col_cost_ = {1, 9, 4, 9, 3, 8, 3};
    lp.col_lower_.assign(7, 0);
    lp.col_upper_.assign(7, kHighsInf);
    const double gap = ratio * 1e-7 * multiplier_sum;
    const double rhs = 47.25 - 115.5 + 1e-6 * (1 + gap);
    lp.row_lower_ = {472500, -115.5, rhs, -kHighsInf};
    lp.row_upper_ = {472500, -115.5, rhs, 1};
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.start_ = {0, 2, 5, 12, 13};
    lp.a_matrix_.index_ = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 5};
    lp.a_matrix_.value_ = {473000, -10000,  -50.6, -0.0189, -1,    47.3, -1,
                           -50.6,  -0.0189, -1,    1e-6,    -1e-6, 1};
    for (const std::string solver : {kSimplexString, kIpxString}) {
      for (const std::string presolve : {kHighsOffString, kHighsOnString}) {
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("solver", solver);
        h.setOptionValue("presolve", presolve);
        REQUIRE(h.passModel(lp) == HighsStatus::kOk);
        h.run();
        INFO("ratio " << ratio << " solver " << solver << " presolve "
                      << presolve);
        if (ratio < 1) {
          REQUIRE(h.getModelStatus() != HighsModelStatus::kInfeasible);
          continue;
        }
        REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
        // The ray is available, and shows the gap
        bool has_ray = false;
        std::vector<double> ray(lp.num_row_);
        REQUIRE(h.getDualRay(has_ray, ray.data()) == HighsStatus::kOk);
        REQUIRE(has_ray);
        REQUIRE(ray[2] != 0);
        REQUIRE(std::abs(ray[0] / ray[2] + 1e-4) < 1e-12);
        REQUIRE(std::abs(ray[1] / ray[2] + 1) < 1e-9);
        REQUIRE(std::abs(ray[3] / ray[2] + 1e-6) < 1e-12);
      }
    }
  }
}

TEST_CASE("simplex-continues-after-singular-basis", "[highs_lp_solver]") {
  // Ill-conditioned LP: simplex reaches bases that are singular after a single
  // basis change from the last nonsingular basis. That ended the solve with an
  // error, and "Not Set" or "Solve error" as model status. Other bad bases give
  // excessive dual (seed 308 and 616) or primal (seed 1) values. With seed 194,
  // dual simplex alternated between two nonsingular bases for ever
  Highs reader;
  reader.setOptionValue("output_flag", dev_run);
  reader.setOptionValue("small_matrix_value", 1e-12);
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/crossover-failure.lp";
  REQUIRE(reader.readModel(model_file) != HighsStatus::kError);
  HighsLp lp = reader.getLp();
  lp.integrality_.clear();
  HighsInt num_optimal = 0;
  for (const unsigned seed : {0, 1, 2, 3, 45, 194, 308, 616}) {
    const HighsLp perturbed_lp = perturbedLp(lp, seed, 1e-9);
    for (const HighsInt strategy :
         {kSimplexStrategyDual, kSimplexStrategyPrimal}) {
      for (const std::string presolve : {kHighsOffString, kHighsOnString}) {
        CAPTURE(seed, strategy, presolve);
        Highs h;
        h.setOptionValue("output_flag", dev_run);
        h.setOptionValue("small_matrix_value", 1e-12);
        h.setOptionValue("solver", kSimplexString);
        h.setOptionValue("simplex_strategy", strategy);
        h.setOptionValue("presolve", presolve);
        h.setOptionValue("simplex_iteration_limit", 100000);
        REQUIRE(h.passModel(perturbed_lp) == HighsStatus::kOk);
        REQUIRE(h.run() != HighsStatus::kError);
        const HighsModelStatus status = h.getModelStatus();
        REQUIRE((status == HighsModelStatus::kOptimal ||
                 status == HighsModelStatus::kInfeasible ||
                 status == HighsModelStatus::kUnknown));
        REQUIRE(h.getInfo().valid);
        REQUIRE(h.getInfo().simplex_iteration_count > 0);
        if (status == HighsModelStatus::kOptimal) {
          // All of these solves have gone on after a failure, so optimality
          // is only claimed within the tolerances. With seed 0 and presolve,
          // the objective of a point with violations of 5e-7 is 3290, not 2411
          REQUIRE(h.getInfo().num_primal_infeasibilities == 0);
          REQUIRE(h.getInfo().num_dual_infeasibilities == 0);
          num_optimal++;
        }
      }
    }
  }
  REQUIRE(num_optimal > 0);
  reader.resetThreadScheduler(true);
}

TEST_CASE("simplex-restart-after-singular-basis", "[highs_lp_solver]") {
  // Primal simplex finds a singular basis when it starts from the basis of the
  // stalled solve. It must not go on from there, since from a logical basis it
  // solves the LP
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  h.setOptionValue("small_matrix_value", 1e-12);
  REQUIRE(h.readModel(std::string(HIGHS_DIR) +
                      "/check/instances/crossover-failure.lp") !=
          HighsStatus::kError);
  HighsLp lp = h.getLp();
  lp.integrality_.clear();
  h.setOptionValue("solver", kSimplexString);
  h.setOptionValue("simplex_strategy", kSimplexStrategyPrimal);
  h.setOptionValue("presolve", kHighsOffString);
  REQUIRE(h.passModel(perturbedLp(lp, 9, 1e-9)) == HighsStatus::kOk);
  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kOptimal);
  REQUIRE(h.getInfo().num_primal_infeasibilities == 0);
  REQUIRE(h.getInfo().num_dual_infeasibilities == 0);

  // These LPs aren't solved. The point returned must be the least infeasible
  // one that was found, and not one with a primal infeasibility of 0.1 that is
  // dual feasible
  for (const unsigned seed : {4, 67, 110}) {
    CAPTURE(seed);
    REQUIRE(h.passModel(perturbedLp(lp, seed, 1e-9)) == HighsStatus::kOk);
    REQUIRE(h.run() != HighsStatus::kError);
    REQUIRE(h.getInfo().max_primal_infeasibility < 1e-5);
  }
  h.resetThreadScheduler(true);
}

TEST_CASE("confirm-presolve-infeasible-without-costs", "[highs_lp_solver]") {
  // Simplex on the reduced LP finds these LPs infeasible, and this is confirmed
  // on the original LP without its costs: the simplex iterations are those of
  // dual simplex for the LP without costs, and not those with costs
  auto iterations = [](Highs& h) {
    REQUIRE(h.run() == HighsStatus::kOk);
    REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);
    return h.getInfo().simplex_iteration_count;
  };
  for (const std::string model : {"refinery", "vol1"}) {
    CAPTURE(model);
    Highs h;
    h.setOptionValue("output_flag", dev_run);
    h.setOptionValue("solver", kSimplexString);
    h.setOptionValue("simplex_strategy", kSimplexStrategyDual);
    REQUIRE(h.readModel(std::string(HIGHS_DIR) + "/check/instances/" + model +
                        ".mps") == HighsStatus::kOk);
    const HighsLp lp = h.getLp();
    const HighsInt confirmed = iterations(h);
    // The costs are restored
    REQUIRE(h.getLp().col_cost_ == lp.col_cost_);

    h.clearSolver();
    h.setOptionValue("confirm_presolve_infeasible", false);
    const HighsInt reduced = iterations(h);

    h.clearSolver();
    h.setOptionValue("presolve", kHighsOffString);
    const HighsInt with_costs = iterations(h);

    h.clearSolver();
    const std::vector<double> zero_cost(lp.num_col_, 0);
    h.changeColsCost(0, lp.num_col_ - 1, zero_cost.data());
    const HighsInt without_costs = iterations(h);

    REQUIRE(without_costs != with_costs);
    REQUIRE(confirmed - reduced == without_costs);
    h.resetThreadScheduler(true);
  }
}
