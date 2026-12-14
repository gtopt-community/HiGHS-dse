// The gtlu basis factorisation (simplex_factor_backend = "gtlu"), built
// with HIGHS_GTLU_FACTOR=ON: same status and objective as HFactor.
#include <cmath>
#include <string>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"

const bool dev_run = false;

namespace {

void solveWith(Highs& highs, const std::string& backend,
               const std::string& model, HighsModelStatus& status,
               double& objective) {
  highs.clear();
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("solver", "simplex");
  highs.setOptionValue("presolve", "off");
  REQUIRE(highs.setOptionValue("simplex_factor_backend", backend) ==
          HighsStatus::kOk);
  REQUIRE(highs.readModel(model) != HighsStatus::kError);
  REQUIRE(highs.run() == HighsStatus::kOk);
  status = highs.getModelStatus();
  objective = highs.getInfo().objective_function_value;
}

}  // namespace

TEST_CASE("gtlu-factor-netlib", "[highs_gtlu_factor]") {
  // Small and numerically harder Netlib instances of check/instances
  for (const std::string name : {"adlittle", "afiro", "25fv47", "greenbea",
                                 "perold", "80bau3b", "etamacro", "stair"}) {
    const std::string model =
        std::string(HIGHS_DIR) + "/check/instances/" + name + ".mps";
    Highs highs;
    HighsModelStatus status_hfactor, status_gtlu;
    double objective_hfactor, objective_gtlu;
    solveWith(highs, "hfactor", model, status_hfactor, objective_hfactor);
    solveWith(highs, "gtlu", model, status_gtlu, objective_gtlu);
    if (dev_run)
      printf("%-10s hfactor %.10g gtlu %.10g\n", name.c_str(),
             objective_hfactor, objective_gtlu);
    REQUIRE(status_hfactor == HighsModelStatus::kOptimal);
    REQUIRE(status_gtlu == status_hfactor);
    REQUIRE(std::fabs(objective_gtlu - objective_hfactor) <=
            1e-9 * std::max(1.0, std::fabs(objective_hfactor)));
  }
}

TEST_CASE("gtlu-factor-singular-basis", "[highs_gtlu_factor]") {
  // Two parallel columns made basic: INVERT finds a rank deficiency,
  // the logical of the unpivoted row replaces one, and the solve goes on
  HighsLp lp;
  lp.num_col_ = 3;
  lp.num_row_ = 2;
  lp.col_cost_ = {1, 1, 3};
  lp.col_lower_ = {0, 0, 0};
  lp.col_upper_ = {10, 10, 10};
  lp.row_lower_ = {1, 1};
  lp.row_upper_ = {4, 4};
  lp.a_matrix_.start_ = {0, 2, 4, 6};
  lp.a_matrix_.index_ = {0, 1, 0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 2, 2, 4, 1, 1};
  double objective[2];
  for (int k = 0; k < 2; k++) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", "off");
    highs.setOptionValue("solver", "simplex");
    highs.setOptionValue("simplex_factor_backend", k == 0 ? "hfactor" : "gtlu");
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    HighsBasis basis;
    basis.col_status = {HighsBasisStatus::kBasic, HighsBasisStatus::kBasic,
                        HighsBasisStatus::kLower};
    basis.row_status = {HighsBasisStatus::kLower, HighsBasisStatus::kLower};
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    objective[k] = highs.getInfo().objective_function_value;
  }
  REQUIRE(std::fabs(objective[1] - objective[0]) <= 1e-9);
}

TEST_CASE("gtlu-factor-modify-resolve", "[highs_gtlu_factor]") {
  // Warm start after a bound change and after adding a row, as in MIP
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  double objective[2];
  for (int k = 0; k < 2; k++) {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("presolve", "off");
    highs.setOptionValue("simplex_factor_backend", k == 0 ? "hfactor" : "gtlu");
    REQUIRE(highs.readModel(model) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(
        highs.changeColBounds(0, 0, 0.5 * highs.getSolution().col_value[0]) ==
        HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    const HighsInt num_col = highs.getNumCol();
    std::vector<HighsInt> index = {0, num_col - 1};
    std::vector<double> value = {1, 1};
    REQUIRE(highs.addRow(-kHighsInf, 1e3, 2, index.data(), value.data()) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    objective[k] = highs.getInfo().objective_function_value;
  }
  REQUIRE(std::fabs(objective[1] - objective[0]) <=
          1e-9 * std::max(1.0, std::fabs(objective[0])));
}
