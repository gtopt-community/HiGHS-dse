// The gtlu basis factorisation (simplex_factor_backend = "gtlu"), built
// with HIGHS_GTLU_FACTOR=ON: same status and objective as HFactor.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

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

#ifndef _WIN32
namespace {

// The counters of the "nla_stats backend=gtlu" lines that the simplex NLAs
// print on stderr when they are destroyed with HIGHS_NLA_STATS set, summed
// over the lines: a simplex solve of the model with the gtlu factor and the
// options that set_options sets
std::map<std::string, long long> gtluNlaStats(
    const std::string& model, const std::function<void(Highs&)>& set_options,
    HighsModelStatus& status, double& objective) {
  const std::string file =
      "gtlu_nla_stats_" + std::to_string(static_cast<long>(getpid())) + ".txt";
  REQUIRE(setenv("HIGHS_NLA_STATS", "1", 1) == 0);
  fflush(stderr);
  const int saved_stderr = dup(2);
  REQUIRE(saved_stderr >= 0);
  const int fd = open(file.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  REQUIRE(fd >= 0);
  REQUIRE(dup2(fd, 2) == 2);
  close(fd);
  {
    Highs highs;
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", "simplex");
    highs.setOptionValue("presolve", "off");
    highs.setOptionValue("simplex_factor_backend", "gtlu");
    set_options(highs);
    if (highs.readModel(model) != HighsStatus::kError) highs.run();
    status = highs.getModelStatus();
    objective = highs.getInfo().objective_function_value;
    highs.resetThreadScheduler(true);
  }
  fflush(stderr);
  dup2(saved_stderr, 2);
  close(saved_stderr);
  unsetenv("HIGHS_NLA_STATS");

  std::map<std::string, long long> stats;
  std::ifstream in(file);
  std::string line;
  HighsInt num_line = 0;
  while (std::getline(in, line)) {
    if (line.rfind("nla_stats backend=gtlu ", 0) != 0) continue;
    num_line++;
    const size_t bar = line.find('|');
    std::istringstream tokens(line.substr(0, bar));
    std::string token;
    while (tokens >> token) {
      const size_t eq = token.find('=');
      if (eq == std::string::npos || token.substr(0, eq) == "backend") continue;
      stats[token.substr(0, eq)] += std::stoll(token.substr(eq + 1));
    }
    // then gtlu's own statistics, "gtlu: name value ...", as gtlu_name
    if (bar == std::string::npos) continue;
    std::istringstream gtlu_tokens(line.substr(bar + 1));
    std::string name, value;
    gtlu_tokens >> name;  // "gtlu:"
    while (gtlu_tokens >> name >> value) {
      if (value.find_first_not_of("0123456789") != std::string::npos)
        continue;
      stats["gtlu_" + name] += std::stoll(value);
    }
  }
  in.close();
  std::remove(file.c_str());
  REQUIRE(num_line > 0);
  return stats;
}

}  // namespace

TEST_CASE("gtlu-factor-options-reach-factor", "[highs_gtlu_factor]") {
  // Each simplex_gtlu_* option shows in the gtlu counters, with the same
  // optimum as HFactor
  const std::string model =
      std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
  HighsModelStatus status_hfactor;
  double objective_hfactor;
  {
    Highs highs;
    solveWith(highs, "hfactor", model, status_hfactor, objective_hfactor);
    REQUIRE(status_hfactor == HighsModelStatus::kOptimal);
    highs.resetThreadScheduler(true);
  }
  auto stats = [&](const std::function<void(Highs&)>& set_options) {
    HighsModelStatus status;
    double objective;
    const auto result = gtluNlaStats(model, set_options, status, objective);
    REQUIRE(status == HighsModelStatus::kOptimal);
    REQUIRE(std::fabs(objective - objective_hfactor) <=
            1e-8 * (1 + std::fabs(objective_hfactor)));
    return result;
  };
  auto count = [](const std::map<std::string, long long>& s,
                  const std::string& name) {
    const auto it = s.find(name);
    REQUIRE(it != s.end());
    return it->second;
  };

  SECTION("simplex_gtlu_hot_refactor") {
    const auto off = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_hot_refactor", false) ==
              HighsStatus::kOk);
    });
    const auto on = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_hot_refactor", true) ==
              HighsStatus::kOk);
    });
    REQUIRE(count(off, "g_hot_refactors") == 0);
    REQUIRE(count(on, "g_hot_refactors") > 0);
  }
  SECTION("simplex_gtlu_save_row") {
    const auto off = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_save_row", false) ==
              HighsStatus::kOk);
    });
    const auto on = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_save_row", true) ==
              HighsStatus::kOk);
    });
    REQUIRE(count(off, "g_saved_rows") == 0);
    REQUIRE(count(on, "g_saved_rows") > 0);
  }
  SECTION("simplex_gtlu_update_limit") {
    const auto loose = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_update_limit", 1000) ==
              HighsStatus::kOk);
    });
    const auto tight = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_update_limit", 5) ==
              HighsStatus::kOk);
    });
    REQUIRE(count(tight, "hint_update_limit") > 0);
    REQUIRE(count(tight, "inverts") > count(loose, "inverts"));
  }
  SECTION("simplex_gtlu_roundoff_drop") {
    // the relative floor c * eps * max |x| below which solve results are
    // dropped: a larger c leaves fewer entries in the FTRAN/BTRAN results
    const auto keep = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_roundoff_drop", 0.0) ==
              HighsStatus::kOk);
    });
    const auto drop = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_roundoff_drop", 1e4) ==
              HighsStatus::kOk);
    });
    REQUIRE(count(drop, "ftran_nnz") + count(drop, "btran_nnz") !=
            count(keep, "ftran_nnz") + count(keep, "btran_nnz"));
  }
  SECTION("simplex_gtlu_density_hint") {
    // HEkk's running densities choose between the hyper-sparse and the
    // dense stages of gtlu's solves, instead of gtlu's own prediction
    const auto off = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_density_hint", false) ==
              HighsStatus::kOk);
    });
    const auto on = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_density_hint", true) ==
              HighsStatus::kOk);
    });
    REQUIRE(count(off, "gtlu_hyper_stages") + count(off, "gtlu_dense_stages") >
            0);
    REQUIRE((count(on, "gtlu_hyper_stages") !=
                 count(off, "gtlu_hyper_stages") ||
             count(on, "gtlu_dense_stages") !=
                 count(off, "gtlu_dense_stages")));
  }
  SECTION("simplex_gtlu_clock_weight") {
    const auto off = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_clock_weight", 0.0) ==
              HighsStatus::kOk);
    });
    const auto on = stats([](Highs& h) {
      REQUIRE(h.setOptionValue("simplex_gtlu_clock_weight", 1e-3) ==
              HighsStatus::kOk);
    });
    REQUIRE(count(off, "hint_synthetic_clock") == 0);
    REQUIRE(count(on, "hint_synthetic_clock") > 0);
  }
}
#endif

