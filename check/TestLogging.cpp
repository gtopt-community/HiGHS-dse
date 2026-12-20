#include <cstdio>
#include <fstream>
#include <sstream>

#include "HCheckConfig.h"
#include "Highs.h"
#include "catch.hpp"

const bool dev_run = false;

TEST_CASE("logging", "[highs_logging]") {
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string log_file = test_name + ".log";
  std::string model;
  std::string model_file;
  HighsStatus return_status;

  model = "avgas";
  model_file = std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";

  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  // By default, initial output is just to to console
  return_status = highs.readModel(model_file);
  REQUIRE(return_status == HighsStatus::kOk);

  // Setting log_file to a non-empty string opens the file
  highs.setOptionValue(kLogFileString, log_file);

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  // Setting log_file to an empty string closes the file and prevents
  // further logging to file
  highs.setOptionValue(kLogFileString, "");

  // Setting log_to_console false suppresses logging to console
  highs.setOptionValue("log_to_console", false);
  // Writing out the the info should puroduce no output to console or file
  highs.run();

  // Setting log_to_console true restores logging to console
  highs.setOptionValue("log_to_console", true);
  if (dev_run) printf("After setting log_to_console = true\n");
  // Writing out the the info should puroduce output to console
  highs.run();

  if (!dev_run) std::remove(log_file.c_str());

  highs.resetThreadScheduler(true);
}

TEST_CASE("no-logging", "[highs_logging]") {
  std::string model;
  std::string model_file;
  std::string log_file;
  HighsStatus return_status;

  model = "adlittle";
  model_file = std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";

  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  return_status = highs.readModel(model_file);
  REQUIRE(return_status == HighsStatus::kOk);

  return_status = highs.run();
  REQUIRE(return_status == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("log-options-and-hipo-engine", "[highs_logging]") {
  // The log says which options differ from the defaults, and which HiPO
  // engine runs
  const std::string test_name = Catch::getResultCapture().getCurrentTestName();
  const std::string log_file = test_name + ".log";
  auto runAndReadLog = [&](Highs& highs) {
    std::remove(log_file.c_str());
    highs.setOptionValue(kLogFileString, log_file);
    highs.clearSolver();
    REQUIRE(highs.run() == HighsStatus::kOk);
    highs.setOptionValue(kLogFileString, "");
    std::ifstream file(log_file);
    std::stringstream log;
    log << file.rdbuf();
    std::remove(log_file.c_str());
    return log.str();
  };
  auto contains = [](const std::string& log, const std::string& text) {
    return log.find(text) != std::string::npos;
  };

  Highs highs;
  highs.setOptionValue("log_to_console", dev_run);
  REQUIRE(highs.readModel(std::string(HIGHS_DIR) +
                          "/check/instances/adlittle.mps") == HighsStatus::kOk);
  REQUIRE(!contains(runAndReadLog(highs), "Non-default options"));
  // Passing the options on doesn't make any of them non-default
  highs.passOptions(highs.getOptions());
  REQUIRE(!contains(runAndReadLog(highs), "Non-default options"));

  highs.setOptionValue("simplex_iteration_limit", 5000);
  highs.setOptionValue("presolve", kHighsOffString);
  REQUIRE(contains(runAndReadLog(highs),
                   "Non-default options: presolve = off, "
                   "simplex_iteration_limit = 5000\n"));

#ifdef HIPO
  highs.setOptionValue("solver", kHipoString);
  for (const std::string& engine : {kHipoEngineV1, kHipoEngineAdaptive}) {
    highs.setOptionValue("hipo_engine", engine);
    const std::string log = runAndReadLog(highs);
    REQUIRE(contains(log, "Running HiPO\nEngine:"));
    REQUIRE(contains(log, " " + engine + "\n"));
    REQUIRE(contains(log, "solver = hipo"));
    // v1 is the default, so it's only in the header of HiPO
    REQUIRE(contains(log, "hipo_engine = adaptive") ==
            (engine == kHipoEngineAdaptive));
  }
#endif

  highs.resetThreadScheduler(true);
}
