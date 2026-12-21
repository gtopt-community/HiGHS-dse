#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <thread>

#include "Avgas.h"
#include "HCheckConfig.h"
#include "Highs.h"
#include "SpecialLps.h"
#include "catch.hpp"
#include "lp_data/HighsLpUtils.h"
#include "util/HighsRandom.h"
#include "util/HighsTimer.h"
#include "util/HighsUtils.h"

const bool dev_run = false;
// const double inf = kHighsInf;
const double double_equal_tolerance = 1e-5;
void HighsStatusReport(const HighsLogOptions& log_options, std::string message,
                       HighsStatus status);

void callRun(Highs& highs, const HighsLogOptions& log_options,
             std::string message, const HighsStatus require_return_status);

bool areLpColEqual(const HighsInt num_col0, const double* colCost0,
                   const double* colLower0, const double* colUpper0,
                   const HighsInt num_nz0, const HighsInt* Astart0,
                   const HighsInt* Aindex0, const double* Avalue0,
                   const HighsInt num_col1, const double* colCost1,
                   const double* colLower1, const double* colUpper1,
                   const HighsInt num_nz1, const HighsInt* Astart1,
                   const HighsInt* Aindex1, const double* Avalue1,
                   const double infinite_bound);

bool areLpRowEqual(const HighsInt num_row0, const double* rowLower0,
                   const double* rowUpper0, const HighsInt num_nz0,
                   const HighsInt* ARstart0, const HighsInt* ARindex0,
                   const double* ARvalue0, const HighsInt num_row1,
                   const double* rowLower1, const double* rowUpper1,
                   const HighsInt num_nz1, const HighsInt* ARstart1,
                   const HighsInt* ARindex1, const double* ARvalue1,
                   const double infinite_bound);

bool areLpEqual(const HighsLp lp0, const HighsLp lp1,
                const double infinite_bound);

bool equalSparseVectors(const HighsInt dim, const HighsInt num_nz0,
                        const HighsInt* index0, const double* value0,
                        const HighsInt num_nz1, const HighsInt* index1,
                        const double* value1);

void testDeleteKeep(const HighsIndexCollection& index_collection);

bool testAllDeleteKeep(HighsInt num_row);

void messageReportLp(const char* message, const HighsLp& lp);

void messageReportMatrix(const char* message, const HighsInt num_col,
                         const HighsInt num_nz, const HighsInt* start,
                         const HighsInt* index, const double* value);

TEST_CASE("LP-717-od", "[highs_test_lp_modification]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  REQUIRE(highs.addCol(0.0, -inf, inf, 0, nullptr, nullptr) ==
          HighsStatus::kOk);
  std::vector<HighsInt> index = {0};
  std::vector<double> value = {1.0};
  REQUIRE(highs.addRow(2.0, inf, 1, index.data(), value.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.addCol(0.0, -inf, inf, 0, nullptr, nullptr) ==
          HighsStatus::kOk);
  REQUIRE(highs.run() == HighsStatus::kOk);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-717-full0", "[highs_test_lp_modification]") {
  // Add columns to an LP with a small matrix held row-wise so that
  // the orientation is flipped
  HighsInt row_block_num_col = 2;
  HighsInt row_block_num_row = 3;
  HighsInt col_block_num_col = 3;

  HighsLp lp;
  lp.num_col_ = row_block_num_col + col_block_num_col;
  lp.num_row_ = row_block_num_row;
  lp.col_cost_ = {-2, -1, -2, -3, -3};
  lp.col_lower_ = {0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1};
  lp.row_lower_ = {-inf, -inf, -inf};
  lp.row_upper_ = {-2, 2, 1};
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 3, 8, 10};
  lp.a_matrix_.index_ = {0, 2, 4, 0, 1, 2, 3, 4, 1, 3};
  lp.a_matrix_.value_ = {1, -1, -3, 1, 1, 1, -2, 3, 1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsLp& highs_lp = highs.getLp();
  highs.passModel(lp);
  highs.run();
  if (dev_run) highs.writeSolution("", 1);
  HighsInfo info0 = highs.getInfo();
  HighsSolution solution0 = highs.getSolution();
  highs.clear();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  std::vector<double> row_block_col_cost;
  std::vector<double> row_block_col_lower;
  std::vector<double> row_block_col_upper;
  std::vector<double> row_block_row_lower;
  std::vector<double> row_block_row_upper;

  std::vector<double> col_block_col_cost;
  std::vector<double> col_block_col_lower;
  std::vector<double> col_block_col_upper;
  std::vector<double> col_block_row_lower;
  std::vector<double> col_block_row_upper;

  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    if (iCol < row_block_num_col) {
      row_block_col_cost.push_back(lp.col_cost_[iCol]);
      row_block_col_lower.push_back(lp.col_lower_[iCol]);
      row_block_col_upper.push_back(lp.col_upper_[iCol]);
    } else {
      col_block_col_cost.push_back(lp.col_cost_[iCol]);
      col_block_col_lower.push_back(lp.col_lower_[iCol]);
      col_block_col_upper.push_back(lp.col_upper_[iCol]);
    }
  }
  row_block_row_lower = lp.row_lower_;
  row_block_row_upper = lp.row_upper_;

  HighsInt row_block_num_nz;
  std::vector<HighsInt> row_block_start;
  std::vector<HighsInt> row_block_index;
  std::vector<double> row_block_value;

  for (HighsInt iRow = 0; iRow < row_block_num_row; iRow++) {
    row_block_start.push_back(row_block_index.size());
    for (HighsInt iEl = lp.a_matrix_.start_[iRow];
         iEl < lp.a_matrix_.start_[iRow + 1]; iEl++) {
      HighsInt iCol = lp.a_matrix_.index_[iEl];
      if (iCol < row_block_num_col) {
        row_block_index.push_back(iCol);
        row_block_value.push_back(lp.a_matrix_.value_[iEl]);
      }
    }
  }
  row_block_num_nz = row_block_index.size();

  REQUIRE(highs.addCols(row_block_num_col, row_block_col_cost.data(),
                        row_block_col_lower.data(), row_block_col_upper.data(),
                        0, nullptr, nullptr, nullptr) == HighsStatus::kOk);

  REQUIRE(highs.addRows(row_block_num_row, row_block_row_lower.data(),
                        row_block_row_upper.data(), row_block_num_nz,
                        row_block_start.data(), row_block_index.data(),
                        row_block_value.data()) == HighsStatus::kOk);

  if (dev_run)
    printf("After adding a row-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  // Column block
  HighsInt col_block_num_nz = 6;
  std::vector<HighsInt> col_block_start = {0, 2, 4};
  std::vector<HighsInt> col_block_index = {0, 1, 1, 2, 0, 1};
  std::vector<double> col_block_value = {-1, 1, -2, 2, -3, 3};
  REQUIRE(highs.addCols(col_block_num_col, col_block_col_cost.data(),
                        col_block_col_lower.data(), col_block_col_upper.data(),
                        col_block_num_nz, col_block_start.data(),
                        col_block_index.data(),
                        col_block_value.data()) == HighsStatus::kOk);
  if (dev_run)
    printf("After adding a column-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  highs.run();
  if (dev_run) highs.writeSolution("", 1);
  if (dev_run)
    printf("After run() LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-717-full1", "[highs_test_lp_modification]") {
  // Add columns to an LP with a larger matrix held row-wise so that
  // the orientation is not flipped
  HighsInt row_block_num_col = 5;
  HighsInt row_block_num_row = 3;
  HighsInt col_block_num_col = 3;

  HighsLp lp;
  lp.num_col_ = row_block_num_col + col_block_num_col;
  lp.num_row_ = row_block_num_row;
  lp.col_cost_ = {-1, -1, -1, -1, -2, -2, -3, -3};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 1, 1};
  lp.row_lower_ = {-inf, -inf, -inf};
  lp.row_upper_ = {-5, 5, 1};
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 5, 13, 16};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 7, 0, 1, 2, 3, 4, 5, 6, 7, 1, 3, 6};
  lp.a_matrix_.value_ = {1, -1, 1, -1, -3, 1, 1, 1, 1, 1, 1, -2, 3, 1, -1, 2};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsLp& highs_lp = highs.getLp();
  highs.passModel(lp);
  highs.run();
  if (dev_run) highs.writeSolution("", 1);
  HighsInfo info0 = highs.getInfo();
  HighsSolution solution0 = highs.getSolution();
  highs.clear();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  std::vector<double> row_block_col_cost;
  std::vector<double> row_block_col_lower;
  std::vector<double> row_block_col_upper;
  std::vector<double> row_block_row_lower;
  std::vector<double> row_block_row_upper;

  std::vector<double> col_block_col_cost;
  std::vector<double> col_block_col_lower;
  std::vector<double> col_block_col_upper;
  std::vector<double> col_block_row_lower;
  std::vector<double> col_block_row_upper;

  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    if (iCol < row_block_num_col) {
      row_block_col_cost.push_back(lp.col_cost_[iCol]);
      row_block_col_lower.push_back(lp.col_lower_[iCol]);
      row_block_col_upper.push_back(lp.col_upper_[iCol]);
    } else {
      col_block_col_cost.push_back(lp.col_cost_[iCol]);
      col_block_col_lower.push_back(lp.col_lower_[iCol]);
      col_block_col_upper.push_back(lp.col_upper_[iCol]);
    }
  }
  row_block_row_lower = lp.row_lower_;
  row_block_row_upper = lp.row_upper_;

  HighsInt row_block_num_nz;
  std::vector<HighsInt> row_block_start;
  std::vector<HighsInt> row_block_index;
  std::vector<double> row_block_value;

  for (HighsInt iRow = 0; iRow < row_block_num_row; iRow++) {
    row_block_start.push_back(row_block_index.size());
    for (HighsInt iEl = lp.a_matrix_.start_[iRow];
         iEl < lp.a_matrix_.start_[iRow + 1]; iEl++) {
      HighsInt iCol = lp.a_matrix_.index_[iEl];
      if (iCol < row_block_num_col) {
        row_block_index.push_back(iCol);
        row_block_value.push_back(lp.a_matrix_.value_[iEl]);
      }
    }
  }
  row_block_num_nz = row_block_index.size();

  REQUIRE(highs.addCols(row_block_num_col, row_block_col_cost.data(),
                        row_block_col_lower.data(), row_block_col_upper.data(),
                        0, nullptr, nullptr, nullptr) == HighsStatus::kOk);

  REQUIRE(highs.addRows(row_block_num_row, row_block_row_lower.data(),
                        row_block_row_upper.data(), row_block_num_nz,
                        row_block_start.data(), row_block_index.data(),
                        row_block_value.data()) == HighsStatus::kOk);

  if (dev_run)
    printf("After adding a row-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  // Column block
  HighsInt col_block_num_nz = 6;
  std::vector<HighsInt> col_block_start = {0, 2, 4};
  std::vector<HighsInt> col_block_index = {0, 1, 1, 2, 0, 1};
  std::vector<double> col_block_value = {-1, 1, -2, 2, -3, 3};
  REQUIRE(highs.addCols(col_block_num_col, col_block_col_cost.data(),
                        col_block_col_lower.data(), col_block_col_upper.data(),
                        col_block_num_nz, col_block_start.data(),
                        col_block_index.data(),
                        col_block_value.data()) == HighsStatus::kOk);
  if (dev_run)
    printf("After adding a column-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  const bool equal_lp = lp == highs_lp;
  REQUIRE(equal_lp);
  highs.run();
  if (dev_run) highs.writeSolution("", 1);
  if (dev_run)
    printf("After run() LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-717-full2", "[highs_test_lp_modification]") {
  // Add columns and then rows to an LP with a larger matrix held
  // row-wise so that the orientation is not flipped
  HighsInt row_block_num_col = 5;
  HighsInt row_block_num_row = 3;
  HighsInt col_block_num_col = 3;

  HighsLp lp;
  lp.num_col_ = row_block_num_col + col_block_num_col;
  lp.num_row_ = 2 * row_block_num_row;
  lp.col_cost_ = {-1, -1, -1, -1, -2, -2, -3, -3};
  lp.col_lower_ = {0, 0, 0, 0, 0, 0, 0, 0};
  lp.col_upper_ = {1, 1, 1, 1, 1, 1, 1, 1};
  lp.row_lower_ = {-inf, -inf, -inf};
  lp.row_upper_ = {-1, 6, 2};
  for (HighsInt iRow = 0; iRow < row_block_num_row; iRow++) {
    lp.row_lower_.push_back(lp.row_lower_[iRow]);
    lp.row_upper_.push_back(lp.row_upper_[iRow]);
  }
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 5, 13, 16, 19, 24, 26};
  lp.a_matrix_.index_ = {0, 2, 4, 5, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                         1, 3, 6, 0, 2, 4, 0, 1, 2, 3, 4, 1, 3};
  lp.a_matrix_.value_ = {1, -1, 1, -1, -3, 1, 1, 1, 1, 1, 1, -2, 3,
                         1, -1, 2, 1,  -1, 1, 1, 1, 1, 1, 1, 1,  -1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  const HighsLp& highs_lp = highs.getLp();
  highs.passModel(lp);
  highs.run();
  if (dev_run) highs.writeSolution("", 1);
  HighsInfo info0 = highs.getInfo();
  HighsSolution solution0 = highs.getSolution();
  highs.clear();
  if (!dev_run) highs.setOptionValue("output_flag", false);
  std::vector<double> row_block_col_cost;
  std::vector<double> row_block_col_lower;
  std::vector<double> row_block_col_upper;
  std::vector<double> row_block_row_lower;
  std::vector<double> row_block_row_upper;

  std::vector<double> col_block_col_cost;
  std::vector<double> col_block_col_lower;
  std::vector<double> col_block_col_upper;
  std::vector<double> col_block_row_lower;
  std::vector<double> col_block_row_upper;

  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    if (iCol < row_block_num_col) {
      row_block_col_cost.push_back(lp.col_cost_[iCol]);
      row_block_col_lower.push_back(lp.col_lower_[iCol]);
      row_block_col_upper.push_back(lp.col_upper_[iCol]);
    } else {
      col_block_col_cost.push_back(lp.col_cost_[iCol]);
      col_block_col_lower.push_back(lp.col_lower_[iCol]);
      col_block_col_upper.push_back(lp.col_upper_[iCol]);
    }
  }
  row_block_row_lower = lp.row_lower_;
  row_block_row_upper = lp.row_upper_;

  HighsInt row_block_num_nz;
  std::vector<HighsInt> row_block_start;
  std::vector<HighsInt> row_block_index;
  std::vector<double> row_block_value;

  for (HighsInt iRow = 0; iRow < row_block_num_row; iRow++) {
    row_block_start.push_back(row_block_index.size());
    for (HighsInt iEl = lp.a_matrix_.start_[iRow];
         iEl < lp.a_matrix_.start_[iRow + 1]; iEl++) {
      HighsInt iCol = lp.a_matrix_.index_[iEl];
      if (iCol < row_block_num_col) {
        row_block_index.push_back(iCol);
        row_block_value.push_back(lp.a_matrix_.value_[iEl]);
      }
    }
  }
  row_block_num_nz = row_block_index.size();

  REQUIRE(highs.addCols(row_block_num_col, row_block_col_cost.data(),
                        row_block_col_lower.data(), row_block_col_upper.data(),
                        0, nullptr, nullptr, nullptr) == HighsStatus::kOk);

  REQUIRE(highs.addRows(row_block_num_row, row_block_row_lower.data(),
                        row_block_row_upper.data(), row_block_num_nz,
                        row_block_start.data(), row_block_index.data(),
                        row_block_value.data()) == HighsStatus::kOk);

  if (dev_run)
    printf("After adding a row-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  // Column block
  HighsInt col_block_num_nz = 6;
  std::vector<HighsInt> col_block_start = {0, 2, 4};
  std::vector<HighsInt> col_block_index = {0, 1, 1, 2, 0, 1};
  std::vector<double> col_block_value = {-1, 1, -2, 2, -3, 3};
  REQUIRE(highs.addCols(col_block_num_col, col_block_col_cost.data(),
                        col_block_col_lower.data(), col_block_col_upper.data(),
                        col_block_num_nz, col_block_start.data(),
                        col_block_index.data(),
                        col_block_value.data()) == HighsStatus::kOk);
  if (dev_run)
    printf("After adding a column-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  REQUIRE(highs.addRows(row_block_num_row, row_block_row_lower.data(),
                        row_block_row_upper.data(), row_block_num_nz,
                        row_block_start.data(), row_block_index.data(),
                        row_block_value.data()) == HighsStatus::kOk);

  if (dev_run)
    printf("After adding a row-wise matrix, LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  const bool equal_lp = lp == highs_lp;
  REQUIRE(equal_lp);
  highs.run();
  if (dev_run) highs.writeSolution("", 1);
  if (dev_run)
    printf("After run() LP matrix has format %d\n",
           (int)highs_lp.a_matrix_.format_);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-modification", "[highs_test_lp_modification]") {
  if (dev_run) printf("testAllDeleteKeep\n");
  testAllDeleteKeep(10);

  HighsOptions options;
  //  options.log_dev_level = kHighsLogDevLevelVerbose;

  Avgas avgas;
  HighsInt num_row = 0;
  HighsInt num_row_nz = 0;
  std::vector<double> rowLower;
  std::vector<double> rowUpper;
  std::vector<HighsInt> ARstart;
  std::vector<HighsInt> ARindex;
  std::vector<double> ARvalue;

  for (HighsInt row = 0; row < avgas_num_row; row++) {
    avgas.addRow(row, num_row, num_row_nz, rowLower, rowUpper, ARstart, ARindex,
                 ARvalue);
  }

  HighsInt num_col = 0;
  HighsInt num_col_nz = 0;
  std::vector<double> colCost;
  std::vector<double> colLower;
  std::vector<double> colUpper;
  std::vector<HighsInt> Astart;
  std::vector<HighsInt> Aindex;
  std::vector<double> Avalue;
  for (HighsInt col = 0; col < avgas_num_col; col++) {
    avgas.addCol(col, num_col, num_col_nz, colCost, colLower, colUpper, Astart,
                 Aindex, Avalue);
  }

  HighsStatus return_status;
  HighsModelStatus model_status;

  // Create two empty LPs: one to be initialised as AVGAS by adding
  // all the columns and rows separately, the other to be built by
  // adding piecemeal.
  HighsLp avgas_lp;
  HighsLp lp;

  Highs avgas_highs;
  avgas_highs.passOptions(options);
  if (!dev_run) avgas_highs.setOptionValue("output_flag", false);
  return_status = avgas_highs.passModel(avgas_lp);
  HighsStatusReport(options.log_options, "avgas_highs.passModel(avgas_lp)",
                    return_status);
  REQUIRE(return_status == HighsStatus::kOk);

  REQUIRE(avgas_highs.addCols(num_col, colCost.data(), colLower.data(),
                              colUpper.data(), 0, NULL, NULL,
                              NULL) == HighsStatus::kOk);
  REQUIRE(avgas_highs.addRows(num_row, rowLower.data(), rowUpper.data(),
                              num_row_nz, ARstart.data(), ARindex.data(),
                              ARvalue.data()) == HighsStatus::kOk);

  //  return_status = avgas_highs.writeModel("");

  Highs highs;
  highs.passOptions(options);
  if (!dev_run) highs.setOptionValue("output_flag", false);
  return_status = highs.setOptionValue("highs_debug_level", 3);
  REQUIRE(return_status == HighsStatus::kOk);

  lp.model_name_ = "Building avgas";
  return_status = highs.passModel(lp);
  REQUIRE(return_status == HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kNotset);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kModelEmpty);

  // Adding column vectors and matrix to model with no rows returns an error
  REQUIRE(highs.addCols(num_col, colCost.data(), colLower.data(),
                        colUpper.data(), num_col_nz, Astart.data(),
                        Aindex.data(), Avalue.data()) == HighsStatus::kError);

  // Adding column vectors to model with no rows returns OK
  REQUIRE(highs.addCols(num_col, colCost.data(), colLower.data(),
                        colUpper.data(), 0, NULL, NULL,
                        NULL) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  //  return_status = highs.writeModel("");

  // Adding row vectors and matrix to model with columns returns OK
  REQUIRE(highs.addRows(num_row, rowLower.data(), rowUpper.data(), num_row_nz,
                        ARstart.data(), ARindex.data(),
                        ARvalue.data()) == HighsStatus::kOk);

  //  return_status = highs.writeModel("");

  REQUIRE(
      areLpEqual(highs.getLp(), avgas_highs.getLp(), options.infinite_bound));

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  double avgas_optimal_objective_value;
  highs.getInfoValue("objective_function_value", avgas_optimal_objective_value);
  double optimal_objective_value;

  // Getting columns from the LP is OK
  HighsInt col1357_col_mask[] = {0, 1, 0, 1, 0, 1, 0, 1};
  HighsInt col1357_col_set[] = {1, 3, 5, 7};
  HighsInt col1357_illegal_col_set[] = {3, 7, 1, 5};
  HighsInt col1357_num_ix = 4;
  HighsInt col1357_num_col;
  HighsInt col1357_num_nz;
  double* col1357_cost = (double*)malloc(sizeof(double) * col1357_num_ix);
  double* col1357_lower = (double*)malloc(sizeof(double) * col1357_num_ix);
  double* col1357_upper = (double*)malloc(sizeof(double) * col1357_num_ix);
  HighsInt* col1357_start =
      (HighsInt*)malloc(sizeof(HighsInt) * col1357_num_ix);
  HighsInt* col1357_index = (HighsInt*)malloc(sizeof(HighsInt) * num_col_nz);
  double* col1357_value = (double*)malloc(sizeof(double) * num_col_nz);

  REQUIRE(highs.getCols(3, 6, col1357_num_col, col1357_cost, col1357_lower,
                        col1357_upper, col1357_num_nz, col1357_start,
                        col1357_index, col1357_value) == HighsStatus::kOk);

  REQUIRE(highs.getCols(col1357_num_ix, col1357_illegal_col_set,
                        col1357_num_col, col1357_cost, col1357_lower,
                        col1357_upper, col1357_num_nz, col1357_start,
                        col1357_index, col1357_value) == HighsStatus::kError);

  REQUIRE(highs.getCols(col1357_num_ix, col1357_col_set, col1357_num_col,
                        col1357_cost, col1357_lower, col1357_upper,
                        col1357_num_nz, col1357_start, col1357_index,
                        col1357_value) == HighsStatus::kOk);

  REQUIRE(highs.getCols(col1357_col_mask, col1357_num_col, col1357_cost,
                        col1357_lower, col1357_upper, col1357_num_nz,
                        col1357_start, col1357_index,
                        col1357_value) == HighsStatus::kOk);

  // Try to delete an empty range of cols: OK
  REQUIRE(highs.deleteCols(0, -1) == HighsStatus::kOk);

  // Try to delete more cols than there are: ERROR
  REQUIRE(highs.deleteCols(0, num_col + 1) == HighsStatus::kError);

  REQUIRE(highs.deleteCols(col1357_num_ix, col1357_col_set) ==
          HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.addCols(col1357_num_col, col1357_cost, col1357_lower,
                        col1357_upper, col1357_num_nz, col1357_start,
                        col1357_index, col1357_value) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  highs.getInfoValue("objective_function_value", optimal_objective_value);
  REQUIRE(std::fabs(optimal_objective_value - avgas_optimal_objective_value) <
          double_equal_tolerance);

  // Delete all the columns: OK
  REQUIRE(highs.deleteCols(0, num_col - 1) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Delete all the rows: OK
  REQUIRE(highs.deleteRows(0, num_row - 1) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Adding column vectors to model with no rows returns OK
  REQUIRE(highs.addCols(num_col, colCost.data(), colLower.data(),
                        colUpper.data(), 0, NULL, NULL,
                        NULL) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Adding row vectors and matrix to model with columns returns OK
  REQUIRE(highs.addRows(num_row, rowLower.data(), rowUpper.data(), num_row_nz,
                        ARstart.data(), ARindex.data(),
                        ARvalue.data()) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Getting rows from the LP is OK
  HighsInt from_row_ix = 0;
  HighsInt to_row_ix = 3;
  HighsInt row0135789_row_set[] = {0, 1, 3, 5, 7, 8, 9};
  HighsInt row0135789_row_mask[] = {1, 1, 0, 1, 0, 1, 0, 1, 1, 1};
  HighsInt row0135789_num_ix = 7;
  HighsInt row0135789_num_row;
  HighsInt row0135789_num_nz;
  double* row0135789_lower =
      (double*)malloc(sizeof(double) * row0135789_num_ix);
  double* row0135789_upper =
      (double*)malloc(sizeof(double) * row0135789_num_ix);
  HighsInt* row0135789_start =
      (HighsInt*)malloc(sizeof(HighsInt) * row0135789_num_ix);
  HighsInt* row0135789_index = (HighsInt*)malloc(sizeof(HighsInt) * num_row_nz);
  double* row0135789_value = (double*)malloc(sizeof(double) * num_row_nz);

  REQUIRE(highs.getRows(from_row_ix, to_row_ix, row0135789_num_row,
                        row0135789_lower, row0135789_upper, row0135789_num_nz,
                        row0135789_start, row0135789_index,
                        row0135789_value) == HighsStatus::kOk);

  REQUIRE(highs.getRows(row0135789_num_ix, row0135789_row_set,
                        row0135789_num_row, row0135789_lower, row0135789_upper,
                        row0135789_num_nz, row0135789_start, row0135789_index,
                        row0135789_value) == HighsStatus::kOk);

  REQUIRE(highs.getRows(row0135789_row_mask, row0135789_num_row,
                        row0135789_lower, row0135789_upper, row0135789_num_nz,
                        row0135789_start, row0135789_index,
                        row0135789_value) == HighsStatus::kOk);

  REQUIRE(highs.getRows(row0135789_num_ix, row0135789_row_set,
                        row0135789_num_row, row0135789_lower, row0135789_upper,
                        row0135789_num_nz, row0135789_start, row0135789_index,
                        row0135789_value) == HighsStatus::kOk);

  REQUIRE(highs.deleteRows(row0135789_num_ix, row0135789_row_set) ==
          HighsStatus::kOk);

  HighsInt row012_row_set[] = {0, 1, 2};
  HighsInt row012_row_mask[] = {1, 1, 1};
  HighsInt row012_num_ix = 3;
  HighsInt row012_num_row;
  HighsInt row012_num_nz;
  double* row012_lower = (double*)malloc(sizeof(double) * row012_num_ix);
  double* row012_upper = (double*)malloc(sizeof(double) * row012_num_ix);
  HighsInt* row012_start = (HighsInt*)malloc(sizeof(HighsInt) * row012_num_ix);
  HighsInt* row012_index = (HighsInt*)malloc(sizeof(HighsInt) * num_row_nz);
  double* row012_value = (double*)malloc(sizeof(double) * num_row_nz);

  REQUIRE(highs.getRows(row012_num_ix, row012_row_set, row012_num_row,
                        row012_lower, row012_upper, row012_num_nz, row012_start,
                        row012_index, row012_value) == HighsStatus::kOk);

  REQUIRE(highs.deleteRows(row012_row_mask) == HighsStatus::kOk);

  // Delete all the columns: OK
  REQUIRE(highs.deleteCols(0, num_col - 1) == HighsStatus::kOk);

  messageReportLp("After deleting all columns", highs.getLp());

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Can't add rows with no columns
  REQUIRE(highs.addRows(row0135789_num_row, row0135789_lower, row0135789_upper,
                        row0135789_num_nz, row0135789_start, row0135789_index,
                        row0135789_value) == HighsStatus::kError);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Adding column vectors to model with no rows returns OK
  REQUIRE(highs.addCols(num_col, colCost.data(), colLower.data(),
                        colUpper.data(), 0, NULL, NULL,
                        NULL) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.addRows(row0135789_num_row, row0135789_lower, row0135789_upper,
                        row0135789_num_nz, row0135789_start, row0135789_index,
                        row0135789_value) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  //  highs.setOptionValue("log_dev_level", 2);
  //  highs.setOptionValue("highs_debug_level", 3);
  //  highs.setOptionValue("output_flag", true);
  REQUIRE(highs.addRows(row012_num_row, row012_lower, row012_upper,
                        row012_num_nz, row012_start, row012_index,
                        row012_value) == HighsStatus::kOk);

  //  messageReportLp("After restoring all rows", highs.getLp());

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  //  highs.setOptionValue("log_dev_level", 0);
  //  highs.setOptionValue("highs_debug_level", 0);
  //  highs.setOptionValue("output_flag", false);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  highs.getInfoValue("objective_function_value", optimal_objective_value);
  REQUIRE(std::fabs(optimal_objective_value - avgas_optimal_objective_value) <
          double_equal_tolerance);

  // Try to delete an empty range of rows: OK
  REQUIRE(highs.deleteRows(0, -1) == HighsStatus::kOk);

  // Try to delete more rows than there are: ERROR
  REQUIRE(highs.deleteRows(0, num_row) == HighsStatus::kError);

  REQUIRE(highs.getCols(col1357_col_mask, col1357_num_col, col1357_cost,
                        col1357_lower, col1357_upper, col1357_num_nz,
                        col1357_start, col1357_index,
                        col1357_value) == HighsStatus::kOk);

  REQUIRE(highs.deleteCols(col1357_num_ix, col1357_col_set) ==
          HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  HighsInt col0123_col_mask[] = {1, 1, 1, 1};
  //  HighsInt col0123_col_set[] = {0, 1, 2, 3};
  HighsInt col0123_num_ix = 4;
  HighsInt col0123_num_col;
  HighsInt col0123_num_nz;
  double* col0123_cost = (double*)malloc(sizeof(double) * col0123_num_ix);
  double* col0123_lower = (double*)malloc(sizeof(double) * col0123_num_ix);
  double* col0123_upper = (double*)malloc(sizeof(double) * col0123_num_ix);
  HighsInt* col0123_start =
      (HighsInt*)malloc(sizeof(HighsInt) * col0123_num_ix);
  HighsInt* col0123_index = (HighsInt*)malloc(sizeof(HighsInt) * num_col_nz);
  double* col0123_value = (double*)malloc(sizeof(double) * num_col_nz);

  REQUIRE(highs.getCols(col0123_col_mask, col0123_num_col, col0123_cost,
                        col0123_lower, col0123_upper, col0123_num_nz,
                        col0123_start, col0123_index,
                        col0123_value) == HighsStatus::kOk);
  //  messageReportMatrix("Get col1357 by mask\nRow   ", col1357_num_col,
  //  col1357_num_nz, col1357_start, col1357_index, col1357_value);
  //  messageReportMatrix("Get col0123 by mask\nRow   ", col0123_num_col,
  //  col0123_num_nz, col0123_start, col0123_index, col0123_value);

  REQUIRE(highs.deleteRows(0, num_row - 1) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.deleteCols(col0123_col_mask) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Adding row vectors to model with no columns returns OK
  REQUIRE(highs.addRows(row0135789_num_row, row0135789_lower, row0135789_upper,
                        0, NULL, NULL, NULL) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.addRows(row012_num_row, row012_lower, row012_upper, 0,
                        row012_start, row012_index,
                        row012_value) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.addCols(col1357_num_col, col1357_cost, col1357_lower,
                        col1357_upper, col1357_num_nz, col1357_start,
                        col1357_index, col1357_value) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  REQUIRE(highs.addCols(col0123_num_col, col0123_cost, col0123_lower,
                        col0123_upper, col0123_num_nz, col0123_start,
                        col0123_index, col0123_value) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  model_status = highs.getModelStatus();
  REQUIRE(model_status == HighsModelStatus::kOptimal);

  highs.getInfoValue("objective_function_value", optimal_objective_value);
  REQUIRE(optimal_objective_value - avgas_optimal_objective_value < 1e-10);

  // Fix columns 1, 3, 5, 7 to check resetting of their nonbasic status
  col1357_lower[0] = 0;
  col1357_lower[1] = 0;
  col1357_lower[2] = 0;
  col1357_lower[3] = 0;
  col1357_upper[0] = 0;
  col1357_upper[1] = 0;
  col1357_upper[2] = 0;
  col1357_upper[3] = 0;

  REQUIRE(highs.changeColsBounds(col1357_num_ix, col1357_col_set, col1357_lower,
                                 col1357_upper) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Now restore the upper bounds to check resetting of their nonbasic status
  col1357_upper[0] = 1;
  col1357_upper[1] = 1;
  col1357_upper[2] = 1;
  col1357_upper[3] = 1;

  REQUIRE(highs.changeColsBounds(col1357_num_ix, col1357_col_set, col1357_lower,
                                 col1357_upper) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  highs.getInfoValue("objective_function_value", optimal_objective_value);
  REQUIRE(optimal_objective_value - avgas_optimal_objective_value < 1e-10);

  const HighsLp& local_lp = highs.getLp();
  row0135789_lower[0] = local_lp.row_lower_[0];
  row0135789_lower[1] = local_lp.row_lower_[1];
  row0135789_lower[2] = local_lp.row_lower_[3];
  row0135789_lower[3] = local_lp.row_lower_[5];
  row0135789_lower[4] = local_lp.row_lower_[7];
  row0135789_lower[5] = local_lp.row_lower_[8];
  row0135789_lower[6] = local_lp.row_lower_[9];
  row0135789_upper[0] = local_lp.row_lower_[0];
  row0135789_upper[1] = local_lp.row_lower_[1];
  row0135789_upper[2] = local_lp.row_lower_[3];
  row0135789_upper[3] = local_lp.row_lower_[5];
  row0135789_upper[4] = local_lp.row_lower_[7];
  row0135789_upper[5] = local_lp.row_lower_[8];
  row0135789_upper[6] = local_lp.row_lower_[9];

  REQUIRE(highs.changeRowsBounds(row0135789_num_ix, row0135789_row_set,
                                 row0135789_lower,
                                 row0135789_upper) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  row0135789_upper[0] = local_lp.row_upper_[0];
  row0135789_upper[1] = local_lp.row_upper_[1];
  row0135789_upper[2] = local_lp.row_upper_[3];
  row0135789_upper[3] = local_lp.row_upper_[5];
  row0135789_upper[4] = local_lp.row_upper_[7];
  row0135789_upper[5] = local_lp.row_upper_[8];
  row0135789_upper[6] = local_lp.row_upper_[9];

  REQUIRE(highs.changeRowsBounds(row0135789_num_ix, row0135789_row_set,
                                 row0135789_lower,
                                 row0135789_upper) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.deleteRows(0, num_row - 1) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.deleteCols(0, num_col - 1) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Adding column vectors to model with no rows returns OK
  REQUIRE(highs.addCols(num_col, colCost.data(), colLower.data(),
                        colUpper.data(), 0, NULL, NULL,
                        NULL) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Adding row vectors and matrix to model with columns returns OK
  REQUIRE(highs.addRows(num_row, rowLower.data(), rowUpper.data(), num_row_nz,
                        ARstart.data(), ARindex.data(),
                        ARvalue.data()) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  col1357_cost[0] = 2.01;
  col1357_cost[1] = 2.31;
  col1357_cost[2] = 2.51;
  col1357_cost[3] = 2.71;
  col1357_lower[0] = 0.01;
  col1357_lower[1] = 0.31;
  col1357_lower[2] = 0.51;
  col1357_lower[3] = 0.71;
  col1357_upper[0] = 1.01;
  col1357_upper[1] = 1.31;
  col1357_upper[2] = 1.51;
  col1357_upper[3] = 1.71;

  row0135789_lower[0] = -0.01;
  row0135789_lower[1] = -0.11;
  row0135789_lower[2] = -0.31;
  row0135789_lower[3] = -0.51;
  row0135789_lower[4] = -0.71;
  row0135789_lower[5] = -0.81;
  row0135789_lower[6] = -0.91;
  row0135789_upper[0] = 3.01;
  row0135789_upper[1] = 3.11;
  row0135789_upper[2] = 3.31;
  row0135789_upper[3] = 3.51;
  row0135789_upper[4] = 3.71;
  row0135789_upper[5] = 3.81;
  row0135789_upper[6] = 3.91;

  // Attempting to set a cost to infinity may return error
  return_status = highs.changeColCost(7, kHighsInf);
  REQUIRE(return_status == HighsStatus::kOk);

  // Attempting to set a cost to a finite value returns OK
  REQUIRE(highs.changeColCost(7, 77) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.changeColsCost(col1357_num_ix, col1357_col_set, col1357_cost) ==
          HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Attempting to set row bounds with infinite lower bound returns error
  REQUIRE(highs.changeRowBounds(2, kHighsInf, 3.21) == HighsStatus::kError);

  REQUIRE(highs.changeRowBounds(2, -kHighsInf, 3.21) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  // Attempting to set col bounds with -infinite upper bound returns error
  REQUIRE(highs.changeColBounds(2, 0.21, -kHighsInf) == HighsStatus::kError);

  REQUIRE(highs.changeColBounds(2, 0.21, kHighsInf) == HighsStatus::kOk);

  REQUIRE(highs.changeRowsBounds(row0135789_num_ix, row0135789_row_set,
                                 row0135789_lower,
                                 row0135789_upper) == HighsStatus::kOk);

  REQUIRE(highs.changeColsBounds(col1357_num_ix, col1357_col_set, col1357_lower,
                                 col1357_upper) == HighsStatus::kOk);

  // Return the LP to its original state with a mask
  REQUIRE(highs.changeColsCost(col1357_col_mask, colCost.data()) ==
          HighsStatus::kOk);

  REQUIRE(highs.changeColBounds(2, colLower[2], colUpper[2]) ==
          HighsStatus::kOk);

  REQUIRE(highs.changeColsBounds(col1357_col_mask, colLower.data(),
                                 colUpper.data()) == HighsStatus::kOk);

  REQUIRE(highs.changeRowsBounds(row0135789_row_mask, rowLower.data(),
                                 rowUpper.data()) == HighsStatus::kOk);

  REQUIRE(highs.changeRowBounds(2, rowLower[2], rowUpper[2]) ==
          HighsStatus::kOk);

  avgas_highs.setMatrixFormat(MatrixFormat::kColwise);
  REQUIRE(
      areLpEqual(avgas_highs.getLp(), highs.getLp(), options.infinite_bound));

  HighsInt before_num_col;
  HighsInt after_num_col;
  HighsInt rm_col;
  HighsInt before_num_row;
  HighsInt after_num_row;
  HighsInt rm_row;

  before_num_col = highs.getNumCol();
  rm_col = 0;
  REQUIRE(highs.deleteCols(rm_col, rm_col) == HighsStatus::kOk);
  after_num_col = highs.getNumCol();
  if (dev_run)
    printf("After removing col %" HIGHSINT_FORMAT " / %" HIGHSINT_FORMAT
           " have %" HIGHSINT_FORMAT " cols\n",
           rm_col, before_num_col, after_num_col);
  REQUIRE(after_num_col == before_num_col - 1);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  before_num_row = highs.getNumRow();
  rm_row = 0;
  REQUIRE(highs.deleteRows(rm_row, rm_row) == HighsStatus::kOk);
  after_num_row = highs.getNumRow();
  if (dev_run)
    printf("After removing row %" HIGHSINT_FORMAT " / %" HIGHSINT_FORMAT
           " have %" HIGHSINT_FORMAT " rows\n",
           rm_row, before_num_row, after_num_row);
  REQUIRE(after_num_row == before_num_row - 1);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  before_num_col = highs.getNumCol();
  rm_col = before_num_col - 1;
  REQUIRE(highs.deleteCols(rm_col, rm_col) == HighsStatus::kOk);
  after_num_col = highs.getNumCol();
  if (dev_run)
    printf("After removing col %" HIGHSINT_FORMAT " / %" HIGHSINT_FORMAT
           " have %" HIGHSINT_FORMAT " cols\n",
           rm_col, before_num_col, after_num_col);
  REQUIRE(after_num_col == before_num_col - 1);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  before_num_row = highs.getNumRow();
  rm_row = before_num_row - 1;
  REQUIRE(highs.deleteRows(rm_row, rm_row) == HighsStatus::kOk);
  after_num_row = highs.getNumRow();
  if (dev_run)
    printf("After removing row %" HIGHSINT_FORMAT " / %" HIGHSINT_FORMAT
           " have %" HIGHSINT_FORMAT " rows\n",
           rm_row, before_num_row, after_num_row);
  REQUIRE(after_num_row == before_num_row - 1);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.scaleCol(-1, 2.0) == HighsStatus::kError);

  REQUIRE(highs.scaleCol(highs.getNumCol(), 2.0) == HighsStatus::kError);

  REQUIRE(highs.scaleCol(0, 0) == HighsStatus::kError);

  REQUIRE(highs.scaleCol(highs.getNumCol() - 1, 2.0) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.scaleCol(0, -2.0) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.scaleRow(-1, 2.0) == HighsStatus::kError);

  REQUIRE(highs.scaleRow(highs.getNumRow(), 2.0) == HighsStatus::kError);

  REQUIRE(highs.scaleRow(0, 0) == HighsStatus::kError);

  REQUIRE(highs.scaleRow(0, 2.0) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  REQUIRE(highs.scaleRow(highs.getNumRow() - 1, -2.0) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  free(col1357_cost);
  free(col1357_lower);
  free(col1357_upper);
  free(col1357_start);
  free(col1357_index);
  free(col1357_value);

  free(row0135789_lower);
  free(row0135789_upper);
  free(row0135789_start);
  free(row0135789_index);
  free(row0135789_value);

  free(row012_lower);
  free(row012_upper);
  free(row012_start);
  free(row012_index);
  free(row012_value);

  free(col0123_cost);
  free(col0123_lower);
  free(col0123_upper);
  free(col0123_start);
  free(col0123_index);
  free(col0123_value);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-getcols", "[highs_test_lp_modification]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.addCol(-1.0, 0.0, 1.0, 0, NULL, NULL);
  highs.addCol(-1.0, 0.0, 1.0, 0, NULL, NULL);
  HighsInt aindex[2] = {0, 1};
  double avalue[2] = {1.0, -1.0};
  highs.addRow(0.0, 0.0, 2, aindex, avalue);
  HighsInt num_cols;
  HighsInt num_nz;
  HighsInt matrix_start[2] = {-1, -1};
  highs.getCols(0, 1, num_cols, NULL, NULL, NULL, num_nz, matrix_start, NULL,
                NULL);
  REQUIRE(num_cols == 2);
  REQUIRE(num_nz == 2);
  REQUIRE(matrix_start[0] == 0);
  REQUIRE(matrix_start[1] == 1);
  HighsInt matrix_indices[2] = {-1, -1};
  double matrix_values[2] = {0.0, 0.0};
  highs.getCols(0, 1, num_cols, NULL, NULL, NULL, num_nz, matrix_start,
                matrix_indices, matrix_values);
  REQUIRE(matrix_indices[0] == 0);
  REQUIRE(matrix_indices[1] == 0);
  REQUIRE(matrix_values[0] == 1.0);
  REQUIRE(matrix_values[1] == -1.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-getrows", "[highs_test_lp_modification]") {
  Highs highs;
  if (!dev_run) highs.setOptionValue("output_flag", false);
  highs.addCol(-1.0, 0.0, 1.0, 0, NULL, NULL);
  highs.addCol(-1.0, 0.0, 1.0, 0, NULL, NULL);
  HighsInt aindex = 0;
  double avalue = 1.0;
  highs.addRow(0.0, 0.0, 1, &aindex, &avalue);
  aindex = 1;
  avalue = -2.0;
  highs.addRow(0.0, 0.0, 1, &aindex, &avalue);
  HighsInt num_rows;
  HighsInt num_nz;
  HighsInt matrix_start[2] = {-1, -1};
  highs.getRows(0, 1, num_rows, NULL, NULL, num_nz, matrix_start, NULL, NULL);
  REQUIRE(num_rows == 2);
  REQUIRE(num_nz == 2);
  REQUIRE(matrix_start[0] == 0);
  REQUIRE(matrix_start[1] == 1);
  HighsInt matrix_indices[2] = {-1, -1};
  double matrix_values[2] = {0.0, 0.0};
  highs.getRows(0, 1, num_rows, NULL, NULL, num_nz, matrix_start,
                matrix_indices, matrix_values);
  REQUIRE(matrix_indices[0] == 0);
  REQUIRE(matrix_indices[1] == 1);
  REQUIRE(matrix_values[0] == 1.0);
  REQUIRE(matrix_values[1] == -2.0);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-interval-changes", "[highs_test_lp_modification]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const HighsOptions& options = highs.getOptions();
  const HighsInfo& info = highs.getInfo();

  if (dev_run) {
    highs.setOptionValue("log_to_console", true);
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelVerbose);
  }

  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);

  const HighsLp& lp = highs.getLp();

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  double avgas_optimal_objective_function_value = info.objective_function_value;

  REQUIRE(info.objective_function_value ==
          avgas_optimal_objective_function_value);
  //  messageReportLp("LP-interval-changes", lp);

  // Change an interval of column costs
  HighsInt from_col = 2;
  HighsInt to_col = 5;
  HighsInt set_num_col = to_col - from_col + 1;
  HighsInt get_num_col;
  HighsInt get_num_nz;
  std::vector<double> og_col2345_cost;
  std::vector<double> set_col2345_cost;
  std::vector<double> get_col2345_cost;
  og_col2345_cost.resize(lp.num_col_);
  set_col2345_cost.resize(set_num_col);
  get_col2345_cost.resize(lp.num_col_);
  set_col2345_cost[0] = 2.0;
  set_col2345_cost[1] = 3.0;
  set_col2345_cost[2] = 4.0;
  set_col2345_cost[3] = 5.0;
  REQUIRE(highs.getCols(from_col, to_col, get_num_col, og_col2345_cost.data(),
                        NULL, NULL, get_num_nz, NULL, NULL,
                        NULL) == HighsStatus::kOk);
  REQUIRE(highs.changeColsCost(from_col, to_col, set_col2345_cost.data()) ==
          HighsStatus::kOk);
  REQUIRE(highs.getCols(from_col, to_col, get_num_col, get_col2345_cost.data(),
                        NULL, NULL, get_num_nz, NULL, NULL,
                        NULL) == HighsStatus::kOk);
  REQUIRE(get_num_col == set_num_col);
  for (HighsInt usr_col = 0; usr_col < get_num_col; usr_col++)
    REQUIRE(get_col2345_cost[usr_col] == set_col2345_cost[usr_col]);
  REQUIRE(highs.changeColsCost(from_col, to_col, og_col2345_cost.data()) ==
          HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  double optimal_objective_function_value;
  highs.getInfoValue("objective_function_value",
                     optimal_objective_function_value);
  REQUIRE(optimal_objective_function_value ==
          avgas_optimal_objective_function_value);

  from_col = 0;
  to_col = 4;
  set_num_col = to_col - from_col + 1;
  std::vector<double> og_col01234_lower;
  std::vector<double> og_col01234_upper;
  std::vector<double> set_col01234_lower;
  std::vector<double> get_col01234_lower;
  og_col01234_lower.resize(lp.num_col_);
  og_col01234_upper.resize(lp.num_col_);
  set_col01234_lower.resize(set_num_col);
  get_col01234_lower.resize(lp.num_col_);
  set_col01234_lower[0] = 0.0;
  set_col01234_lower[1] = 1.0;
  set_col01234_lower[2] = 2.0;
  set_col01234_lower[3] = 3.0;
  set_col01234_lower[4] = 4.0;
  REQUIRE(highs.getCols(from_col, to_col, get_num_col, NULL,
                        og_col01234_lower.data(), og_col01234_upper.data(),
                        get_num_nz, NULL, NULL, NULL) == HighsStatus::kOk);
  REQUIRE(highs.changeColsBounds(from_col, to_col, set_col01234_lower.data(),
                                 og_col01234_upper.data()) == HighsStatus::kOk);
  REQUIRE(highs.getCols(from_col, to_col, get_num_col, NULL,
                        get_col01234_lower.data(), og_col01234_upper.data(),
                        get_num_nz, NULL, NULL, NULL) == HighsStatus::kOk);
  REQUIRE(get_num_col == set_num_col);
  for (HighsInt usr_col = 0; usr_col < get_num_col; usr_col++)
    REQUIRE(get_col01234_lower[usr_col] == set_col01234_lower[usr_col]);
  REQUIRE(highs.changeColsBounds(from_col, to_col, og_col01234_lower.data(),
                                 og_col01234_upper.data()) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  highs.getInfoValue("objective_function_value",
                     optimal_objective_function_value);
  REQUIRE(optimal_objective_function_value ==
          avgas_optimal_objective_function_value);

  HighsInt from_row = 5;
  HighsInt to_row = 9;
  HighsInt set_num_row = to_row - from_row + 1;
  HighsInt get_num_row;
  std::vector<double> og_row56789_lower;
  std::vector<double> og_row56789_upper;
  std::vector<double> set_row56789_lower;
  std::vector<double> get_row56789_lower;
  og_row56789_lower.resize(lp.num_row_);
  og_row56789_upper.resize(lp.num_row_);
  set_row56789_lower.resize(set_num_row);
  get_row56789_lower.resize(lp.num_row_);
  set_row56789_lower[0] = 5.0;
  set_row56789_lower[1] = 6.0;
  set_row56789_lower[2] = 7.0;
  set_row56789_lower[3] = 8.0;
  set_row56789_lower[4] = 9.0;
  REQUIRE(highs.getRows(from_row, to_row, get_num_row, og_row56789_lower.data(),
                        og_row56789_upper.data(), get_num_nz, NULL, NULL,
                        NULL) == HighsStatus::kOk);
  REQUIRE(highs.changeRowsBounds(from_row, to_row, set_row56789_lower.data(),
                                 og_row56789_upper.data()) == HighsStatus::kOk);
  REQUIRE(highs.getRows(from_row, to_row, get_num_row,
                        get_row56789_lower.data(), og_row56789_upper.data(),
                        get_num_nz, NULL, NULL, NULL) == HighsStatus::kOk);
  REQUIRE(get_num_row == set_num_row);
  for (HighsInt usr_row = 0; usr_row < get_num_row; usr_row++)
    REQUIRE(get_row56789_lower[usr_row] == set_row56789_lower[usr_row]);
  REQUIRE(highs.changeRowsBounds(from_row, to_row, og_row56789_lower.data(),
                                 og_row56789_upper.data()) == HighsStatus::kOk);

  callRun(highs, options.log_options, "highs.run()", HighsStatus::kOk);

  highs.getInfoValue("objective_function_value",
                     optimal_objective_function_value);
  REQUIRE(optimal_objective_function_value ==
          avgas_optimal_objective_function_value);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-delete", "[highs_test_lp_modification]") {
  // Rather better testing of deleteCols() and deleteRows()
  Highs highs;
  HighsOptions options;
  HighsLogOptions& log_options = options.log_options;

  if (!dev_run) {
    highs.setOptionValue("output_flag", false);
    options.output_flag = false;
  }

  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);

  REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);

  const HighsLp& lp = highs.getLp();

  callRun(highs, log_options, "highs.run()", HighsStatus::kOk);

  double adlittle_objective_function_value;
  highs.getInfoValue("objective_function_value",
                     adlittle_objective_function_value);

  HighsRandom random(0);
  double objective_function_value;
  HighsInt num_nz = lp.a_matrix_.numNz();
  std::vector<HighsInt> mask;
  std::vector<HighsInt> mask_check;
  HighsInt get_num_nz;
  std::vector<HighsInt> get_start;
  std::vector<HighsInt> get_index;
  std::vector<double> get_cost;
  std::vector<double> get_lower;
  std::vector<double> get_upper;
  std::vector<double> get_value;

  // Test deleteCols
  HighsInt num_col = lp.num_col_;
  HighsInt rm_num_col = num_col / 5;
  assert(rm_num_col >= 10);
  mask.assign(num_col, 0);
  mask_check.assign(num_col, 0);
  HighsInt num_col_k = 0;
  for (;;) {
    HighsInt iCol = random.integer(num_col);
    if (mask[iCol]) continue;
    mask[iCol] = 1;
    num_col_k++;
    if (num_col_k >= rm_num_col) break;
  }
  HighsInt new_col_index = 0;
  for (HighsInt iCol = 0; iCol < num_col; iCol++) {
    if (!mask[iCol]) {
      mask_check[iCol] = new_col_index;
      new_col_index++;
    } else {
      mask_check[iCol] = -1;
    }
  }
  HighsInt get_num_col;
  get_cost.resize(rm_num_col);
  get_lower.resize(rm_num_col);
  get_upper.resize(rm_num_col);
  get_start.resize(rm_num_col);
  get_index.resize(num_nz);
  get_value.resize(num_nz);

  // Get the set of cols to be removed - so that they can be reintroduced
  REQUIRE(highs.getCols(mask.data(), get_num_col, get_cost.data(),
                        get_lower.data(), get_upper.data(), get_num_nz,
                        get_start.data(), get_index.data(),
                        get_value.data()) == HighsStatus::kOk);
  REQUIRE(get_num_col == rm_num_col);
  get_index.resize(get_num_nz);
  get_value.resize(get_num_nz);

  // Remove the set of cols
  REQUIRE(highs.deleteCols(mask.data()) == HighsStatus::kOk);
  REQUIRE(mask == mask_check);
  REQUIRE(lp.num_col_ == num_col - rm_num_col);

  // Replace the set of cols
  REQUIRE(highs.addCols(get_num_col, get_cost.data(), get_lower.data(),
                        get_upper.data(), get_num_nz, get_start.data(),
                        get_index.data(),
                        get_value.data()) == HighsStatus::kOk);
  REQUIRE(lp.num_col_ == num_col);

  callRun(highs, log_options, "highs.run()", HighsStatus::kOk);

  highs.getInfoValue("objective_function_value", objective_function_value);

  REQUIRE(
      std::fabs(objective_function_value - adlittle_objective_function_value) <
      double_equal_tolerance);

  // Test deleteRows
  HighsInt num_row = lp.num_row_;
  HighsInt rm_num_row = num_row / 5;
  assert(rm_num_row >= 10);
  mask.assign(num_row, 0);
  mask_check.assign(num_row, 0);
  HighsInt num_row_k = 0;
  for (;;) {
    HighsInt iRow = random.integer(num_row);
    if (mask[iRow]) continue;
    mask[iRow] = 1;
    num_row_k++;
    if (num_row_k >= rm_num_row) break;
  }
  HighsInt new_row_index = 0;
  for (HighsInt iRow = 0; iRow < num_row; iRow++) {
    if (!mask[iRow]) {
      mask_check[iRow] = new_row_index;
      new_row_index++;
    } else {
      mask_check[iRow] = -1;
    }
  }
  HighsInt get_num_row;
  get_lower.resize(rm_num_row);
  get_upper.resize(rm_num_row);
  get_start.resize(rm_num_row);
  get_index.resize(num_nz);
  get_value.resize(num_nz);

  // Get the set of rows to be removed - so that they can be reintroduced
  REQUIRE(highs.getRows(mask.data(), get_num_row, get_lower.data(),
                        get_upper.data(), get_num_nz, get_start.data(),
                        get_index.data(),
                        get_value.data()) == HighsStatus::kOk);
  REQUIRE(get_num_row == rm_num_row);
  get_index.resize(get_num_nz);
  get_value.resize(get_num_nz);

  // Remove the set of rows
  REQUIRE(highs.deleteRows(mask.data()) == HighsStatus::kOk);
  REQUIRE(mask == mask_check);
  REQUIRE(lp.num_row_ == num_row - rm_num_row);

  // Replace the set of rows
  REQUIRE(highs.addRows(get_num_row, get_lower.data(), get_upper.data(),
                        get_num_nz, get_start.data(), get_index.data(),
                        get_value.data()) == HighsStatus::kOk);
  REQUIRE(lp.num_row_ == num_row);

  callRun(highs, log_options, "highs.run()", HighsStatus::kOk);

  highs.getInfoValue("objective_function_value", objective_function_value);

  REQUIRE(
      std::fabs(objective_function_value - adlittle_objective_function_value) <
      double_equal_tolerance);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-free-row", "[highs_test_lp_modification]") {
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 1;
  lp.col_cost_ = {-1, -2};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {-inf};
  lp.row_upper_ = {1};
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1};
  lp.a_matrix_.format_ = MatrixFormat::kRowwise;
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  highs.setOptionValue("presolve", kHighsOffString);

  highs.passModel(lp);
  highs.run();
  REQUIRE(highs.getInfo().objective_function_value == -2);
  // Row is nonbasic at its lower bound with negative dual
  REQUIRE(highs.getBasis().row_status[0] == HighsBasisStatus::kUpper);
  REQUIRE(highs.getSolution().row_dual[0] < -.5);
  // Make row free and re-solve from current basis. Analogous
  // situation exposed error in HEkk::initialiseBound when solving
  // bell5 with SCIP
  highs.changeRowBounds(0, -inf, inf);
  highs.run();
  REQUIRE(highs.getInfo().objective_function_value == -3);

  highs.resetThreadScheduler(true);
}

TEST_CASE("LP-delete-ip-var", "[highs_test_lp_modification]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsInt num_var = 5;
  std::vector<double> lower = {1, 2, 3, 4, 5};
  std::vector<double> upper = {1, 2, 3, 4, 5};
  highs.addVars(num_var, lower.data(), upper.data());
  const HighsInt og_ip_var = 3;
  const std::vector<HighsInt> og_ip_var_set = {og_ip_var};
  const std::vector<HighsVarType> og_ip_var_integrality = {
      HighsVarType::kInteger};
  const HighsInt delete_var = 2;
  const std::vector<HighsInt> delete_var_set = {delete_var};
  const HighsInt later_ip_var = 2;
  highs.changeColsIntegrality(1, og_ip_var_set.data(),
                              og_ip_var_integrality.data());

  for (HighsInt iCol = 0; iCol < num_var; iCol++) {
    if (iCol == og_ip_var) {
      REQUIRE(highs.getLp().integrality_[iCol] == HighsVarType::kInteger);
    } else {
      REQUIRE(highs.getLp().integrality_[iCol] == HighsVarType::kContinuous);
    }
  }
  highs.deleteVars(1, delete_var_set.data());
  // Now that #1386 is fixed, the integrality should be correct
  num_var--;
  for (HighsInt iCol = 0; iCol < num_var; iCol++) {
    if (iCol == later_ip_var) {
      REQUIRE(highs.getLp().integrality_[iCol] == HighsVarType::kInteger);
    } else {
      REQUIRE(highs.getLp().integrality_[iCol] == HighsVarType::kContinuous);
    }
  }

  highs.resetThreadScheduler(true);
}

void HighsStatusReport(const HighsLogOptions& log_options, std::string message,
                       HighsStatus status) {
  if (!dev_run) return;
  highsLogUser(log_options, HighsLogType::kInfo,
               "%s: HighsStatus = %" HIGHSINT_FORMAT " - %s\n", message.c_str(),
               (int)status, highsStatusToString(status).c_str());
}

void callRun(Highs& highs, const HighsLogOptions& log_options,
             std::string message, const HighsStatus require_return_status) {
  HighsStatus return_status = highs.run();
  HighsStatusReport(log_options, message, return_status);
  REQUIRE(return_status == require_return_status);
}

bool areLpColEqual(const HighsInt num_col0, const double* colCost0,
                   const double* colLower0, const double* colUpper0,
                   const HighsInt num_nz0, const HighsInt* Astart0,
                   const HighsInt* Aindex0, const double* Avalue0,
                   const HighsInt num_col1, const double* colCost1,
                   const double* colLower1, const double* colUpper1,
                   const HighsInt num_nz1, const HighsInt* Astart1,
                   const HighsInt* Aindex1, const double* Avalue1,
                   const double infinite_bound) {
  if (num_col0 != num_col1) {
    if (dev_run)
      printf("areLpColEqual: %" HIGHSINT_FORMAT
             " = num_col0 != num_col1 = %" HIGHSINT_FORMAT "\n",
             num_col0, num_col1);
    return false;
  }
  if (!num_col0) return true;
  HighsInt num_col = num_col0;
  for (HighsInt col = 0; col < num_col; col++) {
    if (colCost0[col] != colCost1[col]) {
      if (dev_run)
        printf("areLpColEqual: %g = colCost0[%" HIGHSINT_FORMAT
               "] != colCost1[%" HIGHSINT_FORMAT "] = %g\n",
               colCost0[col], col, col, colCost1[col]);
      return false;
    }
  }
  for (HighsInt col = 0; col < num_col; col++) {
    if (colLower0[col] <= -infinite_bound && colLower1[col] <= -infinite_bound)
      continue;
    if (colLower0[col] != colLower1[col]) {
      if (dev_run)
        printf("areLpColEqual: %g = colLower0[%" HIGHSINT_FORMAT
               "] != colLower1[%" HIGHSINT_FORMAT "] = %g\n",
               colLower0[col], col, col, colLower1[col]);
      return false;
    }
    if (colUpper0[col] >= infinite_bound && colUpper1[col] >= infinite_bound)
      continue;
    if (colUpper0[col] != colUpper1[col]) {
      if (dev_run)
        printf("areLpColEqual: %g = colUpper0[%" HIGHSINT_FORMAT
               "] != colUpper1[%" HIGHSINT_FORMAT "] = %g\n",
               colUpper0[col], col, col, colUpper1[col]);
      return false;
    }
  }
  if (num_nz0 != num_nz1) {
    if (dev_run)
      printf("areLpColEqual: %" HIGHSINT_FORMAT
             " = num_nz0 != num_nz1 = %" HIGHSINT_FORMAT "\n",
             num_nz0, num_nz1);
    return false;
  }
  if (!num_nz0) return true;
  for (HighsInt col = 0; col < num_col; col++) {
    if (Astart0[col] != Astart1[col]) {
      if (dev_run)
        printf("areLpColEqual: %" HIGHSINT_FORMAT " = Astart0[%" HIGHSINT_FORMAT
               "] != Astart1[%" HIGHSINT_FORMAT "] = %" HIGHSINT_FORMAT "\n",
               Astart0[col], col, col, Astart1[col]);
      return false;
    }
  }
  HighsInt num_nz = num_nz0;
  for (HighsInt nz = 0; nz < num_nz; nz++) {
    if (Aindex0[nz] != Aindex1[nz]) {
      if (dev_run)
        printf("areLpColEqual: %" HIGHSINT_FORMAT " = Aindex0[%" HIGHSINT_FORMAT
               "] != Aindex1[%" HIGHSINT_FORMAT "] = %" HIGHSINT_FORMAT "\n",
               Aindex0[nz], nz, nz, Aindex1[nz]);
      return false;
    }
    if (Avalue0[nz] != Avalue1[nz]) {
      if (dev_run)
        printf("areLpColEqual: %g = Avalue0[%" HIGHSINT_FORMAT
               "] != Avalue1[%" HIGHSINT_FORMAT "] = %g\n",
               Avalue0[nz], nz, nz, Avalue1[nz]);
      return false;
    }
  }
  return true;
}

bool areLpRowEqual(const HighsInt num_row0, const double* rowLower0,
                   const double* rowUpper0, const HighsInt num_nz0,
                   const HighsInt* ARstart0, const HighsInt* ARindex0,
                   const double* ARvalue0, const HighsInt num_row1,
                   const double* rowLower1, const double* rowUpper1,
                   const HighsInt num_nz1, const HighsInt* ARstart1,
                   const HighsInt* ARindex1, const double* ARvalue1,
                   const double infinite_bound) {
  if (num_row0 != num_row1) {
    if (dev_run)
      printf("areLpRowEqual: %" HIGHSINT_FORMAT
             " = num_row0 != num_row1 = %" HIGHSINT_FORMAT "\n",
             num_row0, num_row1);
    return false;
  }
  if (!num_row0) return true;
  HighsInt num_row = num_row0;
  for (HighsInt row = 0; row < num_row; row++) {
    if (rowLower0[row] <= -infinite_bound && rowLower1[row] <= -infinite_bound)
      continue;
    if (rowLower0[row] != rowLower1[row]) {
      if (dev_run)
        printf("areLpRowEqual: %g = rowLower0[%" HIGHSINT_FORMAT
               "] != rowLower1[%" HIGHSINT_FORMAT "] = %g\n",
               rowLower0[row], row, row, rowLower1[row]);
      return false;
    }
    if (rowUpper0[row] >= infinite_bound && rowUpper1[row] >= infinite_bound)
      continue;
    if (rowUpper0[row] != rowUpper1[row]) {
      if (dev_run)
        printf("areLpRowEqual: %g = rowUpper0[%" HIGHSINT_FORMAT
               "] != rowUpper1[%" HIGHSINT_FORMAT "] = %g\n",
               rowUpper0[row], row, row, rowUpper1[row]);
      return false;
    }
  }
  if (num_nz0 != num_nz1) {
    if (dev_run)
      printf("areLpRowEqual: %" HIGHSINT_FORMAT
             " = num_nz0 != num_nz1 = %" HIGHSINT_FORMAT "\n",
             num_nz0, num_nz1);
    return false;
  }
  if (!num_nz0) return true;
  for (HighsInt row = 0; row < num_row; row++) {
    if (ARstart0[row] != ARstart1[row]) {
      if (dev_run)
        printf("areLpRowEqual: %" HIGHSINT_FORMAT
               " = ARstart0[%" HIGHSINT_FORMAT "] != ARstart1[%" HIGHSINT_FORMAT
               "] = %" HIGHSINT_FORMAT "\n",
               ARstart0[row], row, row, ARstart1[row]);
      return false;
    }
  }
  HighsInt num_nz = num_nz0;
  for (HighsInt nz = 0; nz < num_nz; nz++) {
    if (ARindex0[nz] != ARindex1[nz]) {
      if (dev_run)
        printf("areLpRowEqual: %" HIGHSINT_FORMAT
               " = ARindex0[%" HIGHSINT_FORMAT "] != ARindex1[%" HIGHSINT_FORMAT
               "] = %" HIGHSINT_FORMAT "\n",
               ARindex0[nz], nz, nz, ARindex1[nz]);
      return false;
    }
    if (ARvalue0[nz] != ARvalue1[nz]) {
      if (dev_run)
        printf("areLpRowEqual: %g = ARvalue0[%" HIGHSINT_FORMAT
               "] != ARvalue1[%" HIGHSINT_FORMAT "] = %g\n",
               ARvalue0[nz], nz, nz, ARvalue1[nz]);
      return false;
    }
  }
  return true;
}

bool areLpEqual(const HighsLp lp0, const HighsLp lp1,
                const double infinite_bound) {
  bool return_bool;
  if (lp0.a_matrix_.format_ != lp1.a_matrix_.format_) return false;
  if (lp0.num_col_ > 0 && lp1.num_col_ > 0) {
    HighsInt lp0_num_nz = lp0.a_matrix_.start_[lp0.num_col_];
    HighsInt lp1_num_nz = lp1.a_matrix_.start_[lp1.num_col_];
    return_bool = areLpColEqual(
        lp0.num_col_, lp0.col_cost_.data(), lp0.col_lower_.data(),
        lp0.col_upper_.data(), lp0_num_nz, lp0.a_matrix_.start_.data(),
        lp0.a_matrix_.index_.data(), lp0.a_matrix_.value_.data(), lp1.num_col_,
        lp1.col_cost_.data(), lp1.col_lower_.data(), lp1.col_upper_.data(),
        lp1_num_nz, lp1.a_matrix_.start_.data(), lp1.a_matrix_.index_.data(),
        lp1.a_matrix_.value_.data(), infinite_bound);
    if (!return_bool) return return_bool;
  }
  if (lp0.num_row_ > 0 && lp1.num_row_ > 0) {
    HighsInt lp0_num_nz = 0;
    HighsInt lp1_num_nz = 0;
    return_bool = areLpRowEqual(
        lp0.num_row_, lp0.row_lower_.data(), lp0.row_upper_.data(), lp0_num_nz,
        NULL, NULL, NULL, lp1.num_row_, lp1.row_lower_.data(),
        lp1.row_upper_.data(), lp1_num_nz, NULL, NULL, NULL, infinite_bound);
  }
  return return_bool;
}

void testDeleteKeep(const HighsIndexCollection& index_collection) {
  HighsInt delete_from_index;
  HighsInt delete_to_index;
  HighsInt keep_from_index;
  HighsInt keep_to_index;
  HighsInt current_set_entry;
  const std::vector<HighsInt>& set = index_collection.set_;
  const std::vector<HighsInt>& mask = index_collection.mask_;
  const HighsInt dimension = index_collection.dimension_;
  if (dev_run) {
    if (index_collection.is_interval_) {
      printf("With index interval [%" HIGHSINT_FORMAT ", %" HIGHSINT_FORMAT
             "] in [%d, %" HIGHSINT_FORMAT "]\n",
             index_collection.from_, index_collection.to_, 0, dimension - 1);
    } else if (index_collection.is_set_) {
      printf("With index set\n");
      for (HighsInt entry = 0; entry < index_collection.set_num_entries_;
           entry++)
        printf(" %2" HIGHSINT_FORMAT "", entry);
      printf("\n");
      for (HighsInt entry = 0; entry < index_collection.set_num_entries_;
           entry++)
        printf(" %2" HIGHSINT_FORMAT "", set[entry]);
      printf("\n");
    } else {
      printf("With index mask\n");
      for (HighsInt index = 0; index < dimension; index++)
        printf(" %2" HIGHSINT_FORMAT "", index);
      printf("\n");
      for (HighsInt index = 0; index < dimension; index++)
        printf(" %2" HIGHSINT_FORMAT "", mask[index]);
      printf("\n");
    }
  }

  keep_from_index = 0;
  if (index_collection.is_interval_) {
    keep_to_index = index_collection.from_ - 1;
  } else if (index_collection.is_set_) {
    current_set_entry = 0;
    keep_to_index = set[0] - 1;
  } else {
    keep_to_index = dimension;
    for (HighsInt index = 0; index < dimension; index++) {
      if (mask[index]) {
        keep_to_index = index - 1;
        break;
      }
    }
  }
  if (dev_run)
    printf("Keep   [%2d, %2" HIGHSINT_FORMAT "]\n", 0, keep_to_index);
  if (keep_to_index >= dimension - 1) return;
  for (HighsInt k = 0; k < dimension; k++) {
    updateOutInIndex(index_collection, delete_from_index, delete_to_index,
                     keep_from_index, keep_to_index, current_set_entry);
    if (dev_run)
      printf("Delete [%2" HIGHSINT_FORMAT ", %2" HIGHSINT_FORMAT
             "]; keep [%2" HIGHSINT_FORMAT ", %2" HIGHSINT_FORMAT "]\n",
             delete_from_index, delete_to_index, keep_from_index,
             keep_to_index);
    if (delete_to_index >= dimension - 1 || keep_to_index >= dimension - 1)
      break;
  }
}

bool testAllDeleteKeep(HighsInt num_row) {
  // Test the extraction of intervals from index collections
  std::vector<HighsInt> set = {1, 4, 5, 8};
  std::vector<HighsInt> mask = {0, 1, 0, 0, 1, 1, 0, 0, 1, 0};

  HighsIndexCollection index_collection;
  index_collection.dimension_ = num_row;
  index_collection.is_interval_ = false;
  index_collection.from_ = 3;
  index_collection.to_ = 6;
  index_collection.is_set_ = false;
  index_collection.set_num_entries_ = 4;
  index_collection.set_ = set;
  index_collection.is_mask_ = false;
  index_collection.mask_ = mask;

  HighsInt save_from = index_collection.from_;
  HighsInt save_set_0 = set[0];
  HighsInt save_mask_0 = mask[0];

  HighsInt to_pass = 2;  // 2
  for (HighsInt pass = 0; pass <= to_pass; pass++) {
    if (dev_run)
      printf("\nTesting delete-keep: pass %" HIGHSINT_FORMAT "\n", pass);
    if (pass == 1) {
      // Mods to test LH limit behaviour
      index_collection.from_ = 0;
      set[0] = 0;
      mask[0] = 1;
    } else if (pass == 2) {
      // Mods to test RH limit behaviour
      index_collection.from_ = save_from;
      index_collection.to_ = 9;
      set[0] = save_set_0;
      set[3] = 9;
      mask[0] = save_mask_0;
      mask[9] = 1;
    }

    index_collection.is_interval_ = true;
    testDeleteKeep(index_collection);
    index_collection.is_interval_ = false;

    index_collection.is_set_ = true;
    testDeleteKeep(index_collection);
    index_collection.is_set_ = false;

    index_collection.is_mask_ = true;
    testDeleteKeep(index_collection);
  }
  return true;
}

void messageReportLp(const char* message, const HighsLp& lp) {
  HighsLogOptions log_options;
  bool output_flag;
  bool log_to_console;
  HighsInt log_dev_level;
  output_flag = dev_run;
  log_to_console = true;
  log_dev_level = kHighsLogDevLevelVerbose;
  log_options.output_flag = &output_flag;
  log_options.log_stream = NULL;
  log_options.log_to_console = &log_to_console;
  log_options.log_dev_level = &log_dev_level;
  highsLogDev(log_options, HighsLogType::kVerbose, "\nReporting LP: %s\n",
              message);
  reportLp(log_options, lp, HighsLogType::kVerbose);
}

void messageReportMatrix(const char* message, const HighsInt num_col,
                         const HighsInt num_nz, const HighsInt* start,
                         const HighsInt* index, const double* value) {
  HighsLogOptions log_options;
  bool output_flag = true;
  bool log_to_console = false;
  HighsInt log_dev_level = kHighsLogDevLevelInfo;
  log_options.log_stream = stdout;
  log_options.output_flag = &output_flag;
  log_options.log_to_console = &log_to_console;
  log_options.log_dev_level = &log_dev_level;
  highsLogDev(log_options, HighsLogType::kVerbose, "\nReporting Matrix: %s\n",
              message);
  reportMatrix(log_options, message, num_col, num_nz, start, index, value);
}

TEST_CASE("mod-duplicate-indices", "[highs_test_lp_modification]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  const std::string filename =
      std::string(HIGHS_DIR) + "/check/instances/avgas.mps";
  highs.readModel(filename);
  std::vector<double> lower = {0, 0, 0, 0};
  std::vector<HighsInt> set0 = {5, 2, 7, 3};
  std::vector<double> lower0 = {1, 1, 1, 1};
  std::vector<double> upper0 = {1, 1, 1, 1};
  std::vector<HighsInt> set1 = {5, 2, 7, 3, 2};
  std::vector<double> lower1 = {0, 0, 0, 0, 0};
  std::vector<double> upper1 = {1, 1, 1, 1, 1};
  REQUIRE(highs.changeColsBounds(HighsInt(set0.size()), set0.data(),
                                 lower0.data(),
                                 upper0.data()) == HighsStatus::kOk);
  highs.run();
  double objective1 = highs.getInfo().objective_function_value;
  // Reverting the change with duplicate index should fail
  REQUIRE(highs.changeColsBounds(HighsInt(set1.size()), set1.data(),
                                 lower1.data(),
                                 upper1.data()) == HighsStatus::kError);
  // Reverting the change without duplicate index should be OK
  REQUIRE(highs.changeColsBounds(HighsInt(set0.size()), set0.data(),
                                 lower.data(),
                                 upper0.data()) == HighsStatus::kOk);
  highs.run();
  double objective0 = highs.getInfo().objective_function_value;
  REQUIRE(objective0 < objective1);
  REQUIRE(std::fabs(objective0 + 7.75) < double_equal_tolerance);

  highs.resetThreadScheduler(true);
}

bool equalSparseVectors(const HighsInt dim, const HighsInt num_nz0,
                        const HighsInt* index0, const double* value0,
                        const HighsInt num_nz1, const HighsInt* index1,
                        const double* value1) {
  if (num_nz0 != num_nz1) {
    if (dev_run) printf("num_nz0 != num_nz1\n");
    return false;
  }
  std::vector<double> full_vector;
  full_vector.assign(dim, 0);
  for (HighsInt iEl = 0; iEl < num_nz0; iEl++)
    full_vector[index0[iEl]] = value0[iEl];
  for (HighsInt iEl = 0; iEl < num_nz1; iEl++) {
    HighsInt iRow = index1[iEl];
    if (full_vector[iRow] != value1[iEl]) {
      if (dev_run)
        printf("vector0[%d] = %g <> %g = vector1[%d]\n", int(iRow),
               full_vector[iRow], value1[iEl], int(iRow));
      return false;
    }

    full_vector[iRow] = 0;
  }
  for (HighsInt iRow = 0; iRow < dim; iRow++)
    if (full_vector[iRow]) {
      if (dev_run)
        printf("Full vector[%d] = %g, not zero\n", int(iRow),
               full_vector[iRow]);
      return false;
    }
  return true;
}

TEST_CASE("resize-integrality", "[highs_test_lp_modification]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  SpecialLps special_lps;
  HighsLp lp;
  HighsModelStatus require_model_status;
  double optimal_objective;
  special_lps.distillationLp(lp, require_model_status, optimal_objective);
  HighsInt original_num_col = lp.num_col_;
  for (HighsInt k = 0; k < 4; k++) {
    // k = 0: Add continuous column to LP, so final integrality.size() should be
    // 0
    //
    // k = 1: Add continuous column to IP, so final integrality.size() should be
    // full
    //
    // k = 2: Add integer column to LP, so final integrality.size() should be
    // full
    //
    // k = 3: Add integer column to IP, so final integrality.size() should be
    // full
    if (k == 1 || k == 3) {
      lp.integrality_.assign(original_num_col, HighsVarType::kInteger);
    } else {
      lp.integrality_.clear();
    }
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.getNumCol() == original_num_col);
    double cost = 0.0;
    double lower = 0.0;
    double upper = 1.0;
    highs.addCols(1, &cost, &lower, &upper, 0, nullptr, nullptr, nullptr);
    const std::vector<HighsVarType>& integrality = highs.getLp().integrality_;
    if (k == 0 || k == 2) {
      // Model is LP
      REQUIRE(int(integrality.size()) == 0);
    } else {
      // Model is MIP
      REQUIRE(int(integrality.size()) == int(original_num_col + 1));
    }
    if (k >= 2)
      REQUIRE(highs.changeColIntegrality(2, HighsVarType::kInteger) ==
              HighsStatus::kOk);
    if (k == 0) {
      // Model is LP
      REQUIRE(int(integrality.size()) == 0);
    } else {
      // Model is MIP
      REQUIRE(int(integrality.size()) == int(original_num_col + 1));
    }
  }
}

TEST_CASE("modify-empty-model", "[highs_test_lp_modification]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.changeColIntegrality(0, HighsVarType::kInteger) ==
          HighsStatus::kError);
  REQUIRE(highs.changeColCost(0, 1) == HighsStatus::kError);
  REQUIRE(highs.changeColBounds(0, 1, 1) == HighsStatus::kError);
  REQUIRE(highs.changeRowBounds(0, 1, 1) == HighsStatus::kError);
}

TEST_CASE("zero-matrix-entries", "[highs_test_lp_modification]") {
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  HighsLp lp;
  lp.num_col_ = 2;
  lp.num_row_ = 2;
  lp.col_cost_ = {0, 0};
  lp.col_lower_ = {0, 0};
  lp.col_upper_ = {1, 1};
  lp.row_lower_ = {-kHighsInf, -kHighsInf};
  lp.row_upper_ = {5, 8};
  lp.a_matrix_.start_ = {0, 2, 4};
  lp.a_matrix_.index_ = {0, 1, 0, 1};
  lp.a_matrix_.value_ = {1, 0, 0, 1};
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
}

void testAvgasGetRow(Highs& h) {
  Avgas avgas;
  double lower;
  double upper;
  std::vector<HighsInt> index;
  std::vector<double> value;
  HighsInt get_num;
  HighsInt lp_nnz;
  std::vector<double> lp_cost(1);
  std::vector<double> lp_lower(1);
  std::vector<double> lp_upper(1);
  std::vector<HighsInt> lp_start(1);
  std::vector<HighsInt> lp_index(avgas_num_col);
  std::vector<double> lp_value(avgas_num_col);
  std::vector<HighsInt> set(1);
  std::vector<HighsInt> mask(avgas_num_row);
  for (HighsInt row = 0; row < avgas_num_row; row++) {
    avgas.getRow(row, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    h.getRows(row, row, get_num, lp_lower.data(), lp_upper.data(), lp_nnz,
              lp_start.data(), lp_index.data(), lp_value.data());
    REQUIRE(lp_lower[0] == lower);
    REQUIRE(lp_upper[0] == upper);
    REQUIRE(equalSparseVectors(avgas_num_col, avgas_nnz, index.data(),
                               value.data(), lp_nnz, lp_index.data(),
                               lp_value.data()));
  }
  HighsInt from_row = 2;
  HighsInt to_row = 5;
  HighsInt num_row = to_row - from_row + 1;
  lp_lower.resize(num_row);
  lp_upper.resize(num_row);
  lp_start.resize(num_row);
  lp_index.resize(num_row * avgas_num_col);
  lp_value.resize(num_row * avgas_num_col);
  h.getRows(from_row, to_row, get_num, lp_lower.data(), lp_upper.data(), lp_nnz,
            lp_start.data(), lp_index.data(), lp_value.data());
  REQUIRE(get_num == num_row);
  for (HighsInt row = 0; row < num_row; row++) {
    HighsInt avgas_row = from_row + row;
    avgas.getRow(avgas_row, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(lp_lower[row] == lower);
    REQUIRE(lp_upper[row] == upper);
    HighsInt from_el = lp_start[row];
    HighsInt lp_col_nnz =
        row < num_row - 1 ? lp_start[row + 1] - from_el : lp_nnz - from_el;
    REQUIRE(equalSparseVectors(avgas_num_col, avgas_nnz, index.data(),
                               value.data(), lp_col_nnz, &lp_index[from_el],
                               &lp_value[from_el]));
  }
  set = {1, 2, 3, 6, 7};
  num_row = set.size();
  lp_lower.resize(num_row);
  lp_upper.resize(num_row);
  lp_start.resize(num_row);
  lp_index.resize(num_row * avgas_num_col);
  lp_value.resize(num_row * avgas_num_col);
  h.getRows(num_row, set.data(), get_num, lp_lower.data(), lp_upper.data(),
            lp_nnz, lp_start.data(), lp_index.data(), lp_value.data());
  REQUIRE(get_num == num_row);
  for (HighsInt row = 0; row < num_row; row++) {
    HighsInt avgas_row = set[row];
    avgas.getRow(avgas_row, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(lp_lower[row] == lower);
    REQUIRE(lp_upper[row] == upper);
    HighsInt from_el = lp_start[row];
    HighsInt lp_col_nnz =
        row < num_row - 1 ? lp_start[row + 1] - from_el : lp_nnz - from_el;
    REQUIRE(equalSparseVectors(avgas_num_col, avgas_nnz, index.data(),
                               value.data(), lp_col_nnz, &lp_index[from_el],
                               &lp_value[from_el]));
  }
  mask[0] = 1;
  mask[1] = 1;
  mask[4] = 1;
  mask[6] = 1;
  mask[7] = 1;
  num_row = 5;
  lp_lower.resize(num_row);
  lp_upper.resize(num_row);
  lp_start.resize(num_row);
  lp_index.resize(num_row * avgas_num_col);
  lp_value.resize(num_row * avgas_num_col);
  h.getRows(mask.data(), get_num, lp_lower.data(), lp_upper.data(), lp_nnz,
            lp_start.data(), lp_index.data(), lp_value.data());
  REQUIRE(get_num == num_row);
  HighsInt row = 0;
  for (HighsInt iRow = 0; iRow < avgas_num_row; iRow++) {
    if (!mask[iRow]) continue;
    HighsInt avgas_row = iRow;
    avgas.getRow(avgas_row, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(lp_lower[row] == lower);
    REQUIRE(lp_upper[row] == upper);
    HighsInt from_el = lp_start[row];
    HighsInt lp_col_nnz =
        row < num_row - 1 ? lp_start[row + 1] - from_el : lp_nnz - from_el;
    REQUIRE(equalSparseVectors(avgas_num_col, avgas_nnz, index.data(),
                               value.data(), lp_col_nnz, &lp_index[from_el],
                               &lp_value[from_el]));
    row++;
  }
}

void testAvgasGetCol(Highs& h) {
  Avgas avgas;
  double cost;
  double lower;
  double upper;
  std::vector<HighsInt> index;
  std::vector<double> value;
  HighsInt get_num;
  HighsInt lp_nnz;
  std::vector<double> lp_cost(1);
  std::vector<double> lp_lower(1);
  std::vector<double> lp_upper(1);
  std::vector<HighsInt> lp_start(1);
  std::vector<HighsInt> lp_index(avgas_num_row);
  std::vector<double> lp_value(avgas_num_row);
  std::vector<HighsInt> set(1);
  std::vector<HighsInt> mask(avgas_num_col);
  mask.assign(avgas_num_col, 0);
  for (HighsInt col = 0; col < avgas_num_col; col++) {
    avgas.getCol(col, cost, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    h.getCols(col, col, get_num, lp_cost.data(), lp_lower.data(),
              lp_upper.data(), lp_nnz, lp_start.data(), lp_index.data(),
              lp_value.data());
    REQUIRE(lp_cost[0] == cost);
    REQUIRE(lp_lower[0] == lower);
    REQUIRE(lp_upper[0] == upper);
    REQUIRE(equalSparseVectors(avgas_num_row, avgas_nnz, index.data(),
                               value.data(), lp_nnz, lp_index.data(),
                               lp_value.data()));
    set[0] = col;
    h.getCols(1, set.data(), get_num, lp_cost.data(), lp_lower.data(),
              lp_upper.data(), lp_nnz, lp_start.data(), lp_index.data(),
              lp_value.data());
    REQUIRE(lp_cost[0] == cost);
    REQUIRE(lp_lower[0] == lower);
    REQUIRE(lp_upper[0] == upper);
    REQUIRE(equalSparseVectors(avgas_num_row, avgas_nnz, index.data(),
                               value.data(), lp_nnz, lp_index.data(),
                               lp_value.data()));
    mask[col] = 1;
    h.getCols(mask.data(), get_num, lp_cost.data(), lp_lower.data(),
              lp_upper.data(), lp_nnz, lp_start.data(), lp_index.data(),
              lp_value.data());
    REQUIRE(lp_cost[0] == cost);
    REQUIRE(lp_lower[0] == lower);
    REQUIRE(lp_upper[0] == upper);
    REQUIRE(equalSparseVectors(avgas_num_row, avgas_nnz, index.data(),
                               value.data(), lp_nnz, lp_index.data(),
                               lp_value.data()));
    mask[col] = 0;
  }
  HighsInt from_col = 2;
  HighsInt to_col = 5;
  HighsInt num_col = to_col - from_col + 1;
  lp_cost.resize(num_col);
  lp_lower.resize(num_col);
  lp_upper.resize(num_col);
  lp_start.resize(num_col);
  lp_index.resize(num_col * avgas_num_row);
  lp_value.resize(num_col * avgas_num_row);
  h.getCols(from_col, to_col, get_num, lp_cost.data(), lp_lower.data(),
            lp_upper.data(), lp_nnz, lp_start.data(), lp_index.data(),
            lp_value.data());
  REQUIRE(get_num == num_col);
  for (HighsInt col = 0; col < num_col; col++) {
    HighsInt avgas_col = from_col + col;
    avgas.getCol(avgas_col, cost, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(lp_cost[col] == cost);
    REQUIRE(lp_lower[col] == lower);
    REQUIRE(lp_upper[col] == upper);
    HighsInt from_el = lp_start[col];
    HighsInt lp_row_nnz =
        col < num_col - 1 ? lp_start[col + 1] - from_el : lp_nnz - from_el;
    REQUIRE(equalSparseVectors(avgas_num_row, avgas_nnz, index.data(),
                               value.data(), lp_row_nnz, &lp_index[from_el],
                               &lp_value[from_el]));
  }
  set = {1, 2, 3, 6, 7};
  num_col = set.size();
  lp_cost.resize(num_col);
  lp_lower.resize(num_col);
  lp_upper.resize(num_col);
  lp_start.resize(num_col);
  lp_index.resize(num_col * avgas_num_row);
  lp_value.resize(num_col * avgas_num_row);
  h.getCols(num_col, set.data(), get_num, lp_cost.data(), lp_lower.data(),
            lp_upper.data(), lp_nnz, lp_start.data(), lp_index.data(),
            lp_value.data());
  REQUIRE(get_num == num_col);
  for (HighsInt col = 0; col < num_col; col++) {
    HighsInt avgas_col = set[col];
    avgas.getCol(avgas_col, cost, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(lp_cost[col] == cost);
    REQUIRE(lp_lower[col] == lower);
    REQUIRE(lp_upper[col] == upper);
    HighsInt from_el = lp_start[col];
    HighsInt lp_row_nnz =
        col < num_col - 1 ? lp_start[col + 1] - from_el : lp_nnz - from_el;
    REQUIRE(equalSparseVectors(avgas_num_row, avgas_nnz, index.data(),
                               value.data(), lp_row_nnz, &lp_index[from_el],
                               &lp_value[from_el]));
  }
  mask[0] = 1;
  mask[1] = 1;
  mask[4] = 1;
  mask[6] = 1;
  mask[7] = 1;
  num_col = 5;
  lp_cost.resize(num_col);
  lp_lower.resize(num_col);
  lp_upper.resize(num_col);
  lp_start.resize(num_col);
  lp_index.resize(num_col * avgas_num_row);
  lp_value.resize(num_col * avgas_num_row);
  h.getCols(mask.data(), get_num, lp_cost.data(), lp_lower.data(),
            lp_upper.data(), lp_nnz, lp_start.data(), lp_index.data(),
            lp_value.data());
  REQUIRE(get_num == num_col);
  HighsInt col = 0;
  for (HighsInt iCol = 0; iCol < avgas_num_col; iCol++) {
    if (!mask[iCol]) continue;
    HighsInt avgas_col = iCol;
    avgas.getCol(avgas_col, cost, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(lp_cost[col] == cost);
    REQUIRE(lp_lower[col] == lower);
    REQUIRE(lp_upper[col] == upper);
    HighsInt from_el = lp_start[col];
    HighsInt lp_row_nnz =
        col < num_col - 1 ? lp_start[col + 1] - from_el : lp_nnz - from_el;
    REQUIRE(equalSparseVectors(avgas_num_row, avgas_nnz, index.data(),
                               value.data(), lp_row_nnz, &lp_index[from_el],
                               &lp_value[from_el]));
    col++;
  }
}

TEST_CASE("row-wise-get-row-avgas", "[highs_test_lp_modification]") {
  Avgas avgas;
  const HighsInt avgas_num_col = 8;
  const HighsInt avgas_num_row = 10;

  Highs h;
  h.setOptionValue("output_flag", dev_run);
  double cost;
  double lower;
  double upper;
  std::vector<HighsInt> index;
  std::vector<double> value;

  for (HighsInt col = 0; col < avgas_num_col; col++) {
    avgas.getCol(col, cost, lower, upper, index, value);
    REQUIRE(h.addCol(cost, lower, upper, 0, nullptr, nullptr) ==
            HighsStatus::kOk);
  }
  for (HighsInt row = 0; row < avgas_num_row; row++) {
    avgas.getRow(row, lower, upper, index, value);
    HighsInt avgas_nnz = index.size();
    REQUIRE(h.addRow(lower, upper, avgas_nnz, index.data(), value.data()) ==
            HighsStatus::kOk);
  }

  // Test extraction of rows and columns, with rowwise and colwise
  // internal storage
  h.ensureRowwise();
  testAvgasGetRow(h);
  testAvgasGetCol(h);

  h.ensureColwise();
  testAvgasGetRow(h);
  testAvgasGetCol(h);
}

TEST_CASE("hot-start-after-delete", "[highs_test_lp_modification]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const HighsLp& lp = h.getLp();
  const HighsInfo& info = h.getInfo();
  const HighsBasis& basis = h.getBasis();
  const HighsSolution& solution = h.getSolution();
  std::string model = "avgas";
  std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/" + model + ".mps";
  h.readModel(model_file);
  h.run();
  HighsInt ieration_count0 = info.simplex_iteration_count;
  if (dev_run)
    printf("Initial solve takes %d iterations and yields objective = %g\n",
           int(info.simplex_iteration_count), info.objective_function_value);

  HighsInt max_dim = std::max(lp.num_col_, lp.num_row_);
  std::vector<double> cost(1);
  std::vector<double> lower(1);
  std::vector<double> upper(1);
  HighsInt nnz;
  std::vector<HighsInt> start(1);
  std::vector<HighsInt> index(max_dim);
  std::vector<double> value(max_dim);
  HighsInt get_num;
  HighsInt use_col, use_row;
  for (HighsInt k = 0; k < 2; k++) {
    if (dev_run) {
      for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++)
        printf("Col %2d is %s\n", int(iCol),
               basis.col_status[iCol] == HighsBasisStatus::kBasic ? "basic"
                                                                  : "nonbasic");
      printf("\n");
    }
    if (k == 0) {
      use_col = 1;  // Nonbasic
    } else {
      use_col = 4;  // Basic
    }
    if (dev_run)
      printf(
          "\nDeleting and adding column %1d with status \"%s\" and value %g\n",
          int(use_col),
          h.basisStatusToString(basis.col_status[use_col]).c_str(),
          solution.col_value[use_col]);

    h.getCols(use_col, use_col, get_num, cost.data(), lower.data(),
              upper.data(), nnz, start.data(), index.data(), value.data());

    h.deleteCols(use_col, use_col);
    if (dev_run) basis.printScalars();

    h.addCol(cost[0], lower[0], upper[0], nnz, index.data(), value.data());

    h.run();
    if (dev_run)
      printf(
          "After deleting and adding column %1d, solve takes %d iterations and "
          "yields objective = %g\n",
          int(use_col), int(info.simplex_iteration_count),
          info.objective_function_value);
    REQUIRE(info.simplex_iteration_count < ieration_count0);
  }

  for (HighsInt k = 0; k < 2; k++) {
    if (dev_run) {
      for (HighsInt iRow = 0; iRow < lp.num_row_; iRow++)
        printf("Row %2d is %s\n", int(iRow),
               basis.row_status[iRow] == HighsBasisStatus::kBasic ? "basic"
                                                                  : "nonbasic");
    }
    if (k == 0) {
      use_row = 1;  // Nonbasic
    } else {
      use_row = 8;  // Basic
    }
    if (dev_run)
      printf("\nDeleting and adding row %1d with status \"%s\" and value %g\n",
             int(use_row),
             h.basisStatusToString(basis.row_status[use_row]).c_str(),
             solution.row_value[use_row]);

    h.getRows(use_row, use_row, get_num, lower.data(), upper.data(), nnz,
              start.data(), index.data(), value.data());

    h.deleteRows(use_row, use_row);
    if (dev_run) basis.printScalars();

    h.addRow(lower[0], upper[0], nnz, index.data(), value.data());

    h.run();
    if (dev_run)
      printf(
          "After deleting and adding row %1d, solve takes %d iterations and "
          "yields objective = %g\n",
          int(use_row), int(info.simplex_iteration_count),
          info.objective_function_value);
    REQUIRE(info.simplex_iteration_count < ieration_count0);
  }
  std::vector<HighsInt> set = {1, 3, 4};
  HighsInt num_set_en = set.size();
  cost.resize(num_set_en);
  lower.resize(num_set_en);
  upper.resize(num_set_en);
  start.resize(num_set_en);
  index.resize(num_set_en * max_dim);
  value.resize(num_set_en * max_dim);

  h.getCols(num_set_en, set.data(), get_num, cost.data(), lower.data(),
            upper.data(), nnz, start.data(), index.data(), value.data());

  h.deleteCols(num_set_en, set.data());
  if (dev_run) basis.printScalars();

  h.addCols(get_num, cost.data(), lower.data(), upper.data(), nnz, start.data(),
            index.data(), value.data());

  h.run();
  if (dev_run)
    printf(
        "After deleting and adding %d columns in set, solve takes %d "
        "iterations and yields objective = %g\n",
        int(get_num), int(info.simplex_iteration_count),
        info.objective_function_value);
  //  REQUIRE(info.simplex_iteration_count < ieration_count0);

  h.getRows(num_set_en, set.data(), get_num, lower.data(), upper.data(), nnz,
            start.data(), index.data(), value.data());

  h.deleteRows(num_set_en, set.data());
  if (dev_run) basis.printScalars();

  h.addRows(get_num, lower.data(), upper.data(), nnz, start.data(),
            index.data(), value.data());

  h.run();
  if (dev_run)
    printf(
        "After deleting and adding %d rows in set, solve takes %d iterations "
        "and yields objective = %g\n",
        int(get_num), int(info.simplex_iteration_count),
        info.objective_function_value);
  //  REQUIRE(info.simplex_iteration_count < ieration_count0);
  std::vector<HighsInt> mask;
  mask.assign(max_dim, 0);
  mask[1] = 1;
  mask[4] = 1;
  mask[5] = 1;

  h.getCols(mask.data(), get_num, cost.data(), lower.data(), upper.data(), nnz,
            start.data(), index.data(), value.data());

  h.deleteCols(mask.data());
  if (dev_run) basis.printScalars();

  h.addCols(get_num, cost.data(), lower.data(), upper.data(), nnz, start.data(),
            index.data(), value.data());

  h.run();
  if (dev_run)
    printf(
        "After deleting and adding %d columns in mask, solve takes %d "
        "iterations and yields objective = %g\n",
        int(get_num), int(info.simplex_iteration_count),
        info.objective_function_value);
  //  REQUIRE(info.simplex_iteration_count < ieration_count0);

  mask.assign(max_dim, 0);
  mask[1] = 1;
  mask[4] = 1;
  mask[5] = 1;
  mask[8] = 1;
  mask[9] = 1;
  HighsInt num_mask_en = mask.size();
  cost.resize(num_mask_en);
  lower.resize(num_mask_en);
  upper.resize(num_mask_en);
  start.resize(num_mask_en);
  index.resize(num_mask_en * max_dim);
  value.resize(num_mask_en * max_dim);

  h.getRows(mask.data(), get_num, lower.data(), upper.data(), nnz, start.data(),
            index.data(), value.data());

  h.deleteRows(mask.data());
  if (dev_run) basis.printScalars();

  h.addRows(get_num, lower.data(), upper.data(), nnz, start.data(),
            index.data(), value.data());

  h.run();
  if (dev_run)
    printf(
        "After deleting and adding %d rows in mask, solve takes %d iterations "
        "and yields objective = %g\n",
        int(get_num), int(info.simplex_iteration_count),
        info.objective_function_value);
  //  REQUIRE(info.simplex_iteration_count < ieration_count0);

  h.resetThreadScheduler(true);
}

TEST_CASE("no-modification-on-error", "[highs_test_lp_modification]") {
  const double cost = -1;
  const double col_lb = 0;
  const double col_ub = 1;
  const double row0_lb = 0;
  const double row0_ub = inf;
  const std::string col_name = "C";
  const std::string row0_name = "R0";
  const std::string row1_name = "R1";
  const HighsVarType col_integrality = HighsVarType::kInteger;
  HighsLp lp;
  lp.num_col_ = 1;
  lp.num_row_ = 2;
  lp.col_cost_ = {cost};
  lp.col_lower_ = {col_lb};
  lp.col_upper_ = {col_ub};
  lp.row_lower_ = {row0_lb, 0};
  lp.row_upper_ = {row0_ub, inf};
  lp.a_matrix_.num_col_ = lp.num_col_;
  lp.a_matrix_.num_row_ = lp.num_row_;
  lp.a_matrix_.start_ = {0, 2};
  lp.a_matrix_.index_ = {0, 1};
  lp.a_matrix_.value_ = {1, 1};
  lp.integrality_ = {col_integrality};
  lp.col_names_ = {col_name};
  lp.row_names_ = {row0_name, row1_name};
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  REQUIRE(h.passModel(lp) == HighsStatus::kOk);

  const HighsLp& highs_lp = h.getLp();

  // Not possible to change a cost to an illegal value
  REQUIRE(h.changeColCost(-1, inf) == HighsStatus::kError);
  REQUIRE((lp == highs_lp));
  REQUIRE(h.changeColCost(0, inf) == HighsStatus::kOk);
  REQUIRE(h.changeColCost(0, cost) == HighsStatus::kOk);
  REQUIRE((lp == highs_lp));

  REQUIRE(h.changeColBounds(-1, inf, -inf) == HighsStatus::kError);
  REQUIRE((lp == highs_lp));
  REQUIRE(h.changeColBounds(0, -inf, -inf) == HighsStatus::kError);
  REQUIRE((lp == highs_lp));
  REQUIRE(h.changeColBounds(0, 1, -1) == HighsStatus::kOk);
  REQUIRE(h.changeColBounds(0, col_lb, col_ub) == HighsStatus::kOk);
  REQUIRE((lp == highs_lp));

  REQUIRE(h.changeRowBounds(-1, inf, -inf) == HighsStatus::kError);
  REQUIRE((lp == highs_lp));
  REQUIRE(h.changeRowBounds(0, -inf, -inf) == HighsStatus::kError);
  REQUIRE((lp == highs_lp));
  REQUIRE(h.changeRowBounds(0, 1, -1) == HighsStatus::kOk);
  REQUIRE(h.changeRowBounds(0, row0_lb, row0_ub) == HighsStatus::kOk);
  REQUIRE((lp == highs_lp));

  // Not possible to change to an illegal integrality
  REQUIRE(h.changeColIntegrality(-1, HighsVarType::kContinuous) ==
          HighsStatus::kError);
  REQUIRE((lp == highs_lp));
  REQUIRE(h.changeColIntegrality(0, HighsVarType::kContinuous) ==
          HighsStatus::kOk);
  REQUIRE(h.changeColIntegrality(0, col_integrality) == HighsStatus::kOk);
  REQUIRE((lp == highs_lp));

  std::vector<HighsInt> index = {0};
  std::vector<double> value = {1};

  REQUIRE(index.size() == value.size());
  HighsInt num_new_index = index.size();
  // Try to add a column with illegal row index
  index[0] = highs_lp.num_row_;
  REQUIRE(h.addCol(1.0, 0, kHighsInf, num_new_index, index.data(),
                   value.data()) == HighsStatus::kError);

  REQUIRE((lp == highs_lp));

  // Try to add a row with illegal column index
  index[0] = highs_lp.num_col_;
  REQUIRE(h.addRow(0, kHighsInf, num_new_index, index.data(), value.data()) ==
          HighsStatus::kError);

  REQUIRE((lp == highs_lp));
}

TEST_CASE("add-extreme-values", "[highs_test_lp_modification]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const double large_value = 1e1 * h.getOptions().large_matrix_value;
  const double ok_value = 8;
  const double small_value = 1e-1 * h.getOptions().small_matrix_value;
  std::vector<HighsInt> index = {0, 1};
  std::vector<double> one_large_value = {1, large_value};
  std::vector<double> one_small_value = {1, small_value};
  std::vector<double> two_ok_value = {1, ok_value};
  HighsInt* p_index = index.data();
  double* p_one_large_value = one_large_value.data();
  double* p_one_small_value = one_small_value.data();
  double* p_two_ok_value = two_ok_value.data();

  HighsInt num_col = 0;
  HighsInt num_row = 0;
  HighsInt num_nz = 0;

  auto checkDimensions = [&]() {
    REQUIRE(h.getLp().num_col_ == num_col);
    REQUIRE(h.getLp().num_row_ == num_row);
    REQUIRE(h.getLp().numNz() == num_nz);
  };

  REQUIRE(h.addCol(0, 0, 1, 0, nullptr, nullptr) == HighsStatus::kOk);
  REQUIRE(h.addCol(0, 0, 1, 0, nullptr, nullptr) == HighsStatus::kOk);
  num_col += 2;

  // Illegal row isn't added
  REQUIRE(h.addRow(0, 1, 2, p_index, p_one_large_value) == HighsStatus::kError);
  checkDimensions();

  // Legal row with small value adds one nonzero
  REQUIRE(h.addRow(0, 1, 2, p_index, p_one_small_value) ==
          HighsStatus::kWarning);
  num_row++;
  num_nz++;
  checkDimensions();

  // Legal row with illegal bounds isn't added
  REQUIRE(h.addRow(inf, inf, 2, p_index, p_two_ok_value) ==
          HighsStatus::kError);
  checkDimensions();

  // Legal row with inconsistent bounds is added without warning
  REQUIRE(h.addRow(1, 0, 2, p_index, p_two_ok_value) == HighsStatus::kOk);
  num_row++;
  num_nz += 2;
  checkDimensions();

  // Legal row with ok value adds two nonzeros
  REQUIRE(h.addRow(0, 1, 2, p_index, p_two_ok_value) == HighsStatus::kOk);
  num_row++;
  num_nz += 2;
  checkDimensions();

  // Illegal col isn't added
  REQUIRE(h.addCol(0, 0, 1, 2, p_index, p_one_large_value) ==
          HighsStatus::kError);
  checkDimensions();

  // Legal col with small value adds one nonzero
  REQUIRE(h.addCol(0, 0, 1, 2, p_index, p_one_small_value) ==
          HighsStatus::kWarning);
  num_col++;
  num_nz++;
  checkDimensions();

  // Legal col with illegal bounds isn't added
  REQUIRE(h.addCol(0, inf, inf, 2, p_index, p_two_ok_value) ==
          HighsStatus::kError);
  checkDimensions();

  // Legal col with inconsistent bounds is added without warning
  REQUIRE(h.addCol(0, 1, 0, 2, p_index, p_two_ok_value) == HighsStatus::kOk);
  num_col++;
  num_nz += 2;
  checkDimensions();

  // Legal col with ok value adds two nonzeros
  REQUIRE(h.addCol(0, 0, 1, 2, p_index, p_two_ok_value) == HighsStatus::kOk);
  num_col++;
  num_nz += 2;
  checkDimensions();

  REQUIRE(h.run() == HighsStatus::kOk);
  REQUIRE(h.getModelStatus() == HighsModelStatus::kInfeasible);

  h.resetGlobalScheduler(true);
}

/*
#include <chrono>
TEST_CASE("issue-3476", "[highs_data]") {
  Highs h;
  //  h.setOptionValue("output_flag", dev_run);
  HighsInt num_col = 10;
  std::chrono::_V2::system_clock timer;
  double prev_tt0 = 1.0;
  double prev_tt1 = 1.0;
  for (;;) {
    double tt0 =
-std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    for (HighsInt iCol = 0; iCol < num_col; iCol++) h.addVar();
    tt0 +=
std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    printf("For num_col = %9d: %-32s time taken is %9.4f (ratio = %4.0f)\n",
           int(num_col), "addVar", tt0, tt0/prev_tt0);

    double tt1 =
-std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    for (HighsInt iCol = 0; iCol < num_col; iCol++)
       h.changeColIntegrality(iCol, HighsVarType::kContinuous);
    tt1 +=
std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    printf("For num_col = %9d: %-32s time taken is %9.4f (ratio = %4.0f)\n",
           int(num_col), "changeColIntegrality", tt1, tt1/prev_tt1);
    num_col *= 4;
    prev_tt0 = tt0;
    prev_tt1 = tt1;
    if (num_col > 20000000) break;
  }
}
*/
TEST_CASE("issue-3671", "[highs_data]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  double c = 1.0;
  double lb = 0.0;
  double ub = 10.0;
  h.addCols(1, &c, &lb, &ub, 0, nullptr, nullptr, nullptr);
  HighsInt* m = nullptr;
  REQUIRE(h.deleteCols(m) == HighsStatus::kError);
}

TEST_CASE("issue-3672", "[highs_data]") {
  Highs h;
  h.setOptionValue("output_flag", dev_run);

  double c = 1.0;
  double lb = 0.0;
  double ub = 10.0;
  h.addCols(1, &c, &lb, &ub, 0, nullptr, nullptr, nullptr);
  HighsInt* m = nullptr;
  REQUIRE(h.changeObjectiveSense(ObjSense(42)) == HighsStatus::kError);
}

// Dual steepest edge weights computed by a dual simplex solve can be
// carried over when rows are added with basic slacks (option
// "carry_over_dse_weights_when_adding_rows") instead of being
// recomputed at the next solve: the weights of the basic variables of
// the original rows remain valid when the basis is extended with
// basic slacks for the new rows, and the new rows are assigned unit
// weights. The optimal objectives must be identical with the option on
// and off; with the option on, the re-solves must not compute steepest
// edge weights (logged at detailed log level) and must log the
// carry-over
TEST_CASE("LP-add-rows-dse-weight-carryover", "[highs_test_lp_modification]") {
  // Base LP: min x + 2y s.t. x + y >= 2, 0 <= x, y <= 10
  // Optimum: x = 2, y = 0, objective 2
  //
  // Three rows are then added, one per re-solve, each cutting off the
  // previous optimum so that every re-solve is primal infeasible in
  // the warm basis and computes (or carries over) dual steepest edge
  // weights, with the objective strictly increasing:
  //   1. y >= 1          -> optimum x = 1, y = 1, objective 3
  //   2. x + y >= 3      -> optimum x = 2, y = 1, objective 4
  //   3. x + y >= 4      -> optimum x = 3, y = 1, objective 5
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 2;
  const HighsInt base_index[base_num_nz] = {0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0};
  const double base_row_lower = 2.0;
  const double base_row_upper = kHighsInf;

  const HighsInt num_add = 3;
  const double add_lower[num_add] = {1.0, 3.0, 4.0};
  const double add_upper[num_add] = {kHighsInf, kHighsInf, kHighsInf};
  const HighsInt add_num_nz[num_add] = {1, 2, 2};
  const HighsInt add_index[num_add][2] = {{1}, {0, 1}, {0, 1}};
  const double add_value[num_add][2] = {{1.0}, {1.0, 1.0}, {1.0, 1.0}};
  const double expected_objective[num_add] = {3.0, 4.0, 5.0};

  const double base_objective = 2.0;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file =
        "dse-weight-carryover-" + std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve so that the dual steepest edge
    // weights are computed by the first solve and the carry-over path
    // is genuinely exercised, and force dual steepest edge weights so
    // that the re-solves don't switch to Devex
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over)
      REQUIRE(highs.setOptionValue("carry_over_dse_weights_when_adding_rows",
                                   true) == HighsStatus::kOk);

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(base_row_lower, base_row_upper, base_num_nz,
                         base_index, base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    double objective;
    REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
            HighsStatus::kOk);
    REQUIRE(objective == base_objective);

    for (HighsInt k = 0; k < num_add; k++) {
      REQUIRE(highs.addRow(add_lower[k], add_upper[k], add_num_nz[k],
                           add_index[k], add_value[k]) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
              HighsStatus::kOk);
      REQUIRE(objective == expected_objective[k]);
      HighsInt num_dual_nz;
      REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
              HighsStatus::kOk);
      REQUIRE(num_dual_nz == 0);
    }

    // Analyse the log file, counting the solves that compute steepest
    // edge weights - logged at detailed level when a dual simplex
    // solve with a non-logical basis computes them - and the
    // carry-over messages. The first solve starts from a logical basis
    // so it sets up unit weights without computing steepest edge
    // weights; with the option off, every re-solve computes them, but
    // with the option on they are carried over
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("Carried over") != std::string::npos) num_carry_over++;
    }
    log_stream.close();
    if (use_carry_over) {
      // No re-solve computes the weights
      REQUIRE(num_dse_weight_computation == 0);
      // Every added row triggers a carry-over
      REQUIRE(num_carry_over == num_add);
    } else {
      // Every re-solve computes the weights anew
      REQUIRE(num_dse_weight_computation == num_add);
      REQUIRE(num_carry_over == 0);
    }
    std::remove(log_file.c_str());
  }
}
// Dual steepest edge weights can be carried over when columns are
// added even when the resident basis contains basic row slacks: the
// slack indices are shifted when the columns are appended, and the
// weights are identified with the shifted variables. Base LP:
//
//   min x + 2y s.t. x + y >= 4, x + y <= 10, 0 <= x, y <= 10
//   Optimum: x = 4, y = 0, objective 4, basis {x, s2} with the slack
//   of the row x + y <= 10 basic
//
// A column z: cost 0.5, entry in the row x + y >= 4, is then added:
// the optimum is z = 4, objective 2, basis {z, s2}, and the re-solve
// is dual infeasible in the warm basis so that (with the option off)
// steepest edge weights are computed. With the option on, the weights
// must be carried over - logged - and no weights computed, with
// identical optimal objectives
TEST_CASE("LP-add-cols-dse-weight-carryover-row-slack",
          "[highs_test_lp_modification]") {
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 4;
  const HighsInt base_index[base_num_nz] = {0, 1, 0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0, 1.0, 1.0};
  const double base_row_lower[2] = {4.0, -kHighsInf};
  const double base_row_upper[2] = {kHighsInf, 10.0};

  const double col_cost = 0.5;
  const double col_lower = 0.0;
  const double col_upper = 10.0;
  const HighsInt col_num_nz = 1;
  const HighsInt col_index[col_num_nz] = {0};
  const double col_value[col_num_nz] = {1.0};

  const double base_objective = 4.0;
  const double expected_objective = 2.0;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file = "dse-weight-carryover-cols-slack-" +
                                 std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve, and force dual steepest edge
    // weights so that the re-solve doesn't switch to Devex
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over)
      REQUIRE(highs.setOptionValue("carry_over_dse_weights_when_adding_cols",
                                   true) == HighsStatus::kOk);

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    const HighsInt base_starts[3] = {0, 2, 4};
    REQUIRE(highs.addRows(2, base_row_lower, base_row_upper, base_num_nz,
                          base_starts, base_index,
                          base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    double objective;
    REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
            HighsStatus::kOk);
    REQUIRE(objective == base_objective);
    // Check that a row slack is basic
    {
      const HighsBasis basis = highs.getBasis();
      HighsInt num_basic_slack = 0;
      for (HighsInt iRow = 0; iRow < 2; iRow++)
        if (basis.row_status[iRow] == HighsBasisStatus::kBasic)
          num_basic_slack++;
      REQUIRE(num_basic_slack == 1);
    }

    REQUIRE(highs.addCol(col_cost, col_lower, col_upper, col_num_nz, col_index,
                         col_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
            HighsStatus::kOk);
    REQUIRE(objective == expected_objective);
    HighsInt num_dual_nz;
    REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
            HighsStatus::kOk);
    REQUIRE(num_dual_nz == 0);

    // Analyse the log file, counting the solves that compute steepest
    // edge weights and the carry-over messages
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("HEkk::addCols: Carried over") != std::string::npos)
        num_carry_over++;
    }
    log_stream.close();
    if (use_carry_over) {
      // The weights are carried over, so no solve computes them
      REQUIRE(num_dse_weight_computation == 0);
      REQUIRE(num_carry_over == 1);
    } else {
      // The re-solve computes the weights anew
      REQUIRE(num_dse_weight_computation == 1);
      REQUIRE(num_carry_over == 0);
    }
    std::remove(log_file.c_str());
  }
}

// Dual steepest edge weights computed by a dual simplex solve can be
// carried over when columns are added (option
// "carry_over_dse_weights_when_adding_cols") instead of being
// recomputed at the next solve: the new columns are nonbasic, so the
// basis - and the weights of its basic variables - are unchanged. The
// optimal objectives must be identical with the option on and off;
// with the option on, the re-solves must not compute steepest edge
// weights (logged at detailed log level) and must log the carry-over
TEST_CASE("LP-add-cols-dse-weight-carryover", "[highs_test_lp_modification]") {
  // Base LP: min x + 2y s.t. x + y >= 2, 0 <= x, y <= 10
  // Optimum: x = 2, y = 0, objective 2
  //
  // Two columns are then added, one per re-solve, each cheaper than
  // the activity of the current optimum, so that the current basis is
  // dual infeasible in the re-solve and (with the option off) steepest
  // edge weights are computed:
  //   1. z1: cost 0.5, x + y + z1 >= 2 -> optimum z1 = 2, objective 1
  //   2. z2: cost 0.25, x + y + z1 + z2 >= 2 -> optimum z2 = 2,
  //      objective 0.5
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 2;
  const HighsInt base_index[base_num_nz] = {0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0};
  const double base_row_lower = 2.0;
  const double base_row_upper = kHighsInf;

  const HighsInt num_add = 2;
  const double add_cost[num_add] = {0.5, 0.25};
  const double add_lower[num_add] = {0.0, 0.0};
  const double add_upper[num_add] = {10.0, 10.0};
  const HighsInt add_num_nz[num_add] = {1, 1};
  const HighsInt add_index[num_add][1] = {{0}, {0}};
  const double add_value[num_add][1] = {{1.0}, {1.0}};
  const double expected_objective[num_add] = {1.0, 0.5};

  const double base_objective = 2.0;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file = "dse-weight-carryover-cols-" +
                                 std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve so that the dual steepest edge
    // weights are computed by the re-solves and the carry-over path is
    // genuinely exercised, and force dual steepest edge weights so
    // that the re-solves don't switch to Devex
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over)
      REQUIRE(highs.setOptionValue("carry_over_dse_weights_when_adding_cols",
                                   true) == HighsStatus::kOk);

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(base_row_lower, base_row_upper, base_num_nz,
                         base_index, base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    double objective;
    REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
            HighsStatus::kOk);
    REQUIRE(objective == base_objective);

    for (HighsInt k = 0; k < num_add; k++) {
      REQUIRE(highs.addCol(add_cost[k], add_lower[k], add_upper[k],
                           add_num_nz[k], add_index[k],
                           add_value[k]) == HighsStatus::kOk);
      REQUIRE(highs.run() == HighsStatus::kOk);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
              HighsStatus::kOk);
      REQUIRE(objective == expected_objective[k]);
      HighsInt num_dual_nz;
      REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
              HighsStatus::kOk);
      REQUIRE(num_dual_nz == 0);
    }

    // Analyse the log file, counting the solves that compute steepest
    // edge weights - logged at detailed level when a dual simplex
    // solve with a non-logical basis computes them - and the
    // carry-over messages. The first solve starts from a logical basis
    // so it sets up unit weights without computing steepest edge
    // weights; with the option off, every re-solve computes them, but
    // with the option on they are carried over
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("HEkk::addCols: Carried over") != std::string::npos)
        num_carry_over++;
    }
    log_stream.close();
    if (use_carry_over) {
      // No re-solve computes the weights
      REQUIRE(num_dse_weight_computation == 0);
      // Every added column triggers a carry-over
      REQUIRE(num_carry_over == num_add);
    } else {
      // Every re-solve computes the weights anew
      REQUIRE(num_dse_weight_computation == num_add);
      REQUIRE(num_carry_over == 0);
    }
    std::remove(log_file.c_str());
  }
}

// Dual steepest edge weights computed by a dual simplex solve can be
// carried over when a basis is set that has the same basic variables
// as the resident basis (option
// "carry_over_dse_weights_when_setting_identical_basis") instead of
// being invalidated: setting a basis only invalidates the simplex
// basis artifacts, and the weights of the basic variables remain
// valid. The optimal objectives must be identical with the option on
// and off; with the option on, the carry-over must be logged, and a
// re-solve that runs the dual simplex from the identical basis must
// not compute steepest edge weights (logged at detailed log level),
// whereas with the option off they are invalidated and computed
TEST_CASE("LP-set-basis-identical-dse-weight-carryover",
          "[highs_test_lp_modification]") {
  // Base LP: min x + 2y s.t. x + y >= 2, 0 <= x, y <= 10
  // Optimum: x = 2, y = 0, objective 2
  //
  // After solving and adding the row y >= 1 - with the option
  // "carry_over_dse_weights_when_adding_rows" off so that this solve
  // computes genuine dual steepest edge weights - the optimum is
  // x = 1, y = 1, objective 3, and the optimal basis {x, y} is saved.
  // Setting the saved basis and re-solving without modifying the LP
  // leaves the optimum unchanged, and changing the costs to 4x + y -
  // so that the optimum moves to x = 0, y = 2, objective 2, making
  // the saved basis dual infeasible - and setting the saved basis
  // again before re-solving exercises the dual simplex from the
  // identical basis
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 2;
  const HighsInt base_index[base_num_nz] = {0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0};
  const double base_row_lower = 2.0;
  const double base_row_upper = kHighsInf;

  const double add_row_lower = 1.0;
  const double add_row_upper = kHighsInf;
  const HighsInt add_num_nz = 1;
  const HighsInt add_index[add_num_nz] = {1};
  const double add_value[add_num_nz] = {1.0};

  const double objective_before_cost_change = 3.0;
  const double objective_after_cost_change = 2.0;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file = "dse-weight-carryover-basis-" +
                                 std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve, and force dual steepest edge
    // weights so that the re-solve from the identical basis uses them
    // rather than Devex when they are carried over
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over)
      REQUIRE(highs.setOptionValue(
                  "carry_over_dse_weights_when_setting_identical_basis",
                  true) == HighsStatus::kOk);

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(base_row_lower, base_row_upper, base_num_nz,
                         base_index, base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    // Adding the row y >= 1 cuts off the optimum, so the re-solve
    // computes genuine dual steepest edge weights - the option
    // "carry_over_dse_weights_when_adding_rows" is off
    REQUIRE(highs.addRow(add_row_lower, add_row_upper, add_num_nz, add_index,
                         add_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    double objective;
    auto check_objective = [&](const double expected_objective) {
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
              HighsStatus::kOk);
      REQUIRE(objective == expected_objective);
      HighsInt num_dual_nz;
      REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
              HighsStatus::kOk);
      REQUIRE(num_dual_nz == 0);
    };
    check_objective(objective_before_cost_change);
    // Save the optimal basis {x, y}
    const HighsBasis saved_basis = highs.getBasis();
    // Set the identical basis and re-solve without modifying the LP
    REQUIRE(highs.setBasis(saved_basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(objective_before_cost_change);
    // Change the costs so that the saved basis is dual infeasible,
    // set the saved basis again - identical to the resident basis -
    // and re-solve
    const HighsInt change_index[base_num_col] = {0, 1};
    const double change_cost[base_num_col] = {4.0, 1.0};
    REQUIRE(highs.changeColsCost(base_num_col, change_index, change_cost) ==
            HighsStatus::kOk);
    REQUIRE(highs.setBasis(saved_basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(objective_after_cost_change);

    // Analyse the log file, counting the solves that compute steepest
    // edge weights - logged at detailed level when a dual simplex
    // solve with a non-logical basis computes them - and the
    // carry-over messages. The solve after adding the row computes the
    // weights; with the option on, setting the identical basis carries
    // them over - twice - so the re-solve after changing the costs
    // uses them rather than computing them, but with the option off
    // setting the basis invalidates them, so that re-solve computes
    // them again
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("Highs::setBasis: Carry over") != std::string::npos)
        num_carry_over++;
    }
    log_stream.close();
    if (use_carry_over) {
      // Weights are computed once - when the row is added - and
      // carried over whenever the identical basis is set
      REQUIRE(num_dse_weight_computation == 1);
      REQUIRE(num_carry_over == 2);
    } else {
      // Setting the basis invalidates the weights, so they are
      // computed when the row is added and at the re-solve after
      // changing the costs
      REQUIRE(num_dse_weight_computation == 2);
      REQUIRE(num_carry_over == 0);
    }
    std::remove(log_file.c_str());
  }
}

// When a basis is set through the C API, or otherwise marked alien,
// it is accommodated - checked for rank deficiency and possibly
// modified - before it is used, but when the accommodation leaves the
// basic variables unchanged, the dual steepest edge weights can still
// be carried over (option
// "carry_over_dse_weights_when_setting_identical_basis"): the resident
// weights were computed for the same basic variables that the next
// solve will use. The optimal objectives must be identical with the
// option on and off; with the option on, the carry-over must be
// logged, and a re-solve that runs the dual simplex from the identical
// basis must not compute steepest edge weights, whereas with the
// option off they are invalidated and computed
TEST_CASE("LP-set-basis-alien-identical-dse-weight-carryover",
          "[highs_test_lp_modification]") {
  // Base LP: min x + 2y s.t. x + y >= 2, 0 <= x, y <= 10
  // Optimum: x = 2, y = 0, objective 2
  //
  // After solving and adding the row y >= 1 - with the option
  // "carry_over_dse_weights_when_adding_rows" off so that this solve
  // computes genuine dual steepest edge weights - the optimum is
  // x = 1, y = 1, objective 3, and the optimal basis {x, y} is saved
  // and set again marked alien, as the C API does. Re-solving without
  // modifying the LP leaves the optimum unchanged, and changing the
  // costs to 4x + y - so that the optimum moves to x = 0, y = 2,
  // objective 2, making the saved basis dual infeasible - and setting
  // the saved alien basis again before re-solving exercises the dual
  // simplex from the identical basis
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 2;
  const HighsInt base_index[base_num_nz] = {0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0};
  const double base_row_lower = 2.0;
  const double base_row_upper = kHighsInf;

  const double add_row_lower = 1.0;
  const double add_row_upper = kHighsInf;
  const HighsInt add_num_nz = 1;
  const HighsInt add_index[add_num_nz] = {1};
  const double add_value[add_num_nz] = {1.0};

  const double objective_before_cost_change = 3.0;
  const double objective_after_cost_change = 2.0;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file = "dse-weight-carryover-basis-alien-" +
                                 std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve, and force dual steepest edge
    // weights so that the re-solve from the identical basis uses them
    // rather than Devex when they are carried over
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over)
      REQUIRE(highs.setOptionValue(
                  "carry_over_dse_weights_when_setting_identical_basis",
                  true) == HighsStatus::kOk);

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(base_row_lower, base_row_upper, base_num_nz,
                         base_index, base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    // Adding the row y >= 1 cuts off the optimum, so the re-solve
    // computes genuine dual steepest edge weights - the option
    // "carry_over_dse_weights_when_adding_rows" is off
    REQUIRE(highs.addRow(add_row_lower, add_row_upper, add_num_nz, add_index,
                         add_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    double objective;
    auto check_objective = [&](const double expected_objective) {
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
              HighsStatus::kOk);
      REQUIRE(objective == expected_objective);
      HighsInt num_dual_nz;
      REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
              HighsStatus::kOk);
      REQUIRE(num_dual_nz == 0);
    };
    check_objective(objective_before_cost_change);
    // Save the optimal basis {x, y} and set it again marked alien, as
    // the C API does
    HighsBasis alien_basis = highs.getBasis();
    alien_basis.alien = true;
    REQUIRE(highs.setBasis(alien_basis) == HighsStatus::kOk);
    // Re-solve without modifying the LP
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(objective_before_cost_change);
    // Change the costs so that the saved basis is dual infeasible, set
    // the saved alien basis again - identical to the resident basis -
    // and re-solve
    const HighsInt change_index[base_num_col] = {0, 1};
    const double change_cost[base_num_col] = {4.0, 1.0};
    REQUIRE(highs.changeColsCost(base_num_col, change_index, change_cost) ==
            HighsStatus::kOk);
    REQUIRE(highs.setBasis(alien_basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(objective_after_cost_change);

    // Analyse the log file, counting the solves that compute steepest
    // edge weights and the carry-over messages. The solve after adding
    // the row computes the weights; with the option on, setting the
    // identical alien basis carries them over - twice - so the re-solve
    // after changing the costs uses them rather than computing them,
    // but with the option off setting the basis invalidates them, so
    // that re-solve computes them again
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("Highs::setBasis: Carry over") != std::string::npos)
        num_carry_over++;
    }
    log_stream.close();
    if (use_carry_over) {
      // Weights are computed once - when the row is added - and carried
      // over whenever the identical alien basis is set
      REQUIRE(num_dse_weight_computation == 1);
      REQUIRE(num_carry_over == 2);
    } else {
      // Setting the basis invalidates the weights, so they are
      // computed when the row is added and at the re-solve after
      // changing the costs
      REQUIRE(num_dse_weight_computation == 2);
      REQUIRE(num_carry_over == 0);
    }
    std::remove(log_file.c_str());
  }
}

// Setting a basis with basic variables that differ from the resident
// basis must invalidate the dual steepest edge weights as before, even
// with the option "carry_over_dse_weights_when_setting_identical_basis"
// on: the carry-over is only for an identical basis, and a re-solve
// that runs the dual simplex from the different basis must compute the
// weights anew (logged at detailed log level)
TEST_CASE("LP-set-basis-different-dse-weight-invalidation",
          "[highs_test_lp_modification]") {
  // Base LP: min x + 2y s.t. x + y >= 2, 0 <= x, y <= 10
  // Optimum: x = 2, y = 0, objective 2
  //
  // After solving and adding the row y >= 1 - with the option
  // "carry_over_dse_weights_when_adding_rows" off so that this solve
  // computes genuine dual steepest edge weights - the optimum is
  // x = 1, y = 1, objective 3, and the optimal basis {x, y} is saved.
  // The costs are then changed to 4x + y so that the optimum moves to
  // x = 0, y = 2, objective 2, with basis {y, s2} - different from the
  // saved basis - and setting the saved basis must invalidate the
  // weights resident for {y, s2} without logging a carry-over, so that
  // a further change of the costs to x + 0.5y - making the saved basis
  // dual infeasible - yields a re-solve that computes the weights
  // again, in both arms
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 2;
  const HighsInt base_index[base_num_nz] = {0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0};
  const double base_row_lower = 2.0;
  const double base_row_upper = kHighsInf;

  const double add_row_lower = 1.0;
  const double add_row_upper = kHighsInf;
  const HighsInt add_num_nz = 1;
  const HighsInt add_index[add_num_nz] = {1};
  const double add_value[add_num_nz] = {1.0};

  const double objective_before_cost_change = 3.0;
  const double objective_middle = 2.0;
  const double objective_final = 1.0;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file = "dse-weight-invalidation-basis-" +
                                 std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve, and force dual steepest edge
    // weights
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over)
      REQUIRE(highs.setOptionValue(
                  "carry_over_dse_weights_when_setting_identical_basis",
                  true) == HighsStatus::kOk);

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(base_row_lower, base_row_upper, base_num_nz,
                         base_index, base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.addRow(add_row_lower, add_row_upper, add_num_nz, add_index,
                         add_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    double objective;
    auto check_objective = [&](const double expected_objective) {
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
              HighsStatus::kOk);
      REQUIRE(objective == expected_objective);
      HighsInt num_dual_nz;
      REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
              HighsStatus::kOk);
      REQUIRE(num_dual_nz == 0);
    };
    check_objective(objective_before_cost_change);
    // Save the optimal basis {x, y}
    const HighsBasis saved_basis = highs.getBasis();
    // Change the costs to 4x + y so that the optimum moves to x = 0,
    // y = 2 with a different basis {y, s2}
    const HighsInt change_index[base_num_col] = {0, 1};
    const double change_cost[base_num_col] = {4.0, 1.0};
    REQUIRE(highs.changeColsCost(base_num_col, change_index, change_cost) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(objective_middle);
    // Set the saved basis {x, y}, different from the resident basis
    // {y, s2}
    REQUIRE(highs.setBasis(saved_basis) == HighsStatus::kOk);
    // Change the costs to x + 0.5y so that the saved basis is dual
    // infeasible, and re-solve
    const double final_cost[base_num_col] = {1.0, 0.5};
    REQUIRE(highs.changeColsCost(base_num_col, change_index, final_cost) ==
            HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(objective_final);

    // Analyse the log file, counting the solves that compute steepest
    // edge weights - logged at detailed level - and the carry-over
    // messages. Weights are computed when the row is added; changing
    // the costs to 4x + y leaves them valid - the basis {x, y} being
    // unchanged - so the re-solve uses and updates them without
    // computing them; setting the different basis must not carry the
    // weights over - irrespective of the option - so the re-solve
    // after changing the costs to x + 0.5y computes them again. The
    // resident basis {y, s2} has a row slack basic and the saved basis
    // {x, y} does not, so the bases are different even though both
    // have x and y basic in the column status
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("Highs::setBasis: Carry over") != std::string::npos)
        num_carry_over++;
    }
    log_stream.close();
    REQUIRE(num_dse_weight_computation == 2);
    REQUIRE(num_carry_over == 0);
    std::remove(log_file.c_str());
  }
}

// Dual steepest edge weight carry-over when adding rows, when adding
// columns and when setting an identical basis - options
// "carry_over_dse_weights_when_adding_rows",
// "carry_over_dse_weights_when_adding_cols" and
// "carry_over_dse_weights_when_setting_identical_basis" - can be
// combined in a sequence of modifications. The optimal objectives must
// be identical with the options on and off, and with the options on,
// every carry-over must be logged and no steepest edge weights
// computed, except when a basis different from the resident basis is
// set, invalidating the weights as before
TEST_CASE("LP-dse-weight-carryover-mixed-modifications",
          "[highs_test_lp_modification]") {
  // Base LP: min x + 2y s.t. x + y >= 2, 0 <= x, y <= 10
  // Optimum: x = 2, y = 0, objective 2
  //
  // 1. Add row y >= 1, re-solve: optimum x = 1, y = 1, objective 3
  // 2. Add column z: cost 3, y + z >= 1, re-solve: z is nonbasic with
  //    positive reduced cost, so the optimum is unchanged
  // 3. Set the optimal basis - {x, y} - again, re-solve: unchanged
  // 4. Add row x + y >= 4, re-solve: optimum x = 3, y = 1,
  //    objective 5, basis {x, y, s1}
  // 5. Change the cost of y to 0.1, re-solve: optimum x = 0, y = 4,
  //    objective 0.4, basis {y, s1, s2} - different from the basis
  //    saved after step 4
  // 6. Set the basis saved after step 4 - {x, y, s1} - different from
  //    the resident basis, change the lower bound of x to 5 so that
  //    the saved basis is dual infeasible, and re-solve: objective
  //    5.1, with the weights invalidated and recomputed even with the
  //    options on
  const HighsInt base_num_col = 2;
  const double base_cost[base_num_col] = {1.0, 2.0};
  const double base_lower[base_num_col] = {0.0, 0.0};
  const double base_upper[base_num_col] = {10.0, 10.0};
  const HighsInt base_num_nz = 2;
  const HighsInt base_index[base_num_nz] = {0, 1};
  const double base_value[base_num_nz] = {1.0, 1.0};
  const double base_row_lower = 2.0;
  const double base_row_upper = kHighsInf;

  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    const std::string log_file = "dse-weight-carryover-mixed-" +
                                 std::to_string(int(use_carry_over)) + ".log";
    // The log file is appended to, so remove any file from a previous
    // run
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    // Log the computation of steepest edge weights at detailed level
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    // Force simplex with no presolve, and force dual steepest edge
    // weights
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_dual_edge_weight_strategy",
                                 kSimplexEdgeWeightStrategySteepestEdge) ==
            HighsStatus::kOk);
    if (use_carry_over) {
      REQUIRE(highs.setOptionValue("carry_over_dse_weights_when_adding_rows",
                                   true) == HighsStatus::kOk);
      REQUIRE(highs.setOptionValue("carry_over_dse_weights_when_adding_cols",
                                   true) == HighsStatus::kOk);
      REQUIRE(highs.setOptionValue(
                  "carry_over_dse_weights_when_setting_identical_basis",
                  true) == HighsStatus::kOk);
    }

    REQUIRE(highs.addCols(base_num_col, base_cost, base_lower, base_upper, 0,
                          nullptr, nullptr, nullptr) == HighsStatus::kOk);
    REQUIRE(highs.addRow(base_row_lower, base_row_upper, base_num_nz,
                         base_index, base_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);

    double objective;
    auto check_objective = [&](const double expected_objective) {
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(highs.getInfoValue("objective_function_value", objective) ==
              HighsStatus::kOk);
      REQUIRE(objective == expected_objective);
      HighsInt num_dual_nz;
      REQUIRE(highs.getInfoValue("num_dual_infeasibilities", num_dual_nz) ==
              HighsStatus::kOk);
      REQUIRE(num_dual_nz == 0);
    };

    // 1. Add row y >= 1 and re-solve
    const double row1_lower = 1.0;
    const double row1_upper = kHighsInf;
    const HighsInt row1_num_nz = 1;
    const HighsInt row1_index[row1_num_nz] = {1};
    const double row1_value[row1_num_nz] = {1.0};
    REQUIRE(highs.addRow(row1_lower, row1_upper, row1_num_nz, row1_index,
                         row1_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(3.0);

    // 2. Add column z: cost 3, entry in the row y >= 1, and re-solve
    const double col2_cost = 3.0;
    const double col2_lower = 0.0;
    const double col2_upper = 10.0;
    const HighsInt col2_num_nz = 1;
    const HighsInt col2_index[col2_num_nz] = {1};
    const double col2_value[col2_num_nz] = {1.0};
    REQUIRE(highs.addCol(col2_cost, col2_lower, col2_upper, col2_num_nz,
                         col2_index, col2_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(3.0);

    // 3. Set the optimal basis - {x, y} - again and re-solve
    const HighsBasis identical_basis = highs.getBasis();
    REQUIRE(highs.setBasis(identical_basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(3.0);

    // 4. Add row x + y >= 4 and re-solve
    const double row4_lower = 4.0;
    const double row4_upper = kHighsInf;
    const HighsInt row4_num_nz = 2;
    const HighsInt row4_index[row4_num_nz] = {0, 1};
    const double row4_value[row4_num_nz] = {1.0, 1.0};
    REQUIRE(highs.addRow(row4_lower, row4_upper, row4_num_nz, row4_index,
                         row4_value) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(5.0);
    // Save the optimal basis {x, y, s1}
    const HighsBasis saved_basis = highs.getBasis();

    // 5. Change the cost of y to 0.1 and re-solve
    const HighsInt change_index = 1;
    const double change_cost = 0.1;
    REQUIRE(highs.changeColCost(change_index, change_cost) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(0.4);

    // 6. Set the basis saved after step 4 - {x, y, s1} - different
    // from the resident basis {y, s1, s2}, change the lower bound of x
    // to 5 so that the saved basis is dual infeasible, and re-solve
    REQUIRE(highs.setBasis(saved_basis) == HighsStatus::kOk);
    REQUIRE(highs.changeColBounds(0, 5.0, 10.0) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    check_objective(5.1);

    // Analyse the log file, counting the solves that compute steepest
    // edge weights - logged at detailed level - and the carry-over
    // messages. The first solve starts from a logical basis so it sets
    // up unit weights without computing steepest edge weights
    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_dse_weight_computation = 0;
    HighsInt num_row_carry_over = 0;
    HighsInt num_col_carry_over = 0;
    HighsInt num_basis_carry_over = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find("so compute steepest edge weights") != std::string::npos)
        num_dse_weight_computation++;
      if (line.find("HEkk::addRows: Carried over") != std::string::npos)
        num_row_carry_over++;
      if (line.find("HEkk::addCols: Carried over") != std::string::npos)
        num_col_carry_over++;
      if (line.find("Highs::setBasis: Carry over") != std::string::npos)
        num_basis_carry_over++;
    }
    log_stream.close();
    if (use_carry_over) {
      // Weights are carried over when the two rows and the column are
      // added, and when the identical basis is set, so they are never
      // computed; setting the different basis at the end invalidates
      // them without logging a carry-over, and they are computed at
      // the final re-solve
      REQUIRE(num_row_carry_over == 2);
      REQUIRE(num_col_carry_over == 1);
      REQUIRE(num_basis_carry_over == 1);
      REQUIRE(num_dse_weight_computation == 1);
    } else {
      REQUIRE(num_row_carry_over == 0);
      REQUIRE(num_col_carry_over == 0);
      REQUIRE(num_basis_carry_over == 0);
      // Weights are computed when the first row and the row x + y >= 4
      // are added - the warm basis being primal infeasible - and when
      // the different basis is set at the end
      REQUIRE(num_dse_weight_computation == 3);
    }
    std::remove(log_file.c_str());
  }
}

// Dual steepest edge weights can be carried over when rows with basic
// slacks are deleted (option "carry_over_dse_weights_when_deleting_rows"):
// the weights of the remaining basic variables are unchanged, and
// setting the same basis afterwards keeps them (option
// "carry_over_dse_weights_when_setting_identical_basis"), as the MIP
// solver does when it removes inactive cuts. The carried weights must
// equal the weights computed from scratch for the reduced LP and basis
TEST_CASE("LP-delete-rows-dse-weight-carryover",
          "[highs_test_lp_modification]") {
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/adlittle.mps";
  auto setOptions = [](Highs& highs) {
    highs.setOptionValue("output_flag", dev_run);
    highs.setOptionValue("solver", kSimplexString);
    highs.setOptionValue("presolve", kHighsOffString);
    // Weights are norms in the scaled space: no scaling, so that the
    // reduced LP has the same (unit) scaling
    highs.setOptionValue("simplex_scale_strategy", kSimplexScaleStrategyOff);
    highs.setOptionValue("simplex_strategy", kSimplexStrategyDual);
    highs.setOptionValue("simplex_dual_edge_weight_strategy",
                         kSimplexEdgeWeightStrategySteepestEdge);
  };
  // Weights of the basic variables, keyed by variable (rows as
  // num_col + row)
  auto weightOfVariable = [](const HighsInt num_col,
                             const std::vector<HighsInt>& basic_variables,
                             const double* weights) {
    std::map<HighsInt, double> weight;
    for (size_t i = 0; i < basic_variables.size(); i++) {
      const HighsInt var = basic_variables[i];
      weight[var >= 0 ? var : num_col - var - 1] = weights[i];
    }
    return weight;
  };
  for (HighsInt use_carry_over = 0; use_carry_over < 2; use_carry_over++) {
    Highs highs;
    setOptions(highs);
    REQUIRE(highs.setOptionValue("carry_over_dse_weights_when_deleting_rows",
                                 bool(use_carry_over)) == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue(
                "carry_over_dse_weights_when_setting_identical_basis",
                bool(use_carry_over)) == HighsStatus::kOk);
    REQUIRE(highs.readModel(model_file) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    const double objective = highs.getInfo().objective_function_value;
    REQUIRE(highs.getDualEdgeWeights() != nullptr);

    // Delete the rows whose slack is basic, as the MIP solver removes
    // inactive cuts: delete by mask, then set the reduced basis
    const HighsInt num_col = highs.getNumCol();
    const HighsInt num_row = highs.getNumRow();
    HighsBasis basis = highs.getBasis();
    std::vector<HighsInt> mask(num_row, 0);
    HighsInt num_delete = 0;
    for (HighsInt iRow = 0; iRow < num_row; iRow++)
      if (basis.row_status[iRow] == HighsBasisStatus::kBasic &&
          num_delete < num_row / 4) {
        mask[iRow] = 1;
        num_delete++;
      }
    REQUIRE(num_delete > 0);
    // deleteRows overwrites the mask with the new row indices
    const std::vector<HighsInt> deleted = mask;
    REQUIRE(highs.deleteRows(mask.data()) == HighsStatus::kOk);
    HighsInt new_row = 0;
    for (HighsInt iRow = 0; iRow < num_row; iRow++)
      if (!deleted[iRow]) basis.row_status[new_row++] = basis.row_status[iRow];
    basis.row_status.resize(new_row);
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);

    const double* carried = highs.getDualEdgeWeights();
    if (!use_carry_over) {
      // Without the options the weights are discarded
      REQUIRE(carried == nullptr);
    } else {
      REQUIRE(carried != nullptr);
      // The carried weights are in the order in which the next solve
      // forms the basis: basic columns, then basic rows
      std::vector<HighsInt> carried_basic;
      for (HighsInt iCol = 0; iCol < num_col; iCol++)
        if (basis.col_status[iCol] == HighsBasisStatus::kBasic)
          carried_basic.push_back(iCol);
      for (HighsInt iRow = 0; iRow < new_row; iRow++)
        if (basis.row_status[iRow] == HighsBasisStatus::kBasic)
          carried_basic.push_back(-iRow - 1);
      REQUIRE(HighsInt(carried_basic.size()) == new_row);
      const std::map<HighsInt, double> carried_weight =
          weightOfVariable(num_col, carried_basic, carried);

      // The weights of the reduced LP and basis, from scratch
      Highs fresh;
      setOptions(fresh);
      REQUIRE(fresh.passModel(highs.getLp()) == HighsStatus::kOk);
      REQUIRE(fresh.setBasis(basis) == HighsStatus::kOk);
      REQUIRE(fresh.run() == HighsStatus::kOk);
      REQUIRE(fresh.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(fresh.getInfo().simplex_iteration_count == 0);
      std::vector<HighsInt> fresh_basic(new_row);
      REQUIRE(fresh.getBasicVariables(fresh_basic.data()) == HighsStatus::kOk);
      // Exact weights: squared norms of the rows of the basis inverse
      std::vector<double> exact(new_row);
      std::vector<double> inverse_row(new_row);
      for (HighsInt i = 0; i < new_row; i++) {
        REQUIRE(fresh.getBasisInverseRow(i, inverse_row.data()) ==
                HighsStatus::kOk);
        exact[i] = 0;
        for (const double v : inverse_row) exact[i] += v * v;
      }
      const std::map<HighsInt, double> fresh_weight =
          weightOfVariable(num_col, fresh_basic, exact.data());
      REQUIRE(fresh_weight.size() == carried_weight.size());
      for (const auto& entry : fresh_weight) {
        REQUIRE(carried_weight.count(entry.first) == 1);
        REQUIRE(std::fabs(carried_weight.at(entry.first) - entry.second) <=
                1e-8 * std::max(1.0, entry.second));
      }
    }
    // The reduced LP has the same optimum, reached without iterations
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().simplex_iteration_count == 0);
    REQUIRE(std::fabs(highs.getInfo().objective_function_value - objective) <=
            1e-9 * std::max(1.0, std::fabs(objective)));
  }
}

// 25fv47 with an objective cut that cuts off its optimum, and the optimal
// basis of 25fv47 with the cut row basic: dual feasible, but far from primal
// feasible. Returns the optimal objective of the LP with the cut
static double advancedBasisLp(HighsLp& lp, HighsBasis& basis) {
  const std::string model_file =
      std::string(HIGHS_DIR) + "/check/instances/25fv47.mps";
  Highs base;
  base.setOptionValue("output_flag", dev_run);
  REQUIRE(base.readModel(model_file) != HighsStatus::kError);
  REQUIRE(base.run() == HighsStatus::kOk);
  REQUIRE(base.getModelStatus() == HighsModelStatus::kOptimal);
  const double base_objective = base.getInfo().objective_function_value;
  basis = base.getBasis();
  REQUIRE(basis.valid);
  lp = base.getLp();
  // Objective cut c^T x >= base_objective + delta (25fv47 minimizes)
  REQUIRE(lp.sense_ == ObjSense::kMinimize);
  const double delta = 1e-2 * std::max(1.0, std::fabs(base_objective));
  std::vector<HighsInt> cut_index;
  std::vector<double> cut_value;
  for (HighsInt iCol = 0; iCol < lp.num_col_; iCol++) {
    if (lp.col_cost_[iCol] == 0) continue;
    cut_index.push_back(iCol);
    cut_value.push_back(lp.col_cost_[iCol]);
  }
  REQUIRE(!cut_index.empty());
  Highs cut_lp;
  cut_lp.setOptionValue("output_flag", dev_run);
  REQUIRE(cut_lp.passModel(lp) == HighsStatus::kOk);
  REQUIRE(cut_lp.addRow(base_objective - lp.offset_ + delta, kHighsInf,
                        HighsInt(cut_index.size()), cut_index.data(),
                        cut_value.data()) == HighsStatus::kOk);
  lp = cut_lp.getLp();
  REQUIRE(cut_lp.run() == HighsStatus::kOk);
  REQUIRE(cut_lp.getModelStatus() == HighsModelStatus::kOptimal);
  const double cold_objective = cut_lp.getInfo().objective_function_value;
  REQUIRE(cold_objective >= base_objective + 0.5 * delta);
  basis.row_status.push_back(HighsBasisStatus::kBasic);
  return cold_objective;
}

// The initial dual steepest edge weights of a dual simplex solve from
// an advanced (non-logical) basis set on a freshly passed LP (option
// "dual_steepest_edge_initial_weights"): computed exactly - one BTRAN
// per row, the default - or replaced by unit weights or by Devex. The
// LP is 25fv47 with an objective cut that cuts off its optimum, and
// the advanced basis is the optimal basis of 25fv47 with the cut row
// basic, so the basis is dual feasible but far from primal feasible
// (not near-optimal, which would select Devex anyway). Every choice
// must reach the optimum of the cold solve, and the log (detailed
// level) must name the choice made
TEST_CASE("LP-dse-initial-weights-advanced-basis",
          "[highs_test_lp_modification]") {
  HighsLp lp;
  HighsBasis basis;
  const double cold_objective = advancedBasisLp(lp, basis);

  const std::vector<std::string> expected_log = {
      "Basis is not logical, so compute steepest edge weights",
      "Basis is not logical, so use unit initial steepest edge weights",
      "Basis is not logical, so use Devex rather than compute steepest edge "
      "weights (dual_steepest_edge_initial_weights)"};
  for (HighsInt initial_weights = kDualSteepestEdgeInitialWeightsMin;
       initial_weights <= kDualSteepestEdgeInitialWeightsMax;
       initial_weights++) {
    const std::string log_file =
        "dse-initial-weights-" + std::to_string(int(initial_weights)) + ".log";
    std::remove(log_file.c_str());
    Highs highs;
    highs.setOptionValue("output_flag", true);
    highs.setOptionValue("log_to_console", dev_run);
    highs.setOptionValue("log_file", log_file);
    highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
    REQUIRE(highs.setOptionValue("solver", "simplex") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("presolve", "off") == HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("simplex_strategy", kSimplexStrategyDual) ==
            HighsStatus::kOk);
    REQUIRE(highs.setOptionValue("dual_steepest_edge_initial_weights",
                                 initial_weights) == HighsStatus::kOk);
    REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
    REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
    REQUIRE(highs.run() == HighsStatus::kOk);
    REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
    REQUIRE(highs.getInfo().simplex_iteration_count > 0);
    const double objective = highs.getInfo().objective_function_value;
    REQUIRE(std::fabs(objective - cold_objective) <=
            1e-8 * std::max(1.0, std::fabs(cold_objective)));

    std::ifstream log_stream(log_file);
    REQUIRE(log_stream.is_open());
    HighsInt num_expected = 0;
    HighsInt num_exact = 0;
    std::string line;
    while (std::getline(log_stream, line)) {
      if (line.find(expected_log[initial_weights]) != std::string::npos)
        num_expected++;
      if (line.find(expected_log[0]) != std::string::npos) num_exact++;
    }
    log_stream.close();
    REQUIRE(num_expected == 1);
    // Only the exact choice computes the weights
    REQUIRE(num_exact == (initial_weights == 0 ? 1 : 0));
    std::remove(log_file.c_str());
  }
  // Values outside 0..2 are rejected
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("dual_steepest_edge_initial_weights",
                               kDualSteepestEdgeInitialWeightsMax + 1) ==
          HighsStatus::kError);
  HighsInt value = -1;
  REQUIRE(highs.getOptionValue("dual_steepest_edge_initial_weights", value) ==
          HighsStatus::kOk);
  REQUIRE(value == kDualSteepestEdgeInitialWeightsExact);
}

// Solve with the dual simplex method from an advanced basis, returning how
// many exact initial dual steepest edge weights were computed before a limit,
// or -1 if no limit was reached. With wait_for_time_limit, the time limit
// passes once the solver says that it will compute the weights
static HighsInt numExactInitialWeights(Highs& highs, const HighsLp& lp,
                                       const HighsBasis& basis,
                                       const bool wait_for_time_limit,
                                       bool& compute_weights) {
  highs.setOptionValue("output_flag", true);
  highs.setOptionValue("log_to_console", dev_run);
  highs.setOptionValue("log_dev_level", kHighsLogDevLevelDetailed);
  highs.setOptionValue("solver", "simplex");
  highs.setOptionValue("presolve", "off");
  highs.setOptionValue("simplex_strategy", kSimplexStrategyDual);
  REQUIRE(highs.passModel(lp) == HighsStatus::kOk);
  REQUIRE(highs.setBasis(basis) == HighsStatus::kOk);
  HighsInt num_computed = -1;
  compute_weights = false;
  highs.setCallback([&](int callback_type, const std::string& message,
                        const HighsCallbackOutput*, HighsCallbackInput*,
                        void*) {
    if (callback_type != kCallbackLogging) return;
    if (message.find("so compute steepest edge weights") != std::string::npos) {
      compute_weights = true;
      while (wait_for_time_limit &&
             highs.getRunTime() <= 1.01 * highs.getOptions().time_limit)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    int num, num_row;
    if (std::sscanf(message.c_str(), "Computed %d of %d steepest edge weights",
                    &num, &num_row) == 2) {
      REQUIRE(num_row == lp.num_row_);
      num_computed = num;
    }
  });
  highs.startCallback(kCallbackLogging);
  highs.run();
  highs.stopCallback(kCallbackLogging);
  return num_computed;
}

// The work to compute the exact weights is limited, relative to the work to
// factorize the basis, by dual_steepest_edge_initial_weights_max_work. The
// solve continues with unit weights, reaches the optimum, and is reproducible
TEST_CASE("LP-dse-initial-weights-max-work", "[highs_test_lp_modification]") {
  HighsLp lp;
  HighsBasis basis;
  const double cold_objective = advancedBasisLp(lp, basis);
  HighsInt previous_num_computed = -1;
  for (const double max_work : {0.0, 0.1, 1.0, 1e6, kHighsInf}) {
    HighsInt num_computed[2];
    HighsInt iterations[2];
    for (HighsInt k = 0; k < 2; k++) {
      Highs highs;
      REQUIRE(highs.setOptionValue(
                  "dual_steepest_edge_initial_weights_max_work", max_work) ==
              HighsStatus::kOk);
      bool compute_weights;
      num_computed[k] =
          numExactInitialWeights(highs, lp, basis, false, compute_weights);
      REQUIRE(compute_weights);
      REQUIRE(highs.getModelStatus() == HighsModelStatus::kOptimal);
      REQUIRE(std::fabs(highs.getInfo().objective_function_value -
                        cold_objective) <=
              1e-8 * std::max(1.0, std::fabs(cold_objective)));
      iterations[k] = highs.getInfo().simplex_iteration_count;
    }
    REQUIRE(num_computed[0] == num_computed[1]);
    REQUIRE(iterations[0] == iterations[1]);
    if (max_work == 0.0) {
      // The first weight uses up the limit
      REQUIRE(num_computed[0] == 1);
    } else if (max_work >= 1e6) {
      REQUIRE(num_computed[0] == -1);
    } else {
      REQUIRE(num_computed[0] > previous_num_computed);
      REQUIRE(num_computed[0] < lp.num_row_);
    }
    previous_num_computed = num_computed[0];
  }
  Highs highs;
  highs.setOptionValue("output_flag", dev_run);
  REQUIRE(highs.setOptionValue("dual_steepest_edge_initial_weights_max_work",
                               -1.0) == HighsStatus::kError);
}

// The time limit is checked when computing the exact weights: when it passes
// before the first one, none is computed
TEST_CASE("LP-dse-initial-weights-time-limit", "[highs_test_lp_modification]") {
  HighsLp lp;
  HighsBasis basis;
  advancedBasisLp(lp, basis);
  Highs highs;
  REQUIRE(highs.setOptionValue("time_limit", 2.0) == HighsStatus::kOk);
  bool compute_weights;
  const HighsInt num_computed =
      numExactInitialWeights(highs, lp, basis, true, compute_weights);
  REQUIRE(compute_weights);
  REQUIRE(num_computed == 0);
  REQUIRE(highs.getModelStatus() == HighsModelStatus::kTimeLimit);
  REQUIRE(highs.getInfo().simplex_iteration_count == 0);
}

TEST_CASE("change-col-integrality-one-by-one", "[highs_lp_modification]") {
  // Setting columns integer one at a time (as a modelling layer that
  // passes an LP and then marks its integer columns does) must not scan
  // the integrality vector per call: the scan cost O(num_col * p) when
  // the first integer column is at position p. Results must be unchanged.
  Highs h;
  h.setOptionValue("output_flag", dev_run);
  const HighsInt num_col = 40000;
  const HighsInt first_int = num_col / 2;
  for (HighsInt iCol = 0; iCol < num_col; iCol++) h.addVar(0.0, 1.0);
  const HighsLp& lp = h.getLp();
  REQUIRE(!lp.isMip());
  REQUIRE(lp.integrality_.empty());
  for (HighsInt iCol = first_int; iCol < num_col; iCol++)
    REQUIRE(h.changeColIntegrality(iCol, HighsVarType::kInteger) ==
            HighsStatus::kOk);
  REQUIRE(lp.isMip());
  REQUIRE(HighsInt(lp.integrality_.size()) == num_col);
  for (HighsInt iCol = 0; iCol < num_col; iCol++)
    REQUIRE(lp.integrality_[iCol] == (iCol < first_int
                                          ? HighsVarType::kContinuous
                                          : HighsVarType::kInteger));
  // Relaxing all but the last integer column keeps a MIP
  for (HighsInt iCol = first_int; iCol < num_col - 1; iCol++)
    REQUIRE(h.changeColIntegrality(iCol, HighsVarType::kContinuous) ==
            HighsStatus::kOk);
  REQUIRE(lp.isMip());
  // Relaxing the last one clears the integrality vector
  REQUIRE(h.changeColIntegrality(num_col - 1, HighsVarType::kContinuous) ==
          HighsStatus::kOk);
  REQUIRE(!lp.isMip());
  REQUIRE(lp.integrality_.empty());
  // A set mixing continuous and integer entries
  std::vector<HighsInt> set = {1, 5, 9};
  std::vector<HighsVarType> integrality = {HighsVarType::kContinuous,
                                           HighsVarType::kInteger,
                                           HighsVarType::kContinuous};
  REQUIRE(h.changeColsIntegrality(3, set.data(), integrality.data()) ==
          HighsStatus::kOk);
  REQUIRE(lp.isMip());
  REQUIRE(lp.integrality_[5] == HighsVarType::kInteger);
  integrality[1] = HighsVarType::kContinuous;
  REQUIRE(h.changeColsIntegrality(3, set.data(), integrality.data()) ==
          HighsStatus::kOk);
  REQUIRE(lp.integrality_.empty());
}
