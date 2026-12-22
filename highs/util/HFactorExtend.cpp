/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file util/HFactorExtend.cpp
 * @brief Incremental extension of the L/U factorization when rows are
 * added to the LP with basic slacks
 */
#include <cassert>

#include "util/HFactor.h"
#include "util/HVectorBase.h"

using std::fabs;

void HFactor::addCols(const HighsInt num_new_col) {
  invalidAMatrixAction();
  num_col += num_new_col;
}

void HFactor::deleteNonbasicCols(const HighsInt num_deleted_col) {
  invalidAMatrixAction();
  num_col -= num_deleted_col;
}

bool HFactor::addRows(const HighsSparseMatrix* ar_matrix,
                      const double check_tolerance, double* check_error) {
  if (check_error) *check_error = 0;
  // Adding rows is only valid when the incumbent factorization exists
  // and the update method is Forrest-Tomlin, since the extension solves
  // through U (including its FT update vectors, applied inside btranU)
  // and extends the UR data as buildFinish() does for FT.
  if (update_method != kUpdateMethodFt) return false;
  invalidAMatrixAction();
  const HighsInt num_new_row = ar_matrix->num_row_;
  const HighsInt new_num_row = num_row + num_new_row;

  // Precondition: the basic variable of every new row must be its
  // slack, so that the extended basis is
  //
  //   B' = [ B    0 ]
  //        [ a_B^T 1 ]
  //
  // and the factorization extension is the bordering scheme below.
  // Check before modifying anything: on failure the caller performs a
  // full INVERT instead.
  for (HighsInt iRow = num_row; iRow < new_num_row; iRow++) {
    if (basic_index[iRow] < num_col) return false;
  }
  // Need to know where (if) a column is basic
  vector<HighsInt> in_basis;
  in_basis.assign(num_col, -1);
  for (HighsInt iRow = 0; iRow < num_row; iRow++) {
    HighsInt iVar = basic_index[iRow];
    if (iVar < num_col) in_basis[iVar] = iRow;
  }
  // Data for the accuracy check of the extension, computed with the
  // factorization of the old basis B. With
  //
  //   B' = [ B    0 ]
  //        [ a_B^T 1 ]
  //
  // B'^{-1}[b; beta] = [u; beta - a_B^T u] with u = B^{-1}b, and
  // B'^{-T}e_j = [-z_j; e_j] with z_j = B^{-T}a_j (a_j being the
  // basic part of new row j)
  const HighsInt old_num_row = num_row;
  auto checkRhs = [](const HighsInt iRow) { return 1.0 + (iRow % 7) * 0.125; };
  auto checkBeta = [](const HighsInt iRow) { return 1.0 + (iRow % 5) * 0.25; };
  std::vector<double> check_u(old_num_row);
  for (HighsInt iRow = 0; iRow < old_num_row; iRow++)
    check_u[iRow] = checkRhs(iRow);
  ftranCall(check_u);
  // Expected new entries of the FTRAN solution
  std::vector<double> check_ftran_new(num_new_row);
  for (HighsInt inewRow = 0; inewRow < num_new_row; inewRow++) {
    double value = checkBeta(inewRow);
    for (HighsInt iEl = ar_matrix->start_[inewRow];
         iEl < ar_matrix->start_[inewRow + 1]; iEl++) {
      const HighsInt basis_index = in_basis[ar_matrix->index_[iEl]];
      if (basis_index >= 0)
        value -= ar_matrix->value_[iEl] * check_u[basis_index];
    }
    check_ftran_new[inewRow] = value;
  }
  // The new rows whose BTRAN is checked, and their z_j
  std::vector<HighsInt> check_btran_row = {0};
  if (num_new_row > 1) check_btran_row.push_back(num_new_row - 1);
  std::vector<std::vector<double>> check_z(check_btran_row.size());
  // Create a row-wise sparse matrix containing the new rows of L
  // matrix - so that a column-wise version can be created (after
  // inserting the rows into the LR matrix) allowing the new column
  // entries to be inserted efficiently into the L matrix
  HighsSparseMatrix new_lr_rows;
  new_lr_rows.format_ = MatrixFormat::kRowwise;
  new_lr_rows.num_col_ = num_row;
  double expected_density = 0.0;
  HVector rhs;
  rhs.setup(num_row);
  this->lr_start.reserve(new_num_row + 1);
  for (HighsInt inewRow = 0; inewRow < num_new_row; inewRow++) {
    // Prepare RHS for system U^T.v = r, expressed in basis-row space:
    // the coefficient of each basic column maps to its basis row.
    // btranU includes the FT update vectors, so pending updates are
    // handled: with B = L.FT.U this yields v = U^{-T}FT^{-T}.r, the
    // new row of L satisfying a^T = v^T (FT.U).
    rhs.clear();
    rhs.packFlag = true;
    for (HighsInt iEl = ar_matrix->start_[inewRow];
         iEl < ar_matrix->start_[inewRow + 1]; iEl++) {
      HighsInt iCol = ar_matrix->index_[iEl];
      HighsInt basis_index = in_basis[iCol];
      if (basis_index >= 0) {
        rhs.array[basis_index] = ar_matrix->value_[iEl];
        rhs.index[rhs.count++] = basis_index;
      }
    }
    // Solve U^T.v = r
    btranU(rhs, expected_density);
    for (size_t iCheck = 0; iCheck < check_btran_row.size(); iCheck++) {
      if (check_btran_row[iCheck] != inewRow) continue;
      // z_j = L^{-T}v
      HVector z = rhs;
      btranL(z, expected_density);
      check_z[iCheck].assign(z.array.begin(), z.array.begin() + old_num_row);
    }
    double local_density = (1.0 * rhs.count) / num_row;
    expected_density = kRunningAverageMultiplier * local_density +
                       (1.0 - kRunningAverageMultiplier) * expected_density;
    rhs.tight();
    //
    // Append v to the matrix containing the new rows of L. The
    // entries of v are indexed by pivot row, and the columns of L are
    // stored in pivot order: the entry for pivot row r goes into the
    // column of L in position l_pivot_lookup[r]
    HighsInt rhs_num_nz = rhs.count;
    for (HighsInt iX = 0; iX < rhs_num_nz; iX++) {
      HighsInt iCol = rhs.index[iX];
      new_lr_rows.index_.push_back(l_pivot_lookup[iCol]);
      new_lr_rows.value_.push_back(rhs.array[iCol]);
    }
    new_lr_rows.start_.push_back(new_lr_rows.index_.size());
    new_lr_rows.num_row_++;

    //
    // Append v to the row-wise copy of L: as in buildFinish, the
    // entries of LR are indexed by the pivot row of their column
    for (HighsInt iX = 0; iX < rhs_num_nz; iX++) {
      HighsInt iCol = rhs.index[iX];
      lr_index.push_back(iCol);
      lr_value.push_back(rhs.array[iCol]);
    }
    lr_start.push_back(lr_index.size());
  }
  // Now create a column-wise copy of the new rows
  HighsSparseMatrix new_lr_cols = new_lr_rows.getColwise();
  assert(new_lr_cols.isColwise());
  // new_lr_cols.ensureColwise(); is now redundant

  //
  // Insert the column-wise copy into the L matrix
  //
  // Add pivot indices for the new columns
  this->l_pivot_index.resize(new_num_row);
  for (HighsInt iCol = num_row; iCol < new_num_row; iCol++)
    l_pivot_index[iCol] = iCol;
  //
  // Add starts for the identity columns
  HighsInt l_matrix_new_num_nz = lr_index.size();
  assert(l_matrix_new_num_nz ==
         (HighsInt)(l_index.size() + new_lr_cols.index_.size()));
  l_start.resize(new_num_row + 1);
  HighsInt to_el = l_matrix_new_num_nz;
  for (HighsInt iCol = num_row + 1; iCol < new_num_row + 1; iCol++)
    l_start[iCol] = l_matrix_new_num_nz;
  //
  // Insert the new entries, remembering to offset the index values by
  // num_row, since new_lr_cols only has the new rows
  l_index.resize(l_matrix_new_num_nz);
  l_value.resize(l_matrix_new_num_nz);
  for (HighsInt iCol = num_row - 1; iCol >= 0; iCol--) {
    const HighsInt from_el = l_start[iCol + 1];
    l_start[iCol + 1] = to_el;
    for (HighsInt iEl = new_lr_cols.start_[iCol + 1] - 1;
         iEl >= new_lr_cols.start_[iCol]; iEl--) {
      to_el--;
      l_index[to_el] = num_row + new_lr_cols.index_[iEl];
      l_value[to_el] = new_lr_cols.value_[iEl];
    }
    for (HighsInt iEl = from_el - 1; iEl >= l_start[iCol]; iEl--) {
      to_el--;
      l_index[to_el] = l_index[iEl];
      l_value[to_el] = l_value[iEl];
    }
  }
  assert(to_el == 0);
  this->l_pivot_lookup.resize(new_num_row);
  for (HighsInt iRow = num_row; iRow < new_num_row; iRow++)
    l_pivot_lookup[l_pivot_index[iRow]] = iRow;
  // Now update the U matrix with identity rows and columns
  // Allocate space for U factor
  //
  // Now add pivots corresponding to identity columns in U. The use of
  // most arrays in U is self-evident, except for U(R)lastp, which is
  // (one more than) the end of the index/value array that's applied
  // in the *tranU. Here it needs to be equal to the start since there
  // are no non-pivotal entries
  //

  HighsInt u_countX = u_index.size();
  HighsInt u_pivot_lookup_offset = u_pivot_index.size() - num_row;
  for (HighsInt iRow = num_row; iRow < new_num_row; iRow++) {
    u_pivot_lookup.push_back(u_pivot_lookup_offset + iRow);
    u_pivot_index.push_back(iRow);
    u_pivot_value.push_back(1);
    u_start.push_back(u_countX);
    u_last_p.push_back(u_countX);
  }

  // Now, to extend UR
  //
  // UR space
  //
  // Borrowing names from buildFinish()
  HighsInt ur_stuff_size = update_method == kUpdateMethodFt ? 5 : 0;
  HighsInt ur_size = ur_index.size();
  HighsInt ur_count_size = ur_size + ur_stuff_size * num_new_row;
  ur_index.resize(ur_count_size);
  ur_value.resize(ur_count_size);

  // Need to refer to just the new UR vectors
  HighsInt ur_cur_num_vec = ur_start.size();
  HighsInt ur_new_num_vec = ur_cur_num_vec + num_new_row;
  // UR pointer
  //
  // Allow space to the start of new rows, including the start for the
  // fictitious ur_new_num_vec'th row
  ur_start.resize(ur_new_num_vec + 1);
  for (HighsInt iRow = ur_cur_num_vec + 1; iRow < ur_new_num_vec + 1; iRow++) {
    ur_start[iRow] = ur_size;
  }
  // NB ur_temp plays the role of ur_lastp when it could be used as
  // temporary storage in buildFinish()
  vector<HighsInt> ur_temp;
  ur_temp.assign(ur_new_num_vec, 0);
  //
  // ur_space has its new entries assigned (to ur_stuff_size) as in
  // buildFinish()
  ur_space.resize(ur_new_num_vec);
  for (HighsInt iRow = ur_cur_num_vec; iRow < ur_new_num_vec; iRow++)
    ur_space[iRow] = ur_stuff_size;
  // Compute ur_temp exactly as in buildFinish()
  for (HighsInt k = 0; k < u_countX; k++) ur_temp[u_pivot_lookup[u_index[k]]]++;
  HighsInt iStart = ur_size;
  ur_start[ur_cur_num_vec] = iStart;
  for (HighsInt iRow = ur_cur_num_vec + 1; iRow < ur_new_num_vec + 1; iRow++) {
    HighsInt gap = ur_temp[iRow - 1] + ur_stuff_size;
    ur_start[iRow] = iStart + gap;
    iStart += gap;
  }
  assert(iStart == ur_count_size);
  // Lose the start for the fictitious ur_new_num_vec'th row
  ur_start.resize(ur_new_num_vec);
  // Resize ur_lastp and initialise its new entries to be the ur_start
  // values since the rows are empty
  ur_lastp.resize(ur_new_num_vec);
  for (HighsInt iRow = ur_cur_num_vec; iRow < ur_new_num_vec; iRow++)
    ur_lastp[iRow] = ur_start[iRow];
  //
  // Increase the number of rows in HFactor: the new rows' slacks are
  // basic, so the number of basic variables increases too
  num_row += num_new_row;
  num_basic += num_new_row;
  inv_num_row = 1.0 / num_row;
  // The local HVector used by the solves with std::vector<double>
  // right-hand sides must have the new dimension now; the work arrays
  // of INVERT are set up again by setupMatrix, which is called with the
  // extended matrix before the next INVERT
  rhs_.setup(num_row);
  rhs_.count = -1;
  // Work arrays of dimension num_row that an update (updateCFT) may use
  // before the next INVERT
  dwork.assign(num_row, 0);
  iwork.reserve(num_row * 2);
  mwz_column_mark.assign(num_row, false);
  mwz_column_index.resize(num_row);
  mwz_column_array.assign(num_row, 0);
  // The remaining work arrays of INVERT depend on the extended matrix
  // too: they are set up again before the next INVERT
  work_arrays_need_setup_ = true;
  // Refactorization information is for the old basis
  refactor_info_.clear();
  //
  // Check the extension against the solves with the old factorization
  double error = 0;
  {
    std::vector<double> x(num_row);
    for (HighsInt iRow = 0; iRow < old_num_row; iRow++)
      x[iRow] = checkRhs(iRow);
    for (HighsInt inewRow = 0; inewRow < num_new_row; inewRow++)
      x[old_num_row + inewRow] = checkBeta(inewRow);
    ftranCall(x);
    double norm = 0;
    double diff = 0;
    for (HighsInt iRow = 0; iRow < old_num_row; iRow++) {
      norm = std::max(norm, fabs(check_u[iRow]));
      diff = std::max(diff, fabs(x[iRow] - check_u[iRow]));
    }
    for (HighsInt inewRow = 0; inewRow < num_new_row; inewRow++) {
      const double expected = check_ftran_new[inewRow];
      norm = std::max(norm, fabs(expected));
      diff = std::max(diff, fabs(x[old_num_row + inewRow] - expected));
    }
    error = std::max(error, diff / (1 + norm));
  }
  for (size_t iCheck = 0; iCheck < check_btran_row.size(); iCheck++) {
    const HighsInt inewRow = check_btran_row[iCheck];
    std::vector<double> y(num_row, 0);
    y[old_num_row + inewRow] = 1;
    btranCall(y);
    double norm = 1;
    double diff = 0;
    for (HighsInt iRow = 0; iRow < old_num_row; iRow++) {
      const double expected = -check_z[iCheck][iRow];
      norm = std::max(norm, fabs(expected));
      diff = std::max(diff, fabs(y[iRow] - expected));
    }
    for (HighsInt jnewRow = 0; jnewRow < num_new_row; jnewRow++) {
      const double expected = jnewRow == inewRow ? 1 : 0;
      diff = std::max(diff, fabs(y[old_num_row + jnewRow] - expected));
    }
    error = std::max(error, diff / (1 + norm));
  }
  if (check_error) *check_error = error;
  // A negative tolerance always rejects the extension; NaN errors are
  // rejected too
  if (check_tolerance < 0 || !(error <= check_tolerance)) return false;
  return true;
}
