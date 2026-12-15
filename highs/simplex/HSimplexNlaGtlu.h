/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HSimplexNlaGtlu.h
 *
 * @brief The gtlu basis factorisation (gtlu::BasisLu, gtopt-lu) as an
 * alternative to HFactor in HSimplexNla, selected by the option
 * simplex_factor_backend = "gtlu" in a build with HIGHS_GTLU_FACTOR=ON.
 *
 * This header is plain C++11: it names no gtlu type (PIMPL), so the rest
 * of HiGHS keeps its own language standard. Only HSimplexNlaGtlu.cpp,
 * compiled in its own object library with the C++26 of gtlu, includes
 * gtlu.
 *
 * Index convention: gtlu factors B with column ("slot") j = basic
 * variable basic_index[j] and keeps that order through its updates, so
 * the position j of HiGHS (FTRAN result / BTRAN right-hand side, the row
 * index of UPDATE) is the slot j: no permutation and no remap. Only a
 * singular basis changes basic_index (see GtluFactor::build).
 */
#ifndef SIMPLEX_HSIMPLEXNLAGTLU_H_
#define SIMPLEX_HSIMPLEXNLAGTLU_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "util/HighsInt.h"

struct GtluFactorCounters {
  int64_t builds = 0;           // INVERTs (factor calls, repairs included)
  int64_t repair_builds = 0;    // extra factors after a singular basis
  int64_t rank_deficiency = 0;  // slots replaced by logicals
  int64_t updates = 0;          // update calls
  int64_t refactor_needed = 0;  // update applied, refactor asked
  int64_t unstable = 0;         // update refused (stability test)
  int64_t invalid = 0;          // update refused (no spike / bad slot)
  int64_t respikes = 0;         // extra FTRAN to rebuild the update spike
  int64_t saved_rows = 0;       // BTRANs of e_p that kept U^-T e_p
  int64_t hot_refactors = 0;    // INVERTs done by refactor (hot start)
  int64_t ftrans = 0;
  int64_t copied_solves = 0;  // solves that copied (no adopt)
  int64_t btrans = 0;
  int64_t failures = 0;  // factor errors other than singular
};

class GtluFactor {
 public:
  GtluFactor();
  ~GtluFactor();
  GtluFactor(const GtluFactor& other);
  GtluFactor& operator=(const GtluFactor& other);

  // Result of update()
  enum UpdateResult : int {
    kUpdateOk = 0,
    kUpdateRefactorNeeded = 1,
    kUpdateUnstable = 2,
    kUpdateInvalid = 3
  };

  /// Binds the dimensions and the factor options.
  /// roundoff_drop < 0 keeps gtlu's default relative drop. With
  /// hot_refactor an INVERT is gtlu's hot start (BasisLu::refactor with
  /// BasisLuOptions::hot_refactor: the previous pivot order, with gtlu's
  /// guard against a stale order) when there is a factor to start from.
  void setup(HighsInt num_col, HighsInt num_row, double pivot_threshold,
             double pivot_tolerance, HighsInt update_limit,
             double roundoff_drop, bool hot_refactor);
  void setPivotThreshold(double pivot_threshold);

  /// INVERT of B = columns basic_index[0..num_row) of [A | I], A given
  /// column-wise. Returns the rank deficiency (0: B factored), or -1 when
  /// gtlu failed for another reason (the caller then uses HFactor).
  ///
  /// When B is singular, slot s_k (variable var_with_no_pivot[k]) is
  /// replaced by the logical of the unpivoted row r_k =
  /// row_with_no_pivot[k], which is then moved to position r_k of
  /// basic_index (the convention of HFactor that HEkk relies on), and the
  /// repaired basis is factored again.
  HighsInt build(const HighsInt* a_start, const HighsInt* a_index,
                 const double* a_value, HighsInt* basic_index,
                 std::vector<HighsInt>& row_with_no_pivot,
                 std::vector<HighsInt>& var_with_no_pivot);

  /// B x = rhs (rhs by row, x by position) in place on the HVector
  /// fields. save_spike keeps the spike for update(); `owner` identifies
  /// the vector so that update() can check that its column is the one
  /// whose spike is kept. When array.size() is num_row the solve takes
  /// index / array over without copying (gtlu::SparseVec::adopt /
  /// release): the vectors handed back may be gtlu's former workspace,
  /// with the same sizes and the solved contents.
  /// expected_density (default -1: none) is the caller's prediction of
  /// the result's density for this kind of solve (gtlu's per-solve
  /// density hint, its hypersparse / dense choice per stage).
  void ftran(HighsInt& count, std::vector<HighsInt>& index,
             std::vector<double>& array, bool save_spike, const void* owner,
             double expected_density = -1.0);
  /// B^T y = rhs (rhs by position, y by row) in place, as ftran.
  /// save_row, for rhs = e_p (the BTRAN of the leaving row), keeps
  /// gtlu's U^-T e_p for the Forrest-Tomlin row eta of the coming update
  /// of slot p (gtlu checks the slot; valid until the next factor or
  /// update). expected_density as in ftran.
  void btran(HighsInt& count, std::vector<HighsInt>& index,
             std::vector<double>& array, bool save_row,
             double expected_density = -1.0);

  /// Basis change at position (= slot) `slot`: the entering variable
  /// `variable_in` (already in basic_index[slot]) with FTRAN pivot alpha;
  /// the Forrest-Tomlin update reads the kept spike (gtlu's
  /// update(slot, alpha)), no second FTRAN.
  /// When `owner` is not the vector of the kept spike, or `respike` is
  /// set (the NLA works on an unscaled LP: the spike of the scaled
  /// column is needed), the entering column is solved again first.
  UpdateResult update(HighsInt slot, double alpha, const void* owner,
                      bool respike, HighsInt variable_in,
                      const HighsInt* a_start, const HighsInt* a_index,
                      const double* a_value);

  /// Statistics of the last factor, for HFactor's analysis fields.
  int64_t basisNumEl() const;
  int64_t invertNumEl() const;
  HighsInt kernelDim() const;
  /// gtlu's work estimate of the last factor.
  double factorWork() const;
  /// The growth work (solve work the updates caused) since the last call
  /// or the last factor, for the synthetic reinversion clock.
  double takeGrowthWork();

  const GtluFactorCounters& counters() const { return counters_; }
  /// One line with gtlu's own statistics (BasisLuStats).
  std::string statsString() const;

  /// Keep / restore a copy of the factors (HSimplexNla::putInvert /
  /// getInvert, i.e. Highs::freezeBasis).
  void putInvert();
  bool getInvert();

  /// gtlu state (HSimplexNlaGtlu.cpp only).
  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
  std::unique_ptr<Impl> frozen_;
  GtluFactorCounters counters_;
};

#endif /* SIMPLEX_HSIMPLEXNLAGTLU_H_ */
