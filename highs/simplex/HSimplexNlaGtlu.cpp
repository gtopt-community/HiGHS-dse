/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/**@file simplex/HSimplexNlaGtlu.cpp
 *
 * @brief Adapter from HSimplexNla to gtlu::BasisLu.
 *
 * Compiled with C++26 (the standard of gtlu) in the object library
 * highs_gtlu when HIGHS_GTLU_FACTOR=ON; see HSimplexNlaGtlu.h. Only
 * this file includes gtlu headers.
 */
#include "simplex/HSimplexNlaGtlu.h"

#include <algorithm>
#include <format>
#include <gtlu/basis_lu.hpp>
#include <span>
#include <string>
#include <type_traits>

static_assert(std::is_same_v<HighsInt, gtlu::Index>,
              "HIGHS_GTLU_FACTOR needs a 32-bit HighsInt (no HIGHSINT64)");

struct GtluFactor::Impl {
  gtlu::BasisLu lu;
  // the solve vector: empty (size 0) between zero-copy solves, all
  // zero and num_row long while the copy path uses it
  gtlu::SparseVec work;
  gtlu::SparseVec x;  // re-solve of the entering column (all zero)
  HighsInt num_col = 0;
  HighsInt num_row = 0;
  int64_t b_num_el = 0;
  const void* spike_owner = nullptr;
  bool spike_ok = false;
  // growth_work_since_factor already reported to the clock
  int64_t growth_reported = 0;
  bool hot_refactor = false;
};

GtluFactor::GtluFactor() : impl_(std::make_unique<Impl>()) {}
GtluFactor::~GtluFactor() = default;
GtluFactor::GtluFactor(const GtluFactor& other)
    : impl_(std::make_unique<Impl>(*other.impl_)),
      frozen_(other.frozen_ ? std::make_unique<Impl>(*other.frozen_) : nullptr),
      counters_(other.counters_) {}
GtluFactor& GtluFactor::operator=(const GtluFactor& other) {
  if (this != &other) {
    impl_ = std::make_unique<Impl>(*other.impl_);
    frozen_ = other.frozen_ ? std::make_unique<Impl>(*other.frozen_) : nullptr;
    counters_ = other.counters_;
  }
  return *this;
}

void GtluFactor::setup(HighsInt num_col, HighsInt num_row,
                       double pivot_threshold, double pivot_tolerance,
                       HighsInt update_limit, double roundoff_drop,
                       bool hot_refactor) {
  Impl& d = *impl_;
  d.num_col = num_col;
  d.num_row = num_row;
  d.hot_refactor = hot_refactor;
  gtlu::BasisLuOptions opts = d.lu.options();
  opts.pivot_threshold = pivot_threshold;
  opts.pivot_tolerance = pivot_tolerance;
  opts.update_limit = std::max<HighsInt>(1, update_limit);
  // HEkk repairs a singular basis itself (handleRankDeficiency): gtlu
  // reports the unpivoted slots and rows, build() replaces them
  opts.replace_singular = false;
  opts.update = gtlu::UpdateMethod::forrest_tomlin;
  opts.hot_refactor = hot_refactor;
  if (roundoff_drop >= 0) opts.roundoff_drop = roundoff_drop;
  d.lu.set_options(opts);
  d.work = gtlu::SparseVec{};
  d.x.resize(num_row);
  d.spike_ok = false;
  d.spike_owner = nullptr;
  frozen_.reset();
}

void GtluFactor::setPivotThreshold(double pivot_threshold) {
  gtlu::BasisLuOptions opts = impl_->lu.options();
  opts.pivot_threshold = pivot_threshold;
  impl_->lu.set_options(opts);
}

HighsInt GtluFactor::build(const HighsInt* a_start, const HighsInt* a_index,
                           const double* a_value, HighsInt* basic_index,
                           std::vector<HighsInt>& row_with_no_pivot,
                           std::vector<HighsInt>& var_with_no_pivot) {
  Impl& d = *impl_;
  const HighsInt m = d.num_row;
  const HighsInt n = d.num_col;
  const auto nnz = static_cast<std::size_t>(a_start[n]);
  const gtlu::CscView a{
      .n_rows = m,
      .n_cols = n,
      .col_ptr = {a_start, static_cast<std::size_t>(n) + 1},
      .row_idx = {a_index, nnz},
      .values = {a_value, nnz},
  };
  const std::span<const gtlu::Index> basic{basic_index,
                                           static_cast<std::size_t>(m)};
  row_with_no_pivot.clear();
  var_with_no_pivot.clear();
  d.spike_ok = false;
  d.spike_owner = nullptr;
  // a repair can (rarely) expose a further deficiency: a few rounds
  constexpr int kMaxRepairRounds = 8;
  std::vector<HighsInt> original_basic_index;
  const auto fail = [&]() -> HighsInt {
    // leave basic_index as it came: the caller falls back to HFactor
    if (!original_basic_index.empty())
      std::ranges::copy(original_basic_index, basic_index);
    row_with_no_pivot.clear();
    var_with_no_pivot.clear();
    ++counters_.failures;
    return -1;
  };
  for (int round = 0;; ++round) {
    ++counters_.builds;
    if (round > 0) ++counters_.repair_builds;
    // hot start: gtlu's refactor in the previous pivot order (the repair
    // rounds search afresh)
    const bool hot =
        round == 0 && d.hot_refactor && d.lu.factored() && d.lu.dim() == m;
    auto result = hot ? d.lu.refactor(a, basic) : d.lu.factor(a, basic);
    if (hot) ++counters_.hot_refactors;
    if (hot && !result && result.error().status != gtlu::Status::singular)
      result = d.lu.factor(a, basic);
    if (result) break;
    if (result.error().status != gtlu::Status::singular ||
        round == kMaxRepairRounds)
      return fail();
    const auto slots = d.lu.deficient_slots();
    const auto rows = d.lu.deficient_rows();
    if (slots.empty() || slots.size() != rows.size()) return fail();
    if (original_basic_index.empty())
      original_basic_index.assign(basic_index, basic_index + m);
    // replace slot s_k by the logical of row r_k ...
    const std::size_t nd = slots.size();
    std::vector<HighsInt> pos(nd);
    for (std::size_t k = 0; k < nd; ++k) {
      const HighsInt s = slots[k];
      const HighsInt r = rows[k];
      var_with_no_pivot.push_back(basic_index[s]);
      row_with_no_pivot.push_back(r);
      basic_index[s] = n + r;
      pos[k] = s;
    }
    // ... and move it to position r_k. A placed logical never moves
    // again: a later swap exchanges position r_j (j != k) with the
    // position of logical r_j, neither of which holds logical r_k.
    for (std::size_t k = 0; k < nd; ++k) {
      const HighsInt r = rows[k];
      const HighsInt p = pos[k];
      if (p == r) continue;
      std::swap(basic_index[p], basic_index[r]);
      for (std::size_t j = k + 1; j < nd; ++j)
        if (pos[j] == r) pos[j] = p;
      pos[k] = r;
    }
    counters_.rank_deficiency += static_cast<int64_t>(nd);
  }
  d.growth_reported = 0;
  int64_t b_num_el = 0;
  for (HighsInt j = 0; j < m; ++j) {
    const HighsInt v = basic_index[j];
    b_num_el += v < n ? a_start[v + 1] - a_start[v] : 1;
  }
  d.b_num_el = b_num_el;
  return static_cast<HighsInt>(row_with_no_pivot.size());
}

namespace {

// HVector fields -> gtlu::SparseVec (which is all zero on entry); the
// HVector array is left all zero
void loadVec(gtlu::SparseVec& w, HighsInt count, const HighsInt* index,
             double* array) {
  const HighsInt m = w.size;
  if (count < 0) {
    for (HighsInt i = 0; i < m; ++i) {
      w.array[i] = array[i];
      array[i] = 0.0;
    }
    w.count = -1;
    return;
  }
  w.count = 0;
  for (HighsInt k = 0; k < count; ++k) {
    const HighsInt i = index[k];
    const double v = array[i];
    array[i] = 0.0;
    if (v != 0.0) w.push(i, v);
  }
}

// gtlu::SparseVec -> HVector fields (whose array is all zero); w is left
// all zero
void storeVec(gtlu::SparseVec& w, HighsInt& count, HighsInt* index,
              double* array) {
  HighsInt c = 0;
  if (w.count < 0) {
    for (HighsInt i = 0; i < w.size; ++i) {
      const double v = w.array[i];
      if (v != 0.0) {
        w.array[i] = 0.0;
        array[i] = v;
        index[c++] = i;
      }
    }
  } else {
    for (HighsInt k = 0; k < w.count; ++k) {
      const HighsInt i = w.index[k];
      const double v = w.array[i];
      if (v != 0.0) {
        w.array[i] = 0.0;
        array[i] = v;
        index[c++] = i;
      }
    }
  }
  w.count = 0;
  count = c;
}

}  // namespace

namespace {

// Remove the listed zeros of an HVector (HiGHS can list an entry that
// cancelled to zero; gtlu::SparseVec lists nonzeros only). O(count).
void compactZeros(HighsInt& count, std::vector<HighsInt>& index,
                  const std::vector<double>& array) {
  if (count < 0) return;
  HighsInt c = 0;
  for (HighsInt k = 0; k < count; ++k) {
    const HighsInt i = index[k];
    if (array[i] != 0.0) index[c++] = i;
  }
  count = c;
}

}  // namespace

template <class Solve>
static void gtluSolve(GtluFactor::Impl& d, GtluFactorCounters& counters,
                      HighsInt& count, std::vector<HighsInt>& index,
                      std::vector<double>& array, Solve&& solve) {
  if (static_cast<HighsInt>(array.size()) == d.num_row) {
    compactZeros(count, index, array);
    d.work.adopt(
        {.index = std::move(index), .array = std::move(array), .count = count});
    solve(d.work);
    if (d.work.count < 0) d.work.rebuild_index();
    gtlu::SparseVec::Storage out = d.work.release();
    index = std::move(out.index);
    array = std::move(out.array);
    count = out.count;
  } else {
    ++counters.copied_solves;
    if (d.work.size != d.num_row) d.work.resize(d.num_row);
    loadVec(d.work, count, index.data(), array.data());
    solve(d.work);
    storeVec(d.work, count, index.data(), array.data());
  }
}

void GtluFactor::ftran(HighsInt& count, std::vector<HighsInt>& index,
                       std::vector<double>& array, bool save_spike,
                       const void* owner, double expected_density) {
  Impl& d = *impl_;
  ++counters_.ftrans;
  gtluSolve(d, counters_, count, index, array,
            [&](gtlu::SparseVec& v) { d.lu.ftran(v, save_spike, expected_density); });
  if (save_spike) {
    d.spike_ok = true;
    d.spike_owner = owner;
  }
}

void GtluFactor::btran(HighsInt& count, std::vector<HighsInt>& index,
                       std::vector<double>& array, bool save_row,
                       double expected_density) {
  Impl& d = *impl_;
  ++counters_.btrans;
  if (save_row) ++counters_.saved_rows;
  gtluSolve(d, counters_, count, index, array,
            [&](gtlu::SparseVec& v) { d.lu.btran(v, save_row, expected_density); });
}

GtluFactor::UpdateResult GtluFactor::update(HighsInt slot, double alpha,
                                            const void* owner, bool respike,
                                            HighsInt variable_in,
                                            const HighsInt* a_start,
                                            const HighsInt* a_index,
                                            const double* a_value) {
  Impl& d = *impl_;
  ++counters_.updates;
  if (!d.spike_ok || owner != d.spike_owner || respike) {
    // solve the entering column of [A | I] again, keeping its spike
    ++counters_.respikes;
    gtlu::SparseVec& w = d.x;
    w.count = 0;
    if (variable_in < d.num_col) {
      for (HighsInt k = a_start[variable_in]; k < a_start[variable_in + 1]; ++k)
        if (a_value[k] != 0.0) w.push(a_index[k], a_value[k]);
    } else {
      w.push(variable_in - d.num_col, 1.0);
    }
    d.lu.ftran(w, true);
    alpha = w.array[slot];
    w.clear();
  }
  d.spike_ok = false;
  d.spike_owner = nullptr;
  // Forrest-Tomlin from the pivot: the kept spike is the entering column
  const gtlu::UpdateStatus status = d.lu.update(slot, alpha);
  switch (status) {
    case gtlu::UpdateStatus::ok:
      return kUpdateOk;
    case gtlu::UpdateStatus::refactor_needed:
      ++counters_.refactor_needed;
      return kUpdateRefactorNeeded;
    case gtlu::UpdateStatus::unstable:
      ++counters_.unstable;
      return kUpdateUnstable;
    case gtlu::UpdateStatus::invalid:
      break;
  }
  ++counters_.invalid;
  return kUpdateInvalid;
}

int64_t GtluFactor::basisNumEl() const { return impl_->b_num_el; }

int64_t GtluFactor::invertNumEl() const {
  return impl_->lu.l_nnz() + impl_->lu.u_nnz() + impl_->num_row;
}

HighsInt GtluFactor::kernelDim() const { return impl_->lu.stats().kernel_dim; }

double GtluFactor::factorWork() const {
  return static_cast<double>(impl_->lu.stats().factor_work);
}

double GtluFactor::takeGrowthWork() {
  Impl& d = *impl_;
  const int64_t growth = d.lu.stats().growth_work_since_factor;
  const int64_t delta = growth - d.growth_reported;
  d.growth_reported = growth;
  return delta > 0 ? static_cast<double>(delta) : 0.0;
}

std::string GtluFactor::statsString() const {
  const gtlu::BasisLuStats& s = impl_->lu.stats();
  return std::format(
      "gtlu: factors {} refactors {} refactor_fallbacks {} updates {} unstable "
      "{} ftrans {} "
      "btrans {} hyper_stages {} dense_stages {} hyper_bailouts {} "
      "kernel_dim {} rank_deficiency {} pivot_ratio {:.3g} growth {:.3g} "
      "max_update_error {:.3g} l_nnz {} u_nnz {} update_nnz {} "
      "roundoff_drops {} factor_work {} solve_work {}",
      s.factors, s.refactors, s.refactor_fallbacks, s.updates,
      s.unstable_updates, s.ftrans, s.btrans, s.hyper_stages, s.dense_stages,
      s.hyper_bailouts, s.kernel_dim, s.rank_deficiency, s.pivot_ratio,
      s.growth, s.max_update_error, impl_->lu.l_nnz(), impl_->lu.u_nnz(),
      impl_->lu.update_nnz(), s.roundoff_drops, s.factor_work, s.solve_work);
}

void GtluFactor::putInvert() { frozen_ = std::make_unique<Impl>(*impl_); }

bool GtluFactor::getInvert() {
  if (!frozen_) return false;
  *impl_ = *frozen_;
  return true;
}
