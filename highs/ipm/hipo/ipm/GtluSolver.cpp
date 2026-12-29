#include "GtluSolver.h"

#ifdef HIGHS_WITH_GTLU

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <new>
#include <sstream>
#include <string>

#include "HighsExternalApi.h"
#include "Status.h"
#include "gtlu/executor.hpp"
#include "gtlu/quasi_definite.hpp"
#include "ipm/hipo/auxiliary/Auxiliary.h"
#include "ipm/hipo/auxiliary/Logger.h"
#include "ipm/hipo/factorhighs/FactorHighs.h"
#include "parallel/HighsParallel.h"
#include "util/HighsAvailableMemory.h"
#include "util/stringutil.h"

namespace hipo {

namespace {

// entries of the columns eliminated by the reduction
const Int kReduction = 4;

// saferFactorisation does not use double-double for factorisations with more
// operations than this, where it takes several times as long as FactorHighs
const double kDoubleDoubleMaxFlops = 3e9;

// ordering = "choose" tries AMD, besides METIS, up to this size
const Int kMaxSizeAmd = 10000;

// "auto" keeps FactorHighs for reduced systems below this size
const Int kAutoMinSize = 4000;

// and for factors with more than this fraction of the entries of a dense
// Cholesky factor of the normal equations
const double kAutoMaxDensity = 0.2;

// The tasks of gtlu on the threads of HiGHS
class HighsExecutor final : public gtlu::Executor {
 public:
  int concurrency() const noexcept override {
    return highs::parallel::num_threads();
  }
  void bulk(int count, TaskFn fn, void* ctx) override {
    // Tasks are numbered as they start, so that task 0, which the others may
    // wait for, always starts first. The caller runs those that no thread has
    // stolen, so that it needs no other thread to finish.
    std::atomic<int> next{0};
    highs::parallel::TaskGroup tg;
    for (int t = 1; t < count; ++t)
      tg.spawn([fn, ctx, &next]() { fn(ctx, next++); });
    fn(ctx, next++);
    tg.taskWait();
  }
};

// The reduced system, lower triangle by columns, for FactorHighs. Its rows are
// those kept, in the order of the augmented system.
struct ReducedSystem {
  std::vector<Int> origin;      // row of the augmented system
  std::vector<Int> position;    // the inverse, -1 if eliminated
  std::vector<Int> eliminated;  // columns
  std::vector<Int> ptr, rows;
  std::vector<double> val, reg;
  std::vector<Int> slot;           // of each entry kept, else -1
  std::vector<Int> product;        // slots of a_j * a_j^T, in order
  std::vector<double> inv_pivot;   // of the eliminated columns
  std::vector<double> elim_pivot;  // the same, not inverted
  std::vector<double> x;

  // false if the indices overflow
  bool build(const std::vector<Int>& K_ptr, const std::vector<Int>& K_rows);
  void values(const std::vector<Int>& K_ptr, const std::vector<double>& K_val,
              const std::vector<double>& K_reg);
};

// Call f(row, column, entry) for every term of the reduced matrix, with the
// entry of the augmented system or -1 for a product of an eliminated column
template <typename F>
void forTerms(const std::vector<Int>& ptr, const std::vector<Int>& rows,
              const std::vector<Int>& position, F&& f) {
  const Int n = ptr.size() - 1;
  for (Int j = 0; j < n; ++j) {
    if (position[j] >= 0) {
      for (Int el = ptr[j]; el < ptr[j + 1]; ++el)
        f(position[rows[el]], position[j], el);
    } else {
      for (Int p = ptr[j] + 1; p < ptr[j + 1]; ++p)
        for (Int q = p; q < ptr[j + 1]; ++q)
          f(position[rows[q]], position[rows[p]], Int{-1});
    }
  }
}

bool ReducedSystem::build(const std::vector<Int>& K_ptr,
                          const std::vector<Int>& K_rows) {
  const Int n = K_ptr.size() - 1;
  position.assign(n, -1);
  for (Int i = 0; i < static_cast<Int>(origin.size()); ++i)
    position[origin[i]] = i;
  eliminated.clear();
  for (Int j = 0; j < n; ++j)
    if (position[j] < 0) eliminated.push_back(j);

  // terms of each column, sorted by row
  const Int m = origin.size();
  std::vector<Int64> start(m + 1, 0);
  forTerms(K_ptr, K_rows, position,
           [&](Int a, Int b, Int) { ++start[std::min(a, b) + 1]; });
  for (Int j = 0; j < m; ++j) start[j + 1] += start[j];
  if (start[m] >= kHighsIInf) return false;
  std::vector<std::pair<Int, Int>> terms(start[m]);
  std::vector<Int64> next(start.begin(), start.end() - 1);
  Int term = 0;
  forTerms(K_ptr, K_rows, position, [&](Int a, Int b, Int) {
    terms[next[std::min(a, b)]++] = {std::max(a, b), term++};
  });

  std::vector<Int> slot_of_term(term);
  ptr.assign(1, 0);
  rows.clear();
  for (Int j = 0; j < m; ++j) {
    std::sort(terms.begin() + start[j], terms.begin() + start[j + 1]);
    Int last = -1;
    for (Int64 t = start[j]; t < start[j + 1]; ++t) {
      if (terms[t].first != last) {
        last = terms[t].first;
        rows.push_back(last);
      }
      slot_of_term[terms[t].second] = rows.size() - 1;
    }
    ptr.push_back(rows.size());
  }

  slot.assign(K_rows.size(), -1);
  product.clear();
  term = 0;
  forTerms(K_ptr, K_rows, position, [&](Int, Int, Int el) {
    if (el >= 0)
      slot[el] = slot_of_term[term];
    else
      product.push_back(slot_of_term[term]);
    ++term;
  });

  val.resize(rows.size());
  reg.resize(m);
  x.resize(m);
  inv_pivot.resize(eliminated.size());
  elim_pivot.resize(eliminated.size());
  return true;
}

void ReducedSystem::values(const std::vector<Int>& K_ptr,
                           const std::vector<double>& K_val,
                           const std::vector<double>& K_reg) {
  std::fill(val.begin(), val.end(), 0.0);
  for (size_t el = 0; el < slot.size(); ++el)
    if (slot[el] >= 0) val[slot[el]] += K_val[el];
  for (size_t i = 0; i < origin.size(); ++i) reg[i] = K_reg[origin[i]];
  const Int* next = product.data();
  for (size_t e = 0; e < eliminated.size(); ++e) {
    const Int j = eliminated[e];
    elim_pivot[e] = K_val[K_ptr[j]] - K_reg[j];
    inv_pivot[e] = 1.0 / elim_pivot[e];
    for (Int p = K_ptr[j] + 1; p < K_ptr[j + 1]; ++p) {
      const double f = K_val[p] * inv_pivot[e];
      for (Int q = p; q < K_ptr[j + 1]; ++q) val[*next++] -= f * K_val[q];
    }
  }
}

}  // namespace

struct GtluSolver::Data {
  gtlu::qd::SymbolicPtr symbolic;
  // in double, and in double-double after saferFactorisation
  std::unique_ptr<gtlu::qd::Numeric> numeric;
  std::unique_ptr<gtlu::qd::NumericDD> numeric_dd;
  bool double_double = false;
  bool always_double_double = false;
  // factorisations still to be done in double-double, and how many times in a
  // row the plain one was not enough
  Int double_double_left = 0;
  Int plain_failures = 0;
  std::shared_ptr<gtlu::Executor> executor = std::make_shared<HighsExecutor>();

  // nonzeros of the eliminated columns
  double eliminated_nz = 0.0;

  // only for Engine::kFactorHighs
  FHsolver FH;
  Symbolic S;
  ReducedSystem reduced;
  FHinfo fh_info;

  // call f with the numeric factorisation in use
  template <typename F>
  auto withNumeric(F&& f) const {
    return double_double ? f(*numeric_dd) : f(*numeric);
  }
  template <typename Numeric>
  void create(std::unique_ptr<Numeric>& p) const {
    if (p) return;
    p.reset(new Numeric(symbolic));
    p->set_executor(executor);
  }
};

GtluSolver::GtluSolver(Engine engine, KktMatrix& kkt, Options& options,
                       const Model& model, const SolverControls& controls,
                       Info& info, Iterate& it, const Logger& logger,
                       const Control& control)
    : engine_{engine},
      kkt_{kkt},
      options_{options},
      model_{model},
      controls_{controls},
      info_{info},
      it_{it},
      history_{it.history},
      logger_{logger},
      control_{control},
      data_{new Data} {}

GtluSolver::~GtluSolver() = default;

std::atomic<Int> GtluSolver::test_fail_at{0};
std::atomic<double> GtluSolver::test_double_double_max_flops{
    kDoubleDoubleMaxFlops};

bool GtluSolver::preferred(const Model& model) {
  const HighsSparseMatrix& A = model.A();
  Int short_columns = 0;
  for (Int j = 0; j < A.num_col_; ++j)
    if (A.start_[j + 1] - A.start_[j] <= kReduction) ++short_columns;
  return short_columns >= A.num_col_ / 2 &&
         A.num_col_ - short_columns + A.num_row_ >= kAutoMinSize;
}

bool GtluSolver::denseFactor() const {
  const double m = model_.m();
  return data_->symbolic->nnz_l() > kAutoMaxDensity * 0.5 * m * (m + 1.0);
}

// =========================================================================
// Analyse phase
// =========================================================================

Int GtluSolver::setup() {
  Clock clock;
  if (Int status = kkt_.buildASstructure()) return status;
  const Int status = analyse();
  const double time = clock.stop();
  info_.times[kAnalyseTime_AS] += time;
  info_.times[kAnalyseTime] += time;
  return status;
}

void GtluSolver::printSetup() const {
  std::stringstream log_stream;
  log_stream << textline("LDL^T backend:");
  if (engine_ == Engine::kGtlu)
    log_stream << "gtlu (" << data_->symbolic->kernels() << ")";
  else
    log_stream << "FactorHighs on the reduced system";
  log_stream << ", " << integer(data_->symbolic->eliminated()) << " of "
             << integer(model_.n()) << " columns eliminated\n";
  if (!options_.timeless_log)
    log_stream << textline("Analyse time:")
               << fix(info_.times[kAnalyseTime], 0, 2) << '\n';
  logger_.print(log_stream.str().c_str());
}

Int GtluSolver::analyse() {
  Data& d = *data_;
  const Int n = kkt_.ptrAS.size() - 1;
  if (kkt_.rowsAS.size() >
      static_cast<size_t>(std::numeric_limits<gtlu::Index>::max()))
    return kErrorOverflow;

  const int threads = highs::parallel::num_threads();
  // option parallel = "off"
  const bool parallel =
      threads > 1 &&
      options_.parallel[static_cast<Int>(ParallelTechnique::kTree)] !=
          ParallelType::kOff;

  // METIS of HiPO
  d.FH.setLogger(&logger_);
  d.FH.setBlockSize(options_.block_size);
  d.FH.setParallelMetis(threads > 1);
  d.FH.setStopCallback(
      [](void* data) -> int {
        return static_cast<GtluSolver*>(data)->control_.timeLimitReached();
      },
      this);
  auto metis = [&](const gtlu::Pattern& full) {
    std::vector<Int> ptr(1, 0), rows, perm(full.n);
    ptr.reserve(full.n + 1);
    rows.reserve(full.row_idx.size());
    for (gtlu::Index j = 0; j < full.n; ++j) {
      for (gtlu::Index el = full.col_ptr[j]; el < full.col_ptr[j + 1]; ++el)
        if (full.row_idx[el] != j) rows.push_back(full.row_idx[el]);
      ptr.push_back(rows.size());
    }
    std::vector<gtlu::Index> order;
    if (!d.FH.reorderMetis(full.n, rows.size(), rows.data(), ptr.data(),
                           perm.data(), true, options_.random_seed))
      order.assign(perm.begin(), perm.end());
    return order;
  };

  gtlu::Pattern lower;
  lower.n = n;
  lower.col_ptr =
      gtlu::IndexVector<gtlu::Index>(kkt_.ptrAS.begin(), kkt_.ptrAS.end());
  lower.row_idx =
      gtlu::IndexVector<gtlu::Index>(kkt_.rowsAS.begin(), kkt_.rowsAS.end());

  gtlu::qd::Options opts;
  opts.reduction = kReduction;
  opts.max_threads = parallel ? threads : 1;
  if (options_.ordering != kHipoAmdString) opts.orderings.push_back(metis);
  // AMD rarely gives the better factor of a large system, and may take longer
  // than METIS
  Int reduced_size = n;
  for (Int j = 0; j < model_.n(); ++j)
    if (kkt_.ptrAS[j + 1] - kkt_.ptrAS[j] <= opts.reduction + 1) --reduced_size;
  opts.amd =
      options_.ordering == kHipoAmdString ||
      (options_.ordering == kHighsChooseString && reduced_size <= kMaxSizeAmd);

  d.numeric.reset();
  d.numeric_dd.reset();
  auto symbolic = gtlu::qd::analyze(lower, model_.n(), opts);
  if (!symbolic) {
    logger_.printInfo("gtlu: %s\n", symbolic.error().message.c_str());
    return kErrorAnalyse;
  }
  if (control_.timeLimitReached()) return kErrorAnalyse;
  d.symbolic = *symbolic;

  std::vector<char> kept(n, 0);
  for (const gtlu::Index i : d.symbolic->origin()) kept[i] = 1;
  d.eliminated_nz = 0.0;
  for (Int j = 0; j < n; ++j)
    if (!kept[j]) d.eliminated_nz += kkt_.ptrAS[j + 1] - kkt_.ptrAS[j];

  if (engine_ == Engine::kGtlu) return kOk;

  const auto order = d.symbolic->origin();
  ReducedSystem& r = d.reduced;
  r.origin.assign(order.begin(), order.end());
  std::sort(r.origin.begin(), r.origin.end());
  if (!r.build(kkt_.ptrAS, kkt_.rowsAS)) return kErrorOverflow;
  const Int m = r.origin.size();
  std::vector<Int> perm(m), signs(m);
  for (Int i = 0; i < m; ++i) {
    perm[i] = r.position[order[i]];
    signs[i] = r.origin[i] < model_.n() ? -1 : 1;
  }
  d.S = Symbolic{};
  if (d.FH.analyse(d.S, m, r.rows.size(), r.rows.data(), r.ptr.data(),
                   signs.data(), perm.data()))
    return kErrorAnalyse;

  // as FactorHighsSolver::setParallelAfterSymbolic
  const bool apple =
      is_substring_case(HighsExtras::blas::getInfo()->provider, "apple");
  const bool tree = d.S.sn() > kParallelMinNumberSn &&
                    d.S.flops() > kParallelLargeFlopsThresh;
  const bool solve = parallel && d.S.size() > kParallelSolveMinSize;
  d.FH.setParallel(parallel && tree, parallel && !apple);
  d.FH.setParallelSolve(
      solve && d.S.solveTreeSpeedup() > kParallelForwardMinSpeedup,
      solve && d.S.solveTreeSpeedup() > kParallelBackwardMinSpeedup, solve);
  return kOk;
}

LinearSolver::Safer GtluSolver::saferFactorisation() {
  // The factors of the reduced system can grow by more than the digits of a
  // double, and then no pivots or ordering are of much help. The factorisation
  // is repeated in double-double, on the same analysis, and the next one is
  // plain again. If that one is not enough either, double-double stays for 1,
  // 3, 7, ... more, so that few factorisations are done twice.
  Data& d = *data_;
  if (engine_ != Engine::kGtlu || d.double_double || !d.symbolic)
    return Safer::kNone;
  if (d.symbolic->flops() > test_double_double_max_flops)
    return Safer::kOtherSolver;
  if (!d.numeric_dd) {
    // two doubles per entry, next to the factor held now
    const double bytes =
        2.0 * sizeof(double) * static_cast<double>(d.symbolic->stored_l());
    const double base = heldMemory();
    if (base + bytes > memoryLimit(base)) return Safer::kOtherSolver;
  }
  d.double_double = true;
  d.double_double_left = Int{1} << std::min<Int>(d.plain_failures, 10);
  ++d.plain_failures;
  valid_ = false;
  return Safer::kRefactorise;
}

void GtluSolver::alwaysDoubleDouble() { data_->always_double_double = true; }

double GtluSolver::heldMemory() const {
  return baseMemoryBytes(model_, &it_, &kkt_) + heldBytes();
}

double GtluSolver::memoryLimit(double base) const {
  double limit = options_.memory_limit;
  if (options_.limit_to_available_memory) {
    const double available = availableMemoryBytes();
    if (available >= 0) limit = std::min(limit, base + available);
  }
  return limit;
}

void GtluSolver::checkMemory() {
  // the factor is by far the largest part
  const double bytes =
      engine_ == Engine::kGtlu
          ? sizeof(double) * static_cast<double>(data_->symbolic->stored_l())
          : data_->S.memoryEstimate();
  const double base = heldMemory();
  if (base + bytes > memoryLimit(base)) {
    logger_.printw("HiPO requires an estimated %.1f GB, above the limit\n",
                   (base + bytes) / (1024.0 * 1024.0 * 1024.0));
    throw HighsPredictedOutOfMemory();
  }
}

// =========================================================================
// Factorise and solve
// =========================================================================

Int GtluSolver::factorAS(const std::vector<double>& scaling) {
  assert(!valid_);
  if (!kkt_.isAS() || !data_->symbolic) return kErrorFactorise;
  kkt_.buildASvalues(scaling);
  kkt_.staticReg(static_reg_);

  Data& d = *data_;
  if (++factorisations_ == test_fail_at) return kErrorFactorise;
  Clock clock;
  if (engine_ == Engine::kGtlu) {
    if (d.double_double_left > 0) {
      --d.double_double_left;
    } else if (!d.always_double_double) {
      // the last plain factorisation was good enough if it was not repeated
      if (!d.double_double) d.plain_failures = 0;
      d.double_double = false;
    }
    if (d.double_double)
      d.create(d.numeric_dd);
    else
      d.create(d.numeric);
    const auto result = d.withNumeric(
        [&](auto& f) { return f.factor(kkt_.valAS, static_reg_); });
    if (!result) {
      logger_.printInfo("gtlu: %s\n", result.error().message.c_str());
      return kErrorFactorise;
    }
  } else {
    ReducedSystem& r = d.reduced;
    r.values(kkt_.ptrAS, kkt_.valAS, static_reg_);
    d.FH.setRegularisationEntries(r.reg.data(), r.reg.size());
    if (d.FH.factorise(d.S, r.origin.size(), r.rows.size(), r.rows.data(),
                       r.ptr.data(), r.val.data()))
      return kErrorFactorise;
  }
  info_.times[kFactoriseTime] += clock.stop();
  info_.factor_number++;
  valid_ = true;
  return kOk;
}

Int GtluSolver::factorNE(const std::vector<double>&) { return kErrorFactorise; }

Int GtluSolver::solveNE(const std::vector<double>&, std::vector<double>&) {
  return kErrorSolve;
}

Int GtluSolver::solveAS(const std::vector<double>& rhs_x,
                        const std::vector<double>& rhs_y,
                        std::vector<double>& lhs_x,
                        std::vector<double>& lhs_y) {
  assert(valid_);
  const Int n = rhs_x.size();
  const Int m = rhs_y.size();
  std::vector<double>& b = as_buffer_;

  Clock clock;
  b.resize(n + m);
  forVector(n, [&](Int start, Int end) {
    std::copy(rhs_x.begin() + start, rhs_x.begin() + end, b.begin() + start);
  });
  forVector(m, [&](Int start, Int end) {
    std::copy(rhs_y.begin() + start, rhs_y.begin() + end,
              b.begin() + n + start);
  });
  info_.times[kInsertSplitTime] += clock.stop();

  clock.start();
  Data& d = *data_;
  if (engine_ == Engine::kGtlu) {
    if (!d.withNumeric([&](auto& f) { return f.solve(b).has_value(); }))
      return kErrorSolve;
  } else {
    ReducedSystem& r = d.reduced;
    const std::vector<Int>& ptr = kkt_.ptrAS;
    const std::vector<Int>& rows = kkt_.rowsAS;
    const std::vector<double>& val = kkt_.valAS;
    for (size_t i = 0; i < r.origin.size(); ++i) r.x[i] = b[r.origin[i]];
    for (size_t e = 0; e < r.eliminated.size(); ++e) {
      const Int j = r.eliminated[e];
      const double t = b[j] * r.inv_pivot[e];
      for (Int el = ptr[j] + 1; el < ptr[j + 1]; ++el)
        r.x[r.position[rows[el]]] -= val[el] * t;
    }
    if (d.FH.solve(r.x.data())) return kErrorSolve;
    for (size_t e = 0; e < r.eliminated.size(); ++e) {
      const Int j = r.eliminated[e];
      double t = b[j];
      for (Int el = ptr[j] + 1; el < ptr[j + 1]; ++el)
        t -= val[el] * r.x[r.position[rows[el]]];
      b[j] = t * r.inv_pivot[e];
    }
    for (size_t i = 0; i < r.origin.size(); ++i) b[r.origin[i]] = r.x[i];
  }
  info_.times[kSolveTime] += clock.stop();
  info_.solve_number++;
  history_.back().num_solves++;

  clock.start();
  lhs_x.resize(n);
  lhs_y.resize(m);
  forVector(n, [&](Int start, Int end) {
    std::copy(b.begin() + start, b.begin() + end, lhs_x.begin() + start);
  });
  forVector(m, [&](Int start, Int end) {
    std::copy(b.begin() + n + start, b.begin() + n + end,
              lhs_y.begin() + start);
  });
  info_.times[kInsertSplitTime] += clock.stop();
  return kOk;
}

// =========================================================================
// Other stuff
// =========================================================================

double GtluSolver::flops() const {
  return engine_ == Engine::kGtlu ? data_->symbolic->flops() : data_->S.flops();
}
double GtluSolver::spops() const {
  return engine_ == Engine::kGtlu ? 0.0 : data_->S.spops();
}
double GtluSolver::nz() const {
  return data_->eliminated_nz + (engine_ == Engine::kGtlu
                                     ? (double)data_->symbolic->nnz_l()
                                     : (double)data_->S.nz());
}

Int64 GtluSolver::heldBytes() const {
  const Data& d = *data_;
  const ReducedSystem& r = d.reduced;
  Int64 bytes = vectorBytes(static_reg_) + vectorBytes(as_buffer_);
  if (d.symbolic) bytes += d.symbolic->bytes();
  if (d.numeric) bytes += d.numeric->bytes();
  if (d.numeric_dd) bytes += d.numeric_dd->bytes();
  bytes += d.FH.heldBytes() + d.S.heldBytes() + vectorBytes(r.origin) +
           vectorBytes(r.position) + vectorBytes(r.eliminated) +
           vectorBytes(r.ptr) + vectorBytes(r.rows) + vectorBytes(r.val) +
           vectorBytes(r.reg) + vectorBytes(r.slot) + vectorBytes(r.product) +
           vectorBytes(r.inv_pivot) + vectorBytes(r.elim_pivot) +
           vectorBytes(r.x);
  return bytes;
}

void GtluSolver::getReg(std::vector<double>& Rp, std::vector<double>& Rd) {
  const Int n = model_.n();
  const Int m = model_.m();
  Rp.assign(static_reg_.begin(), static_reg_.begin() + n);
  Rd.assign(static_reg_.begin() + n, static_reg_.begin() + n + m);

  // The shift of a replaced pivot is an error of the factorisation. It is left
  // out, so that refinement corrects it.
  if (engine_ == Engine::kGtlu) return;
  const std::vector<double>& reg = data_->FH.regularisation();
  const std::vector<Int>& origin = data_->reduced.origin;
  for (size_t i = 0; i < origin.size(); ++i) {
    if (origin[i] < n)
      Rp[origin[i]] = -reg[i];
    else
      Rd[origin[i] - n] = reg[i];
  }
}

void GtluSolver::getFactorInfo(FactorInfo& info) {
  const Int n = model_.n();
  const Int m = model_.m();
  info.Px.resize(n);
  info.Py.resize(m);
  Data& d = *data_;

  if (engine_ == Engine::kGtlu) {
    // Pivots as computed, before they are replaced; the inertia counts those
    // of the wrong sign, even if none is left in the factor.
    const auto pivots = d.withNumeric([](const auto& f) { return f.pivots(); });
    const auto shift =
        d.withNumeric([](const auto& f) { return f.pivot_shift(); });
    const double inf = std::numeric_limits<double>::infinity();
    Int wrong_x = 0;
    Int wrong_y = 0;
    Int num_2x2_rows = 0;
    Int num_2x2_x = 0;
    for (Int j = 0; j < n; ++j) {
      if (std::isinf(pivots[j])) {
        info.Px[j] = inf;
        ++num_2x2_rows;
        ++num_2x2_x;
        continue;
      }
      const double p = shift[j] - pivots[j];
      info.Px[j] = p - static_reg_[j];
      if (p <= 0.0) ++wrong_x;
    }
    for (Int i = 0; i < m; ++i) {
      if (std::isinf(pivots[n + i])) {
        info.Py[i] = inf;
        ++num_2x2_rows;
        continue;
      }
      const double p = pivots[n + i] - shift[n + i];
      info.Py[i] = p - static_reg_[n + i];
      if (p <= 0.0) ++wrong_y;
    }
    // a 2x2 pivot has one eigenvalue of each sign
    info.num_2x2 = num_2x2_rows / 2;
    info.num_neg = (n - num_2x2_x) - wrong_x + wrong_y + info.num_2x2;
    info.num_pos = n + m - info.num_neg;
    info.num_zero = 0;
    return;
  }

  d.FH.getInfo(d.fh_info);
  const ReducedSystem& r = d.reduced;
  for (size_t i = 0; i < r.origin.size(); ++i) {
    const double p = d.fh_info.unreg_pivots[i];
    if (r.origin[i] < n)
      info.Px[r.origin[i]] = -p;
    else
      info.Py[r.origin[i] - n] = p;
  }
  for (size_t e = 0; e < r.eliminated.size(); ++e) {
    const Int j = r.eliminated[e];
    info.Px[j] = -r.elim_pivot[e] - static_reg_[j];
  }
  info.num_2x2 = d.fh_info.num_2x2;
  info.num_pos = d.fh_info.num_pos;
  info.num_neg = d.fh_info.num_neg + static_cast<Int>(r.eliminated.size());
  info.num_zero = d.fh_info.num_zero;
}

}  // namespace hipo

#endif  // HIGHS_WITH_GTLU
