/*
 * Private experiment (exp/basis-dump, never pushed): dump the linear
 * systems HiGHS factors, for the gtopt-lu literature corpus.
 *
 * Active only when HIGHS_LU_DUMP_DIR is set.  Everything goes into that
 * directory:
 *   events.txt           one line per event (see below)
 *   A_<k>.mtx            the simplex LP matrix as HEkk holds it (scaled)
 *   A_<k>_scale.txt      "row" / "col" scale vectors when the LP is scaled
 *   ipxA_<k>.mtx         IPX's internal model matrix AI = [A I]
 *   ipxW_<k>.txt         IPX diagonal W (normal matrix AI W AI^T)
 *   ipxD_<k>.txt         IPX basis-preconditioner column scales
 *   hipo_<k>.mtx         HiPO augmented / normal matrix, lower triangle
 * events.txt lines:
 *   S <solve> A <k> m n          HEkk::solve, LP matrix id k
 *   I <inv> <m> idx...           basicIndex_ at an INVERT (before rank fix)
 *   R <inv> <rank_def> idx...    basicIndex_ after every INVERT (pivot order;
 *                                rank_def > 0: singular columns replaced)
 *   U <var_in> <row_out>         basis change (Forrest-Tomlin update)
 *   XA <k> m n                   IPX model matrix
 *   XW <iter> <k>                IPX KKTSolverDiag factorize, W file k
 *   XB <iter> <k> m idx...       IPX KKTSolverBasis basis + scale file k
 *   H <k> AS|NE n nz <reg_primal> <reg_dual>   HiPO factorise
 * Limit: HIGHS_LU_DUMP_MAX (default 4000) INVERT / factorize events.
 */
#ifndef UTIL_HIGHS_LU_DUMP_H_
#define UTIL_HIGHS_LU_DUMP_H_

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace highs_lu_dump {

struct State {
  std::mutex mutex;
  std::string dir;
  FILE* events = nullptr;
  long max_events = 4000;
  long num_events = 0;
  long next_id = 0;
  uint64_t last_a_hash = 0;
  long last_a_id = -1;
  long solve_count = 0;
  long invert_count = 0;
  bool init = false;
};

inline State& state() {
  static State s;
  return s;
}

// call with the mutex held
inline bool activeLocked() {
  State& s = state();
  if (!s.init) {
    s.init = true;
    const char* d = std::getenv("HIGHS_LU_DUMP_DIR");
    if (d != nullptr && *d != '\0') {
      s.dir = d;
      const char* mx = std::getenv("HIGHS_LU_DUMP_MAX");
      if (mx != nullptr) s.max_events = std::atol(mx);
      s.events = std::fopen((s.dir + "/events.txt").c_str(), "w");
    }
  }
  return s.events != nullptr;
}

inline bool budgetLocked() {
  State& s = state();
  return s.num_events < s.max_events;
}

inline std::string path(const std::string& name) {
  return state().dir + "/" + name;
}

template <typename I>
uint64_t hashCsc(I ncol, I nrow, const I* start, const I* index,
                 const double* value) {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&h](uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(static_cast<uint64_t>(ncol));
  mix(static_cast<uint64_t>(nrow));
  const I nz = start[ncol];
  for (I j = 0; j <= ncol; ++j) mix(static_cast<uint64_t>(start[j]));
  for (I p = 0; p < nz; ++p) {
    mix(static_cast<uint64_t>(index[p]));
    uint64_t bits = 0;
    static_assert(sizeof(double) == sizeof(uint64_t), "");
    __builtin_memcpy(&bits, &value[p], sizeof(bits));
    mix(bits);
  }
  return h;
}

template <typename I>
void writeCsc(const std::string& file, I nrow, I ncol, const I* start,
              const I* index, const double* value, bool symmetric_lower) {
  FILE* f = std::fopen(file.c_str(), "w");
  if (f == nullptr) return;
  const I nz = start[ncol];
  std::fprintf(f, "%%%%MatrixMarket matrix coordinate real %s\n",
               symmetric_lower ? "symmetric" : "general");
  std::fprintf(f, "%ld %ld %ld\n", static_cast<long>(nrow),
               static_cast<long>(ncol), static_cast<long>(nz));
  for (I j = 0; j < ncol; ++j)
    for (I p = start[j]; p < start[j + 1]; ++p) {
      long r = static_cast<long>(index[p]);
      long c = static_cast<long>(j);
      if (symmetric_lower && r < c) std::swap(r, c);
      std::fprintf(f, "%ld %ld %.17g\n", r + 1, c + 1, value[p]);
    }
  std::fclose(f);
}

inline void writeVector(const std::string& file, const char* tag,
                        const double* v, long n, bool append) {
  FILE* f = std::fopen(file.c_str(), append ? "a" : "w");
  if (f == nullptr) return;
  std::fprintf(f, "%s %ld\n", tag, n);
  for (long i = 0; i < n; ++i) std::fprintf(f, "%.17g\n", v[i]);
  std::fclose(f);
}

template <typename I>
void writeIndexLine(FILE* f, const I* idx, long n) {
  for (long i = 0; i < n; ++i)
    std::fprintf(f, " %ld", static_cast<long>(idx[i]));
  std::fputc('\n', f);
}

// ---- simplex (HEkk) ----

template <typename I>
void onSimplexSolve(I nrow, I ncol, const I* start, const I* index,
                    const double* value, bool scaled, const double* row_scale,
                    const double* col_scale) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked() || !budgetLocked()) return;
  State& s = state();
  const uint64_t h = hashCsc(ncol, nrow, start, index, value);
  if (h != s.last_a_hash || s.last_a_id < 0) {
    s.last_a_hash = h;
    s.last_a_id = s.next_id++;
    const std::string k = std::to_string(s.last_a_id);
    writeCsc(path("A_" + k + ".mtx"), nrow, ncol, start, index, value, false);
    if (scaled && row_scale != nullptr && col_scale != nullptr) {
      const std::string sf = path("A_" + k + "_scale.txt");
      writeVector(sf, "row", row_scale, nrow, false);
      writeVector(sf, "col", col_scale, ncol, true);
    }
  }
  std::fprintf(s.events, "S %ld A %ld %ld %ld\n", s.solve_count++,
               s.last_a_id, static_cast<long>(nrow), static_cast<long>(ncol));
}

template <typename I>
void onInvert(const I* basic_index, I m) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked() || !budgetLocked()) return;
  State& s = state();
  ++s.num_events;
  std::fprintf(s.events, "I %ld %ld", s.invert_count++, static_cast<long>(m));
  writeIndexLine(s.events, basic_index, m);
}

template <typename I>
void onRankFix(const I* basic_index, I m, I rank_deficiency) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked()) return;
  State& s = state();
  std::fprintf(s.events, "R %ld %ld", s.invert_count - 1,
               static_cast<long>(rank_deficiency));
  writeIndexLine(s.events, basic_index, m);
}

template <typename I>
void onUpdate(I variable_in, I row_out) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked() || !budgetLocked()) return;
  std::fprintf(state().events, "U %ld %ld\n", static_cast<long>(variable_in),
               static_cast<long>(row_out));
}

// ---- IPX ----

template <typename I>
void onIpxModel(I nrow, I ncol, const I* start, const I* index,
                const double* value) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked()) return;
  State& s = state();
  const uint64_t h = hashCsc(ncol, nrow, start, index, value);
  if (h == s.last_a_hash && s.last_a_id >= 0) return;
  s.last_a_hash = h;
  s.last_a_id = s.next_id++;
  writeCsc(path("ipxA_" + std::to_string(s.last_a_id) + ".mtx"), nrow, ncol,
           start, index, value, false);
  std::fprintf(s.events, "XA %ld %ld %ld\n", s.last_a_id,
               static_cast<long>(nrow), static_cast<long>(ncol));
}

inline void onIpxDiag(long iter, const double* w, long n) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked() || !budgetLocked()) return;
  State& s = state();
  ++s.num_events;
  const long k = s.next_id++;
  writeVector(path("ipxW_" + std::to_string(k) + ".txt"), "W", w, n, false);
  std::fprintf(s.events, "XW %ld %ld\n", iter, k);
}

template <typename I>
void onIpxBasis(long iter, const double* d, long n, const I* basis, long m) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked() || !budgetLocked()) return;
  State& s = state();
  ++s.num_events;
  const long k = s.next_id++;
  writeVector(path("ipxD_" + std::to_string(k) + ".txt"), "D", d, n, false);
  std::fprintf(s.events, "XB %ld %ld %ld", iter, k, m);
  writeIndexLine(s.events, basis, m);
}

// ---- HiPO ----

template <typename I>
void onHipo(const char* kind, I n, const I* ptr, const I* rows,
            const double* val, double reg_primal, double reg_dual) {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (!activeLocked() || !budgetLocked()) return;
  State& s = state();
  ++s.num_events;
  const long k = s.next_id++;
  writeCsc(path("hipo_" + std::to_string(k) + ".mtx"), n, n, ptr, rows, val,
           true);
  std::fprintf(s.events, "H %ld %s %ld %ld %.17g %.17g\n", k, kind,
               static_cast<long>(n), static_cast<long>(ptr[n]), reg_primal,
               reg_dual);
  std::fflush(s.events);
}

inline void flush() {
  std::lock_guard<std::mutex> lock(state().mutex);
  if (state().events != nullptr) std::fflush(state().events);
}

}  // namespace highs_lu_dump

#endif
