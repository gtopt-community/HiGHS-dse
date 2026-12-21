#ifndef HIPO_VECTOR_OPERATIONS_H
#define HIPO_VECTOR_OPERATIONS_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include "ipm/hipo/auxiliary/IntConfig.h"
#include "parallel/HighsParallel.h"

namespace hipo {

// =======================================================================
// PARALLEL LOOPS
// =======================================================================
// Long vectors are split in chunks of fixed length, so that the result does
// not depend on the number of threads. Short ones are not worth a task.
const Int kVectorChunk = 1 << 14;
const Int kVectorParallelMin = 1 << 16;

inline bool parallelVector(Int n) {
  return n >= kVectorParallelMin && highs::parallel::num_threads() > 1;
}

// Call f(start, end) on ranges that cover [0, n). f must not depend on the way
// in which the ranges are chosen.
template <typename F>
void forVector(Int n, F&& f) {
  if (parallelVector(n))
    highs::parallel::for_each(0, n, f, kVectorChunk);
  else
    f(0, n);
}

// Maximum of the nonnegative values f(start, end) on ranges that cover [0, n).
// As in std::max(max, f), nan is ignored.
template <typename F>
double maxVector(Int n, F&& f) {
  if (!parallelVector(n)) return std::max(0.0, f(0, n));
  const Int chunks = (n - 1) / kVectorChunk + 1;
  std::vector<double> local(chunks);
  highs::parallel::for_each(0, chunks, [&](Int first, Int last) {
    for (Int c = first; c < last; ++c)
      local[c] = f(c * kVectorChunk, std::min(n, (c + 1) * kVectorChunk));
  });
  double max = 0.0;
  for (double v : local) max = std::max(max, v);
  return max;
}

// Reduction of f(start, end) on ranges that cover [0, n), combined in order.
// The ranges do not depend on the number of threads. T must be such that
// combining it on any set of ranges gives the same result as on [0, n), e.g.
// counters and extremes, but not sums of doubles.
template <typename T, typename F, typename C>
T reduceVector(Int n, F&& f, C&& combine) {
  if (!parallelVector(n)) return f(0, n);
  const Int chunks = (n - 1) / kVectorChunk + 1;
  std::vector<T> local(chunks);
  highs::parallel::for_each(0, chunks, [&](Int first, Int last) {
    for (Int c = first; c < last; ++c)
      local[c] = f(c * kVectorChunk, std::min(n, (c + 1) * kVectorChunk));
  });
  T result = local[0];
  for (Int c = 1; c < chunks; ++c) combine(result, local[c]);
  return result;
}

// v.assign(n, value), without initialising the entries twice
template <typename T>
void vectorFill(std::vector<T>& v, Int n, T value) {
  if (static_cast<Int>(v.size()) != n) {
    v.assign(n, value);
    return;
  }
  T* p = v.data();
  forVector(n,
            [=](Int start, Int end) { std::fill(p + start, p + end, value); });
}

// v = src
template <typename T>
void vectorCopy(std::vector<T>& v, const std::vector<T>& src) {
  if (v.size() != src.size()) {
    v = src;
    return;
  }
  T* p = v.data();
  const T* q = src.data();
  forVector(static_cast<Int>(v.size()), [=](Int start, Int end) {
    std::copy(q + start, q + end, p + start);
  });
}

// max_i |x[i]| for start <= i < end. As in std::max(max, |x[i]|), nan is
// ignored. A few independent maxima are kept, so that the loop can be
// vectorised without assumptions on nan.
inline double maxAbs(const double* x, Int start, Int end) {
  const Int kLanes = 16;
  double lane[kLanes] = {};
  Int i = start;
  for (; i + kLanes <= end; i += kLanes)
    for (Int k = 0; k < kLanes; ++k) {
      const double v = std::fabs(x[i + k]);
      lane[k] = lane[k] < v ? v : lane[k];
    }
  double max = 0.0;
  for (; i < end; ++i) max = std::max(max, std::fabs(x[i]));
  for (Int k = 0; k < kLanes; ++k) max = std::max(max, lane[k]);
  return max;
}

// Infinity norms of K vectors of length n, with one parallel loop. On short
// ranges, waking up the threads costs more than the norms.
template <std::size_t K>
std::array<double, K> infNorms(Int n, const std::array<const double*, K>& x) {
  std::array<double, K> max{};
  if (!parallelVector(n)) {
    for (std::size_t k = 0; k < K; ++k) max[k] = maxAbs(x[k], 0, n);
    return max;
  }
  const Int chunks = (n - 1) / kVectorChunk + 1;
  std::vector<std::array<double, K>> local(chunks);
  highs::parallel::for_each(0, chunks, [&](Int first, Int last) {
    for (Int c = first; c < last; ++c) {
      const Int start = c * kVectorChunk;
      const Int end = std::min(n, start + kVectorChunk);
      for (std::size_t k = 0; k < K; ++k)
        local[c][k] = maxAbs(x[k], start, end);
    }
  });
  for (const std::array<double, K>& chunk : local)
    for (std::size_t k = 0; k < K; ++k) max[k] = std::max(max[k], chunk[k]);
  return max;
}

// Keep in a the largest entries of a and b
template <std::size_t K>
void keepMax(std::array<double, K>& a, const std::array<double, K>& b) {
  for (std::size_t k = 0; k < K; ++k) a[k] = std::max(a[k], b[k]);
}

// =======================================================================
// COMPONENT-WISE VECTOR OPERATIONS
// =======================================================================

// v1[i] = alpha * v1[i] + beta * v2[i]
void vectorAdd(std::vector<double>& v1, double alpha,
               const std::vector<double>& v2, double beta);

// v1[i] + alpha
void vectorAdd(std::vector<double>& v1, const double alpha);

// v1[i] / v2[i]
void vectorDivide(std::vector<double>& v1, const std::vector<double>& v2);

// v1[i] * alpha
void vectorScale(std::vector<double>& v1, double alpha);

// =======================================================================

double dotProd(const std::vector<double>& v1, const std::vector<double>& v2);

double norm2(const std::vector<double>& x);

double infNorm(const std::vector<double>& x);

bool isNanVector(const std::vector<double>& x);

bool isInfVector(const std::vector<double>& x);

// True if no entry of the K vectors, of length n, is nan or infinite
bool isFinite(const double* x, Int start, Int end);
template <std::size_t K>
bool allFinite(Int n, const std::array<const double*, K>& x) {
  return reduceVector<char>(
      n,
      [&](Int start, Int end) -> char {
        bool finite = true;
        for (const double* v : x) finite = finite && isFinite(v, start, end);
        return finite;
      },
      [](char& a, char b) { a = a && b; });
}

}  // namespace hipo

#endif