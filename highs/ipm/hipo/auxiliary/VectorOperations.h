#ifndef HIPO_VECTOR_OPERATIONS_H
#define HIPO_VECTOR_OPERATIONS_H

#include <algorithm>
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

}  // namespace hipo

#endif