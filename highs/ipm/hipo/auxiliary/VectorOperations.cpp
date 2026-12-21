#include "VectorOperations.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace hipo {

void vectorAdd(std::vector<double>& v1, double alpha,
               const std::vector<double>& v2, double beta) {
  forVector(static_cast<Int>(v1.size()), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) v1[i] = alpha * v1[i] + beta * v2[i];
  });
}

void vectorAdd(std::vector<double>& v1, const double alpha) {
  forVector(static_cast<Int>(v1.size()), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) v1[i] += alpha;
  });
}

void vectorDivide(std::vector<double>& v1, const std::vector<double>& v2) {
  forVector(static_cast<Int>(v1.size()), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) v1[i] /= v2[i];
  });
}

void vectorScale(std::vector<double>& v1, double alpha) {
  forVector(static_cast<Int>(v1.size()), [&](Int start, Int end) {
    for (Int i = start; i < end; ++i) v1[i] *= alpha;
  });
}

double dotProd(const std::vector<double>& v1, const std::vector<double>& v2) {
  double result{};
  for (Int i = 0; i < static_cast<Int>(v1.size()); ++i) {
    result += v1[i] * v2[i];
  }
  return result;
}

double norm2(const std::vector<double>& x) {
  double norm{};
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i) {
    norm += (x[i] * x[i]);
  }
  return std::sqrt(norm);
}

double infNorm(const std::vector<double>& x) {
  return infNorms<1>(static_cast<Int>(x.size()), {{x.data()}})[0];
}

bool isNanVector(const std::vector<double>& x) {
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i) {
    if (std::isnan(x[i])) return true;
  }
  return false;
}

bool isInfVector(const std::vector<double>& x) {
  for (Int i = 0; i < static_cast<Int>(x.size()); ++i) {
    if (std::isinf(x[i])) return true;
  }
  return false;
}

bool isFinite(const double* x, Int start, Int end) {
  // The exponent of nan and infinity has all bits set, so adding one to it
  // carries to the sign bit. No branches, so that the loop can be vectorised.
  const std::uint64_t exponent = 0x7ff0000000000000ull;
  const std::uint64_t one = 0x0010000000000000ull;
  std::uint64_t carry = 0;
  for (Int i = start; i < end; ++i) {
    std::uint64_t bits;
    std::memcpy(&bits, &x[i], sizeof(bits));
    carry |= (bits & exponent) + one;
  }
  return !(carry >> 63);
}

}  // namespace hipo
