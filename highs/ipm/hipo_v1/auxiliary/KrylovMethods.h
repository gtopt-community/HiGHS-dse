#ifndef HIPO_V1_KRYLOV_METHODS_H
#define HIPO_V1_KRYLOV_METHODS_H

#include <vector>

#include "ipm/hipo_v1/auxiliary/IntConfig.h"

namespace hipo_v1 {

// Abstract class for matrices inside of a Krylov method
class AbstractMatrix {
 public:
  virtual void apply(std::vector<double>& x) const = 0;
};

// =================
// Krylov solvers
// =================

Int Gmres(const AbstractMatrix* M, const AbstractMatrix* P,
          const std::vector<double>& b, std::vector<double>& x, double tol,
          Int maxit);

Int Cg(const AbstractMatrix* M, const AbstractMatrix* P,
       const std::vector<double>& b, std::vector<double>& x, double tol,
       Int maxit);

}  // namespace hipo_v1

#endif