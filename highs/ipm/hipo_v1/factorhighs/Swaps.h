#ifndef HIPO_V1_FACTORHIGHS_SWAPS_H
#define HIPO_V1_FACTORHIGHS_SWAPS_H

#include "DataCollector.h"
#include "ipm/hipo_v1/auxiliary/IntConfig.h"

namespace hipo_v1 {

void permuteWithSwaps(double* x, const Int* swaps, Int n, bool reverse = false);

void swapCols(char uplo, Int n, double* A, Int lda, Int i, Int j, Int* swaps,
              Int* sign, DataCollector& data);

void applySwaps(const Int* swaps, Int nrow, Int ncol, double* R,
                DataCollector& data);

}  // namespace hipo_v1

#endif