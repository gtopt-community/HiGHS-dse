#ifndef HIPO_V1_FACTORHIGHS_RETURN_VALUES_H
#define HIPO_V1_FACTORHIGHS_RETURN_VALUES_H

namespace hipo_v1 {

enum RetValue {
  kRetOk,
  kRetInvalidInput,
  kRetOutOfMemory,
  kRetInvalidPivot,
  kRetOrderingError,
  kRetIntOverflow,
  kRetInvalidPointer,
  kRetGeneric
};

}

#endif