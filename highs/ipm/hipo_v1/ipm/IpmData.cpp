#include "IpmData.h"

namespace hipo_v1 {

void IpmData::append() { record.push_back({}); }
IpmIterData& IpmData::back() { return record.back(); }

}  // namespace hipo_v1
