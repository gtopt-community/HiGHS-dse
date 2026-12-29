#ifndef HIPO_OPTION_H
#define HIPO_OPTION_H

#include "Parameters.h"
#include "io/HighsIO.h"
#include "lp_data/HConst.h"
#include "lp_data/HighsOptions.h"

namespace hipo {

enum class ParallelType { kOff, kChoose, kOn };

struct Options {
  // Solver options
  std::string nla = kHighsChooseString;
  std::string crossover = kHighsOffString;
  std::string ordering = kHighsChooseString;
  std::string factor = kHighsChooseString;
  std::string ldlt_backend = kHipoLdltNative;
  bool double_double_retry = false;

  // Ipm parameters
  Int max_iter = kMaxIterDefault;
  double feasibility_tol = kIpmTolDefault;
  double optimality_tol = kIpmTolDefault;
  double crossover_tol = kIpmTolDefault;
  // Crossover from HiPO's final point without IPX iterations when it stops
  // optimal with infeasibility after dropping up to this value: 0 => off
  double crossover_shortcut_tol = 0.0;
  bool refine_with_ipx = true;
  // Crossover from the IPX refinement's final iterate when it stops with no
  // progress (HighsOptions::ipm_no_progress_crossover[_tolerance])
  bool no_progress_crossover = true;
  double no_progress_crossover_tol = 1e-3;
  // IPX iterations at a feasible and optimal iterate before crossover
  // (HighsOptions::ipm_crossover_start_max_optimal_iterations): < 0 => no limit
  Int crossover_start_max_optimal_iter = -1;
  double crossover_start_max_residual_factor = 10.0;
  bool limit_to_available_memory = false;
  double memory_limit = kHighsInf;
  double time_limit = -1.0;
  Int block_size = 0;
  Int random_seed = 0;
  ParallelType parallel[static_cast<Int>(ParallelTechnique::kCount)];

  // Logging
  bool display = true;
  bool timeless_log = false;
  const HighsLogOptions* log_options = nullptr;

  inline bool getParallel(ParallelTechnique bit) const {
    return static_cast<bool>(parallel[static_cast<Int>(bit)]);
  }
  inline void setParallel(ParallelTechnique bit, ParallelType type) {
    parallel[static_cast<Int>(bit)] = type;
  }
  inline void chooseParallel(ParallelTechnique bit, bool default_behaviour) {
    ParallelType type_default =
        default_behaviour ? ParallelType::kOn : ParallelType::kOff;
    if (parallel[static_cast<Int>(bit)] == ParallelType::kChoose)
      setParallel(bit, type_default);
  }
};

inline bool testParallelBit(Int option, Int bit) { return option & (1 << bit); }

}  // namespace hipo

#endif