#ifndef HIPO_GTLU_SOLVER_H
#define HIPO_GTLU_SOLVER_H

#include "HConfig.h"

#ifdef HIGHS_WITH_GTLU

#include <atomic>
#include <memory>

#include "Control.h"
#include "Info.h"
#include "Iterate.h"
#include "IterationHistory.h"
#include "KktMatrix.h"
#include "LinearSolver.h"
#include "Model.h"

namespace hipo {

// Factorisation of the augmented system after a partial reduction to the normal
// equations: the columns of A with at most c entries, and a diagonal block of
// their own, are eliminated before the analyse phase. The reduction and its
// ordering come from gtlu (gtlu::qd). The reduced system is factorised by
// - gtlu::qd (option hipo_ldlt_backend = "gtlu"), or
// - FactorHighs ("native_reduced"), to measure the reduction on its own.
//
// When a direction is inaccurate, saferFactorisation moves gtlu to
// double-double arithmetic (gtlu::qd::NumericDD) for one factorisation, or for
// a few when that happens again and again; the analysis stays.
class GtluSolver : public LinearSolver {
 public:
  enum class Engine { kGtlu, kFactorHighs };

  GtluSolver(Engine engine, KktMatrix& kkt, Options& options,
             const Model& model, const SolverControls& controls, Info& info,
             Iterate& it, const Logger& logger, const Control& control);
  ~GtluSolver() override;

  Int factorAS(const std::vector<double>& scaling) override;
  Int factorNE(const std::vector<double>& scaling) override;
  Int solveNE(const std::vector<double>& rhs,
              std::vector<double>& lhs) override;
  Int solveAS(const std::vector<double>& rhs_x,
              const std::vector<double>& rhs_y, std::vector<double>& lhs_x,
              std::vector<double>& lhs_y) override;
  Int setup() override;
  void checkMemory() override;
  void clear() override { valid_ = false; }
  double flops() const override;
  double spops() const override;
  double nz() const override;
  Int64 heldBytes() const override;
  void getReg(std::vector<double>& Rp, std::vector<double>& Rd) override;
  void getFactorInfo(FactorInfo& info) override;
  LinearSolverType type() const override {
    return engine_ == Engine::kGtlu ? kGtluType : kReducedType;
  }
  Safer saferFactorisation() override;
  // never go back to plain doubles
  void alwaysDoubleDouble();

  // Rules of hipo_ldlt_backend = "auto", all symbolic: before the analyse phase
  // the reduction must remove most columns and leave a system that is not
  // small, and after it the factor must not be close to dense.
  static bool preferred(const Model& model);
  bool denseFactor() const;

  void printSetup() const;

  // For tests: every solver fails at this factorisation, if not 0
  static std::atomic<Int> test_fail_at;
  // For tests: operations of the factor above which there is no double-double
  static std::atomic<double> test_double_double_max_flops;

 private:
  struct Data;

  Int analyse();
  double heldMemory() const;
  double memoryLimit(double base) const;

  const Engine engine_;
  KktMatrix& kkt_;
  Options& options_;
  const Model& model_;
  const SolverControls& controls_;
  Info& info_;
  const Iterate& it_;
  IterationHistory& history_;
  const Logger& logger_;
  const Control& control_;

  Int factorisations_ = 0;

  std::vector<double> static_reg_;
  std::vector<double> as_buffer_;
  std::unique_ptr<Data> data_;
};

}  // namespace hipo

#endif  // HIGHS_WITH_GTLU

#endif
