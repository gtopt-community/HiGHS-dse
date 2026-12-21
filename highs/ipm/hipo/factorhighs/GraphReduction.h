#ifndef FACTORHIGHS_GRAPH_REDUCTION_H
#define FACTORHIGHS_GRAPH_REDUCTION_H

#include <vector>

#include "ipm/hipo/auxiliary/IntConfig.h"

namespace hipo {

// Reduction of a graph before nested dissection.
//
// Vertices of degree at most two are eliminated, repeatedly: with degree zero
// or one there is no fill-in, and with degree two the neighbours become
// adjacent, so the number of edges never grows. In the graphs of the augmented
// system of LPs these are often most of the vertices (columns with one or two
// entries, and what they leave). The remaining graph, the core, has the same
// fill-in as the original one after these eliminations, and is all that needs
// a nested dissection.
//
// The idea is in Ost, Schulz, Strash, "Engineering data reduction for nested
// dissection", ALENEX 2021.
class GraphReduction {
  std::vector<Int> eliminated_{};
  std::vector<Int> core_{};
  std::vector<Int> core_ptr_{};
  std::vector<Int> core_rows_{};

 public:
  // Reduce the graph of n vertices, given by the full adjacency lists, without
  // diagonal entries and duplicates.
  void run(Int n, const Int* ptr, const Int* rows);

  // vertices eliminated, in order
  const std::vector<Int>& eliminated() const { return eliminated_; }

  // vertices of the core, and its graph, that uses the positions in core()
  const std::vector<Int>& core() const { return core_; }
  const std::vector<Int>& corePtr() const { return core_ptr_; }
  const std::vector<Int>& coreRows() const { return core_rows_; }
};

}  // namespace hipo

#endif
