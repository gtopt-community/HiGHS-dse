#include "GraphReduction.h"

#include <cassert>
#include <utility>

namespace hipo {

void GraphReduction::run(Int n, const Int* ptr, const Int* rows) {
  eliminated_.clear();
  core_.clear();

  // The adjacency list of v is in the first degree[v] entries from ptr[v]. An
  // elimination replaces entries or removes them, so lists never grow.
  // twin[p] is the position of edge (u,v) in the list of u, if p is its
  // position in the list of v, so that edges are found without searching.
  const Int nz = ptr[n];
  std::vector<Int> adj(rows, rows + nz);
  std::vector<Int> degree(n);
  for (Int v = 0; v < n; ++v) degree[v] = ptr[v + 1] - ptr[v];

  std::vector<Int> twin(nz);
  {
    std::vector<Int> next(ptr, ptr + n);
    std::vector<Int> source(nz), transposed(nz);
    // transpose of the graph: position in rows of each entry, sorted by column
    for (Int v = 0; v < n; ++v)
      for (Int p = ptr[v]; p < ptr[v + 1]; ++p) {
        const Int q = next[rows[p]]++;
        source[q] = v;
        transposed[q] = p;
      }
    // entry q of the transpose of u is the edge (source[q], u), at position
    // transposed[q]; find the same edge in the list of u
    std::vector<Int> position(n, -1);
    for (Int u = 0; u < n; ++u) {
      for (Int p = ptr[u]; p < ptr[u + 1]; ++p) position[rows[p]] = p;
      for (Int q = ptr[u]; q < ptr[u + 1]; ++q)
        twin[transposed[q]] = position[source[q]];
    }
  }

  // remove the entry at position p of the list of v
  auto removeEntry = [&](Int v, Int p) {
    const Int last = ptr[v] + --degree[v];
    if (p != last) {
      adj[p] = adj[last];
      twin[p] = twin[last];
      twin[twin[p]] = p;
    }
  };

  auto adjacent = [&](Int u, Int v) {
    if (degree[u] > degree[v]) std::swap(u, v);
    for (Int p = ptr[u]; p < ptr[u] + degree[u]; ++p)
      if (adj[p] == v) return true;
    return false;
  };

  std::vector<char> removed(n, 0);
  std::vector<Int> stack;
  for (Int start = 0; start < n; ++start) {
    stack.push_back(start);
    while (!stack.empty()) {
      const Int v = stack.back();
      stack.pop_back();
      if (removed[v] || degree[v] > 2) continue;

      removed[v] = 1;
      eliminated_.push_back(v);
      if (degree[v] == 0) continue;

      const Int p1 = ptr[v];
      const Int u1 = adj[p1];
      if (degree[v] == 1) {
        removeEntry(u1, twin[p1]);
        if (degree[u1] <= 2) stack.push_back(u1);
        continue;
      }

      const Int p2 = p1 + 1;
      const Int u2 = adj[p2];
      if (adjacent(u1, u2)) {
        removeEntry(u1, twin[p1]);
        removeEntry(u2, twin[p2]);
        if (degree[u1] <= 2) stack.push_back(u1);
        if (degree[u2] <= 2) stack.push_back(u2);
      } else {
        // the edges to v become the edge between its neighbours
        const Int q1 = twin[p1];
        const Int q2 = twin[p2];
        adj[q1] = u2;
        adj[q2] = u1;
        twin[q1] = q2;
        twin[q2] = q1;
      }
    }
  }

  // build the core
  std::vector<Int> index(n, -1);
  Int64 core_nz = 0;
  for (Int v = 0; v < n; ++v) {
    if (removed[v]) continue;
    index[v] = core_.size();
    core_.push_back(v);
    core_nz += degree[v];
  }
  core_ptr_.assign(1, 0);
  core_rows_.clear();
  core_ptr_.reserve(core_.size() + 1);
  core_rows_.reserve(core_nz);
  for (Int v : core_) {
    for (Int p = ptr[v]; p < ptr[v] + degree[v]; ++p) {
      assert(!removed[adj[p]]);
      core_rows_.push_back(index[adj[p]]);
    }
    core_ptr_.push_back(core_rows_.size());
  }
}

}  // namespace hipo
