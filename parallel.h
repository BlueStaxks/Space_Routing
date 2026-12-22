#pragma once
// One shared pool of CPU threads for the independent pieces of the route search.
//
// parallelFor(n, fn) runs fn(0) ... fn(n-1) on the pool and on the calling thread, and returns when all
// of them are done. Calls may nest: the caller always works on its own job, so nothing can wait forever.
// fn must only write to its own slot; the order in which the indices run is not defined, so anything
// that depends on order (logs, lists) is put together by the caller afterwards.
#include <functional>
#include <cstddef>

void parallelFor(int n, const std::function<void(int)>& fn);

// The same for long loops of short work: fn(begin, end) over blocks of `block` indices.
void parallelBlocks(size_t n, size_t block, const std::function<void(size_t, size_t)>& fn);

// The smallest k in 0 ... n-1 for which attempt(k) is true, or -1: the same answer as trying them one
// after another, with `atOnce` of them flown side by side. attempt(k) must only write to its own slot k.
int firstThatPasses(int n, int atOnce, const std::function<bool(int)>& attempt);
