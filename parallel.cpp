#include "parallel.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

struct Job {
    const std::function<void(int)>* fn;
    int n;
    std::atomic<int> next{ 0 }, done{ 0 };
    std::mutex m;
    std::condition_variable finished;

    // Takes indices until none are left. fn is only touched for an index below n, and the caller waits
    // for every such index, so a helper that arrives late never uses a dead fn.
    void work() {
        for (int i; (i = next.fetch_add(1)) < n;) {
            (*fn)(i);
            if (done.fetch_add(1) + 1 == n) { std::lock_guard<std::mutex> lock(m); finished.notify_all(); }
        }
    }
};

class Pool {
public:
    Pool() {
        count = std::max(1, (int)std::thread::hardware_concurrency() - 1);
        for (int i = 0; i < count; i++) std::thread([this]() { run(); }).detach();
    }
    void help(const std::shared_ptr<Job>& job, int helpers) {
        helpers = std::min(helpers, count);
        { std::lock_guard<std::mutex> lock(m); for (int i = 0; i < helpers; i++) queue.push_back(job); }
        if (helpers == 1) ready.notify_one(); else ready.notify_all();
    }

private:
    int count;
    std::mutex m;
    std::condition_variable ready;
    std::deque<std::shared_ptr<Job>> queue;

    void run() {
        for (;;) {
            std::shared_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lock(m);
                ready.wait(lock, [&]() { return !queue.empty(); });
                job = std::move(queue.front());
                queue.pop_front();
            }
            job->work();
        }
    }
};

// Never destroyed: its threads sleep until the process ends.
Pool& pool() { static Pool* p = new Pool; return *p; }

}  // namespace

void parallelFor(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (n == 1) { fn(0); return; }
    auto job = std::make_shared<Job>();
    job->fn = &fn; job->n = n;
    pool().help(job, n - 1);
    job->work();
    std::unique_lock<std::mutex> lock(job->m);
    job->finished.wait(lock, [&]() { return job->done.load() == n; });
}

void parallelBlocks(size_t n, size_t block, const std::function<void(size_t, size_t)>& fn) {
    parallelFor((int)((n + block - 1) / block), [&](int b) { fn(b * block, std::min(n, (b + 1) * block)); });
}

int firstThatPasses(int n, int atOnce, const std::function<bool(int)>& attempt) {
    std::vector<char> passed(atOnce);
    for (int from = 0; from < n; from += atOnce) {
        const int m = std::min(atOnce, n - from);
        parallelFor(m, [&](int i) { passed[i] = attempt(from + i); });
        for (int i = 0; i < m; i++) if (passed[i]) return from + i;
    }
    return -1;
}
