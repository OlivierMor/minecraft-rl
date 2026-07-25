#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace rl {

class WorkerPool {
public:
    explicit WorkerPool(int workers, bool pin = true);
    ~WorkerPool();
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    void run(const std::function<void(int)>& fn);

    int size() const { return (int)threads_.size(); }

    static std::pair<int, int> slice(int total, int w, int n) {
        int per = total / n, rem = total % n;
        int begin = w * per + (w < rem ? w : rem);
        return {begin, begin + per + (w < rem ? 1 : 0)};
    }

    std::pair<int, int> ownedRange(int e0, int e1, int w) const {
        auto [b, e] = slice(e1 - e0, w, size());
        return {e0 + b, e0 + e};
    }

    const std::vector<int>& cores() const { return cores_; }

    struct Budget {
        int logical = 0;
        int physical = 0;
        double quota = 0;
        int llcGroups = 0;
        int usable = 0;
    };
    static Budget hardwareBudget();

private:
    void loop(int idx);
    void waitForJob(uint64_t& seen);
    void signalDone();

    std::vector<std::thread> threads_;
    std::vector<int> cores_;

    std::mutex jobM_;
    std::condition_variable jobCv_;
    const std::function<void(int)>* job_ = nullptr;
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> stop_{false};

    std::mutex doneM_;
    std::condition_variable doneCv_;
    std::atomic<int> remaining_{0};
};

}
