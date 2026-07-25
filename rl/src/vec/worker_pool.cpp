#include "vec/worker_pool.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define MCRL_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define MCRL_RELAX() __asm__ __volatile__("isb" ::: "memory")
#else
#define MCRL_RELAX() ((void)0)
#endif

namespace rl {

namespace {

constexpr int kSpin = 512;

#if defined(__linux__)

std::vector<int> parseCpuList(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && !isdigit((unsigned char)s[i])) ++i;
        if (i >= s.size()) break;
        int a = 0;
        while (i < s.size() && isdigit((unsigned char)s[i])) a = a * 10 + (s[i++] - '0');
        int b = a;
        if (i < s.size() && s[i] == '-') {
            ++i;
            b = 0;
            while (i < s.size() && isdigit((unsigned char)s[i])) b = b * 10 + (s[i++] - '0');
        }
        for (int c = a; c <= b; ++c) out.push_back(c);
    }
    return out;
}

std::string readFirstLine(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    if (f) std::getline(f, line);
    return line;
}

double readCgroupQuota() {
    std::string v2 = readFirstLine("/sys/fs/cgroup/cpu.max");
    if (!v2.empty()) {
        if (v2.rfind("max", 0) == 0) return 0.0;
        double q = 0, p = 0;
        if (std::sscanf(v2.c_str(), "%lf %lf", &q, &p) == 2 && p > 0) return q / p;
    }
    std::string q1 = readFirstLine("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
    std::string p1 = readFirstLine("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
    if (!q1.empty() && !p1.empty()) {
        double q = std::atof(q1.c_str()), p = std::atof(p1.c_str());
        if (q > 0 && p > 0) return q / p;
    }
    return 0.0;
}

std::vector<int> orderedPhysicalCores(int* llcGroupsOut) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::vector<int> allowed;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c)
            if (CPU_ISSET(c, &mask)) allowed.push_back(c);
    } else {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        for (long c = 0; c < n; ++c) allowed.push_back((int)c);
    }
    std::set<int> allowedSet(allowed.begin(), allowed.end());

    std::vector<int> primary;
    std::set<int> claimed;
    for (int c : allowed) {
        if (claimed.count(c)) continue;
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
        auto sibs = parseCpuList(readFirstLine(base + "/topology/thread_siblings_list"));
        if (sibs.empty()) sibs.push_back(c);
        int rep = c;
        for (int s : sibs) {
            claimed.insert(s);
            if (allowedSet.count(s) && s < rep) rep = s;
        }
        if (allowedSet.count(rep)) primary.push_back(rep);
    }
    if (primary.empty()) primary = allowed;

    std::vector<std::pair<int, int>> keyed;
    std::vector<int> llcKeys;
    for (int c : primary) {
        std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/";
        std::string list = readFirstLine(base + "index3/shared_cpu_list");
        if (list.empty()) list = readFirstLine(base + "index2/shared_cpu_list");
        auto members = parseCpuList(list);
        int key = members.empty() ? 0 : *std::min_element(members.begin(), members.end());
        keyed.push_back({key, c});
        llcKeys.push_back(key);
    }
    std::sort(keyed.begin(), keyed.end());
    std::sort(llcKeys.begin(), llcKeys.end());
    llcKeys.erase(std::unique(llcKeys.begin(), llcKeys.end()), llcKeys.end());
    if (llcGroupsOut) *llcGroupsOut = (int)llcKeys.size();

    std::vector<int> out;
    out.reserve(keyed.size());
    for (auto& [k, c] : keyed) out.push_back(c);
    return out;
}

#endif

}

WorkerPool::Budget WorkerPool::hardwareBudget() {
    Budget b;
    b.logical = (int)std::thread::hardware_concurrency();
    b.physical = b.logical;
    b.llcGroups = 1;
#if defined(__linux__)
    int groups = 1;
    std::vector<int> cores = orderedPhysicalCores(&groups);
    b.physical = (int)cores.size();
    b.llcGroups = groups;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) b.logical = CPU_COUNT(&mask);
    b.quota = readCgroupQuota();
#endif
    int budget = b.physical > 0 ? b.physical : b.logical;
    if (b.quota > 0) budget = std::min(budget, (int)b.quota);
    b.usable = std::max(1, budget);
    return b;
}

WorkerPool::WorkerPool(int workers, bool pin) {
    Budget budget = hardwareBudget();
    if (workers < 1) workers = budget.usable;

#if defined(__linux__)
    if (pin) {
        int groups = 1;
        std::vector<int> cores = orderedPhysicalCores(&groups);
        if (!cores.empty())
            for (int i = 0; i < workers; ++i) cores_.push_back(cores[(size_t)i % cores.size()]);
    }
#else
    (void)pin;
#endif

    threads_.reserve((size_t)workers);
    for (int i = 0; i < workers; ++i) threads_.emplace_back([this, i] { loop(i); });

#if defined(__linux__)
    if (!cores_.empty()) {
        for (int i = 0; i < workers; ++i) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cores_[(size_t)i], &set);
            if (pthread_setaffinity_np(threads_[(size_t)i].native_handle(), sizeof(set), &set) != 0)
                cores_.clear();
        }
    }
#endif
}

WorkerPool::~WorkerPool() {
    {
        std::lock_guard<std::mutex> lk(jobM_);
        stop_.store(true, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
    }
    jobCv_.notify_all();
    for (auto& t : threads_) t.join();
}

void WorkerPool::run(const std::function<void(int)>& fn) {
    job_ = &fn;
    remaining_.store((int)threads_.size(), std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(jobM_);
        generation_.fetch_add(1, std::memory_order_release);
    }
    jobCv_.notify_all();

    for (int s = 0; s < kSpin; ++s) {
        if (remaining_.load(std::memory_order_acquire) == 0) {
            job_ = nullptr;
            return;
        }
        MCRL_RELAX();
    }
    std::unique_lock<std::mutex> lk(doneM_);
    doneCv_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
    job_ = nullptr;
}

void WorkerPool::waitForJob(uint64_t& seen) {
    for (int s = 0; s < kSpin; ++s) {
        if (generation_.load(std::memory_order_acquire) != seen) return;
        MCRL_RELAX();
    }
    std::unique_lock<std::mutex> lk(jobM_);
    jobCv_.wait(lk, [this, seen] { return generation_.load(std::memory_order_acquire) != seen; });
}

void WorkerPool::signalDone() {
    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(doneM_);
        doneCv_.notify_one();
    }
}

void WorkerPool::loop(int idx) {
    uint64_t seen = 0;
    while (true) {
        waitForJob(seen);
        seen = generation_.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_relaxed)) return;
        const std::function<void(int)>* job = job_;
        if (job) (*job)(idx);
        signalDone();
    }
}

}
