#include "runtime/autotune.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include <torch/torch.h>

#include "vec/worker_pool.h"

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

#if __has_include(<c10/cuda/CUDAStream.h>) && __has_include(<c10/cuda/impl/cuda_cmake_macros.h>)
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#define MCRL_AUTOTUNE_CUDA 1
#else
#define MCRL_AUTOTUNE_CUDA 0
#endif

namespace rl {

namespace {

constexpr long kStepsPerWorker = 78000;
constexpr long kStepsQuantum = 65536;
constexpr long kMinSteps = 131072;
constexpr long kMaxSteps = 4718592;
constexpr int kEnvQuantum = 256;

#if defined(__linux__)

std::string readFile(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    if (f) ss << f.rdbuf();
    return ss.str();
}

size_t parseSizeSuffix(const std::string& s) {
    if (s.empty()) return 0;
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str()) return 0;
    while (*end == ' ') ++end;
    switch (*end) {
        case 'K': case 'k': return (size_t)(v * 1024);
        case 'M': case 'm': return (size_t)(v * 1024 * 1024);
        case 'G': case 'g': return (size_t)(v * 1024 * 1024 * 1024);
        default: return (size_t)v;
    }
}

size_t meminfoField(const std::string& key) {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (f && std::getline(f, line)) {
        if (line.rfind(key, 0) == 0) {
            size_t colon = line.find(':');
            if (colon == std::string::npos) return 0;
            return (size_t)std::strtoull(line.c_str() + colon + 1, nullptr, 10) * 1024;
        }
    }
    return 0;
}

size_t cgroupMemoryLimit() {
    std::string v2 = readFile("/sys/fs/cgroup/memory.max");
    if (!v2.empty() && v2.rfind("max", 0) != 0) {
        size_t n = (size_t)std::strtoull(v2.c_str(), nullptr, 10);
        if (n > 0) return n;
    }
    std::string v1 = readFile("/sys/fs/cgroup/memory/memory.limit_in_bytes");
    if (!v1.empty()) {
        size_t n = (size_t)std::strtoull(v1.c_str(), nullptr, 10);
        if (n > 0 && n < (size_t)1 << 62) return n;
    }
    return 0;
}

size_t cgroupMemoryUsed() {
    std::string v2 = readFile("/sys/fs/cgroup/memory.current");
    if (!v2.empty()) return (size_t)std::strtoull(v2.c_str(), nullptr, 10);
    std::string v1 = readFile("/sys/fs/cgroup/memory/memory.usage_in_bytes");
    if (!v1.empty()) return (size_t)std::strtoull(v1.c_str(), nullptr, 10);
    return 0;
}

#endif

}

std::string humanBytes(size_t n) {
    const char* unit[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double v = (double)n;
    int u = 0;
    while (v >= 1024.0 && u < 4) {
        v /= 1024.0;
        ++u;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), v < 10 ? "%.2f %s" : "%.0f %s", v, unit[u]);
    return buf;
}

size_t currentRssBytes() {
#if defined(__linux__)
    std::string s = readFile("/proc/self/statm");
    if (!s.empty()) {
        unsigned long total = 0, resident = 0;
        if (std::sscanf(s.c_str(), "%lu %lu", &total, &resident) == 2)
            return (size_t)resident * (size_t)sysconf(_SC_PAGESIZE);
    }
    return 0;
#elif defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) ==
        KERN_SUCCESS)
        return (size_t)info.resident_size;
    return 0;
#else
    return 0;
#endif
}

MachineInfo detectMachine() {
    MachineInfo m;
    WorkerPool::Budget b = WorkerPool::hardwareBudget();
    m.logicalCores = b.logical;
    m.physicalCores = b.physical;
    m.cpuQuota = b.quota;
    m.llcGroups = b.llcGroups;

#if defined(__linux__)
    m.ramTotal = meminfoField("MemTotal");
    m.ramAvailable = meminfoField("MemAvailable");
    size_t limit = cgroupMemoryLimit();
    if (limit > 0 && limit < m.ramTotal) {
        size_t used = cgroupMemoryUsed();
        m.ramTotal = limit;
        m.ramAvailable = used < limit ? limit - used : limit / 2;
    }
    m.l2BytesPerCore =
        parseSizeSuffix(readFile("/sys/devices/system/cpu/cpu0/cache/index2/size"));
#elif defined(__APPLE__)
    size_t len = sizeof(size_t);
    size_t v = 0;
    if (sysctlbyname("hw.memsize", &v, &len, nullptr, 0) == 0) m.ramTotal = v;
    len = sizeof(v);
    v = 0;
    if (sysctlbyname("hw.l2cachesize", &v, &len, nullptr, 0) == 0) m.l2BytesPerCore = v;
    vm_size_t page = 0;
    vm_statistics64_data_t vmstat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(mach_host_self(), &page) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vmstat, &count) ==
            KERN_SUCCESS)
        m.ramAvailable = (size_t)(vmstat.free_count + vmstat.inactive_count) * (size_t)page;
    if (m.ramAvailable == 0) m.ramAvailable = m.ramTotal / 2;
#endif
    if (m.ramTotal == 0) m.ramTotal = (size_t)8 << 30;
    if (m.ramAvailable == 0) m.ramAvailable = m.ramTotal / 2;
    if (m.l2BytesPerCore == 0) m.l2BytesPerCore = 512 * 1024;

    m.cuda = torch::cuda::is_available();
#if MCRL_AUTOTUNE_CUDA
    if (m.cuda) {
        size_t freeB = 0, totalB = 0;
        cudaMemGetInfo(&freeB, &totalB);
        m.vramFree = freeB;
        m.vramTotal = totalB;
        m.pinnedHostMemory = true;
    }
#endif
    return m;
}

Plan planFor(const MachineInfo& m, const Config& cfg, int obsDim, int criticObsDim,
             int trunkWidth, double mirrorFraction, size_t perEnvBytes) {
    Plan p;

    WorkerPool::Budget b = WorkerPool::hardwareBudget();
    p.workers = std::max(1, b.usable);
    p.torchThreads = m.cuda ? std::min(8, std::max(2, p.workers / 4)) : p.workers;

    p.cudaGraph = m.cuda;
    p.bf16 = false;
    p.normFp32 = true;

    p.perEnvBytes = perEnvBytes > 0 ? perEnvBytes : 64 * 1024;
    p.horizon = std::max(8, (int)cfg.num("ppo.horizon", 64));

    const double rowsPerEnv = 1.0 + mirrorFraction;
    const size_t obsBytesPerStep = (size_t)(obsDim + criticObsDim) * sizeof(float);

    long steps = (long)p.workers * kStepsPerWorker;
    steps = (steps + kStepsQuantum / 2) / kStepsQuantum * kStepsQuantum;
    steps = std::min(std::max(steps, kMinSteps), kMaxSteps);

    const double ramBudget = (double)std::min(m.ramAvailable, m.ramTotal) * 0.70;
    for (int attempt = 0; attempt < 8; ++attempt) {
        long envs = (long)std::llround((double)steps / (p.horizon * rowsPerEnv));
        envs = std::max<long>(kEnvQuantum, envs / kEnvQuantum * kEnvQuantum);
        const double hostRollout = 2.0 * (double)steps * (double)obsBytesPerStep;
        const double envState = (double)envs * (double)p.perEnvBytes;
        if (envState + hostRollout <= ramBudget || steps <= kMinSteps) {
            p.numEnvs = (int)envs;
            p.stepsPerUpdate = steps;
            p.hostRolloutBytes = (size_t)hostRollout;
            break;
        }
        steps = std::max(kMinSteps, steps / 2);
        p.notes.push_back("host memory: halved steps/update to " + std::to_string(steps) +
                          " to fit " + humanBytes((size_t)ramBudget));
    }
    if (p.numEnvs == 0) {
        p.numEnvs = kEnvQuantum;
        p.stepsPerUpdate = kMinSteps;
    }

    const long agentRows = (long)std::llround(p.numEnvs * rowsPerEnv);
    p.horizon = std::max(1, (int)(p.stepsPerUpdate / std::max<long>(1, agentRows)));
    p.stepsPerUpdate = (long)p.horizon * agentRows;

    const size_t deviceRollout =
        (size_t)p.stepsPerUpdate * obsBytesPerStep / (p.bf16 ? 2 : 1) * 2;
    p.deviceRolloutBytes = deviceRollout;

    const double actBytesPerSample =
        (double)trunkWidth * 2.0 * 8.0 * (p.bf16 ? 2 : 4) * 3.0 + (double)obsBytesPerStep;
    double gpuBudget = 0;
    if (m.cuda) {
        gpuBudget = (double)(m.vramFree > 0 ? m.vramFree : m.vramTotal);
        p.deviceRollout = gpuBudget > (double)deviceRollout + 2.0e9;
        if (p.deviceRollout) gpuBudget -= (double)deviceRollout;
        gpuBudget *= 0.5;
    } else {
        gpuBudget = ramBudget * 0.25;
    }
    long mb = (long)(gpuBudget / actBytesPerSample);
    long pow2 = 8192;
    while (pow2 * 2 <= mb && pow2 * 2 <= p.stepsPerUpdate) pow2 *= 2;
    p.minibatch = (int)std::min<long>(pow2, p.stepsPerUpdate);

    size_t chunkBytes = std::max<size_t>(1, m.l2BytesPerCore / 2);
    p.chunk = (int)std::min<size_t>(32, std::max<size_t>(4, chunkBytes / p.perEnvBytes));

    p.evalParallel = std::min(256, std::max(16, p.workers * 2));
    p.maxActiveOpponents = m.cuda ? (p.workers >= 16 ? 8 : 4) : 2;

    if (!m.cuda)
        p.notes.push_back("no CUDA: bf16 and cuda graphs disabled, learner runs on CPU");
    if (m.cuda && !p.deviceRollout)
        p.notes.push_back("device rollout off: needs " + humanBytes(deviceRollout) +
                          " plus headroom, " +
                          humanBytes(m.vramFree ? m.vramFree : m.vramTotal) + " free");
    if (m.cpuQuota > 0 && m.cpuQuota < m.physicalCores) {
        char q[96];
        std::snprintf(q, sizeof(q), "cgroup quota %.2f cores below %d physical: workers capped",
                      m.cpuQuota, m.physicalCores);
        p.notes.push_back(q);
    }
    return p;
}

void printMachine(const MachineInfo& m) {
    std::printf("machine: %d physical / %d logical cores", m.physicalCores, m.logicalCores);
    if (m.cpuQuota > 0) std::printf(", cgroup quota %.2f", m.cpuQuota);
    std::printf(", %d LLC group(s), L2/core %s\n", m.llcGroups,
                humanBytes(m.l2BytesPerCore).c_str());
    std::printf("         ram %s total, %s available\n", humanBytes(m.ramTotal).c_str(),
                humanBytes(m.ramAvailable).c_str());
    if (m.cuda)
        std::printf("         gpu present, vram %s total / %s free\n",
                    humanBytes(m.vramTotal).c_str(), humanBytes(m.vramFree).c_str());
    else
        std::printf("         gpu none, training on CPU\n");
}

void printPlan(const Plan& p, const MachineInfo& m) {
    (void)m;
    std::printf("autotune: workers %d, torch threads %d, envs %d, horizon %d "
                "(%ld steps/update)\n",
                p.workers, p.torchThreads, p.numEnvs, p.horizon, p.stepsPerUpdate);
    std::printf("          minibatch %d, chunk %d, bf16 %s, cuda graph %s, "
                "device rollout %s\n",
                p.minibatch, p.chunk, p.bf16 ? "on" : "off", p.cudaGraph ? "on" : "off",
                p.deviceRollout ? "on" : "off");
    std::printf("          env state %s, host rollout %s, per env %s\n",
                humanBytes((size_t)p.numEnvs * p.perEnvBytes).c_str(),
                humanBytes(p.hostRolloutBytes).c_str(), humanBytes(p.perEnvBytes).c_str());
    for (const std::string& n : p.notes) std::printf("          note: %s\n", n.c_str());
}

}
