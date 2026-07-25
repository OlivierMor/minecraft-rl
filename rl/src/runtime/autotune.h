#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "config.h"

namespace rl {

struct MachineInfo {
    int logicalCores = 1;
    int physicalCores = 1;
    double cpuQuota = 0;
    int llcGroups = 1;
    size_t l2BytesPerCore = 0;
    size_t ramTotal = 0;
    size_t ramAvailable = 0;
    bool cuda = false;
    size_t vramTotal = 0;
    size_t vramFree = 0;
    bool pinnedHostMemory = false;
};

MachineInfo detectMachine();

struct Plan {
    int workers = 1;
    int torchThreads = 1;
    long stepsPerUpdate = 0;
    int horizon = 0;
    int numEnvs = 0;
    int minibatch = 0;
    int chunk = 8;
    bool bf16 = false;
    bool normFp32 = true;
    bool cudaGraph = false;
    bool deviceRollout = false;
    int evalParallel = 0;
    int maxActiveOpponents = 0;
    size_t perEnvBytes = 0;
    size_t hostRolloutBytes = 0;
    size_t deviceRolloutBytes = 0;
    std::vector<std::string> notes;
};

Plan planFor(const MachineInfo& m, const Config& cfg, int obsDim, int criticObsDim,
             int trunkWidth, double mirrorFraction, size_t perEnvBytes);

void printMachine(const MachineInfo& m);
void printPlan(const Plan& p, const MachineInfo& m);

std::string humanBytes(size_t n);
size_t currentRssBytes();

}
