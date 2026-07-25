#include "ppo/rollout.h"

#include <ATen/Parallel.h>

#include <vector>

namespace rl {

Rollout::Rollout(int T_, int A_, int obsDim_, int criticObsDim_, int numBranches_,
                 bool pinMemory)
    : T(T_), A(A_), obsDim(obsDim_), criticObsDim(criticObsDim_), numBranches(numBranches_),
      pinned(pinMemory) {
    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(pinMemory);
    auto i32 = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(pinMemory);
    obs = torch::zeros({T, A, obsDim}, f32);
    if (criticObsDim > 0) cobs = torch::zeros({T, A, criticObsDim}, f32);
    actions = torch::zeros({T, A, numBranches}, i32);
    logp = torch::zeros({T, A}, f32);
    value = torch::zeros({T, A}, f32);
    reward = torch::zeros({T, A}, f32);
    done = torch::zeros({T, A}, torch::kUInt8);

    int cap = 4 * A;
    truncObs = torch::zeros({cap, obsDim}, f32);
    if (criticObsDim > 0) truncCobs = torch::zeros({cap, criticObsDim}, f32);
    truncAgent = torch::zeros({cap}, torch::kInt32);
    truncT = torch::zeros({cap}, torch::kInt32);
    sink.obs = truncObs.data_ptr<float>();
    sink.cobs = criticObsDim > 0 ? truncCobs.data_ptr<float>() : nullptr;
    sink.agent = truncAgent.data_ptr<int32_t>();
    sink.t = truncT.data_ptr<int32_t>();
    sink.cap = cap;
}

void Rollout::allocDevice(torch::Device device, torch::ScalarType dt) {
    auto opts = torch::TensorOptions().dtype(dt).device(device);
    obsDev = torch::zeros({T, A, obsDim}, opts);
    if (criticObsDim > 0) cobsDev = torch::zeros({T, A, criticObsDim}, opts);
}

void Rollout::beginRollout() {
    sink.n.store(0, std::memory_order_relaxed);
    sink.dropped.store(0, std::memory_order_relaxed);
}

std::pair<torch::Tensor, torch::Tensor> Rollout::computeGAE(const torch::Tensor& lastValue,
                                                            const torch::Tensor& truncValues,
                                                            float gamma, float lam) {
    int nTrunc = std::min(sink.n.load(), sink.cap);
    if (nTrunc > 0) {
        auto rw = reward.accessor<float, 2>();
        auto tv = truncValues.accessor<float, 1>();
        auto ag = truncAgent.accessor<int32_t, 1>();
        auto tt = truncT.accessor<int32_t, 1>();
        for (int k = 0; k < nTrunc; ++k) rw[tt[k]][ag[k]] += gamma * tv[k];
    }

    auto f32 = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(pinned);
    torch::Tensor adv = torch::empty({T, A}, f32);
    torch::Tensor ret = torch::empty({T, A}, f32);
    float* advP = adv.data_ptr<float>();
    float* retP = ret.data_ptr<float>();
    const float* rwP = reward.data_ptr<float>();
    const float* vaP = value.data_ptr<float>();
    const uint8_t* dnP = done.data_ptr<uint8_t>();
    const float* lvP = lastValue.data_ptr<float>();

    at::parallel_for(0, A, 512, [&](int64_t a0, int64_t a1) {
        const int64_t width = a1 - a0;
        std::vector<float> running((size_t)width, 0.0f);
        for (int t = T - 1; t >= 0; --t) {
            const float* rwT = rwP + (size_t)t * A;
            const float* vaT = vaP + (size_t)t * A;
            const float* vaNext = t == T - 1 ? lvP : vaP + (size_t)(t + 1) * A;
            const uint8_t* dnT = dnP + (size_t)t * A;
            float* advT = advP + (size_t)t * A;
            float* retT = retP + (size_t)t * A;
            for (int64_t a = a0; a < a1; ++a) {
                float nonterm = dnT[a] ? 0.0f : 1.0f;
                float delta = rwT[a] + gamma * nonterm * vaNext[a] - vaT[a];
                float& run = running[(size_t)(a - a0)];
                run = delta + gamma * lam * nonterm * run;
                advT[a] = run;
                retT[a] = run + vaT[a];
            }
        }
    });

    return {adv, ret};
}

}
