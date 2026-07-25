#include <cstdint>
#include <cstdio>
#include <string>
#include <algorithm>
#include <vector>

#include "config.h"
#include "vec/vec_env.h"

namespace {

struct Hash64 {
    uint64_t h = 1469598103934665603ULL;
    void bytes(const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 1099511628211ULL;
        }
    }
};

inline uint64_t splitmix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}

int main(int argc, char** argv) try {
    const std::string cfgPath = argc > 1 ? argv[1] : "configs/sword.toml";
    const int NENV = argc > 2 ? atoi(argv[2]) : 512;
    const int TICKS = argc > 3 ? atoi(argv[3]) : 400;
    rl::Config cfg = rl::Config::fromFile(cfgPath);

    struct Result { int workers; bool fused; uint64_t digest; };
    std::vector<Result> results;

    for (int workers : {1, 3, 8, 16}) {
        for (bool fused : {false, true}) {
            rl::WorkerPool pool(workers);
            rl::VecEnv vec(cfg, NENV, 20240725ULL, pool);
            const int N = vec.N(), Do = vec.obsDim(), Dc = vec.criticObsDim();
            const int NB = vec.spec().numBranches();

            const int mirror = N / 2, poolEnvs = N / 4;
            vec.setPartition(mirror, poolEnvs, N - mirror - poolEnvs, 4);
            const int A = vec.A(), R = vec.R();

            std::vector<float> obs((size_t)A * Do), oppObs((size_t)std::max(1, N) * Do);
            std::vector<float> cobs((size_t)A * std::max(Dc, 1));
            std::vector<float> reward((size_t)A);
            std::vector<uint8_t> done((size_t)A);
            std::vector<int32_t> actions((size_t)R * NB);

            Hash64 hash;
            vec.buildObs(obs.data(), oppObs.data(), Dc > 0 ? cobs.data() : nullptr);
            for (int t = 0; t < TICKS; ++t) {
                for (int r = 0; r < R; ++r) {
                    uint64_t s = splitmix(((uint64_t)r << 32) ^ (uint64_t)t);
                    for (int b = 0; b < NB; ++b) {
                        s = splitmix(s);
                        actions[(size_t)r * NB + b] =
                            (int32_t)(s % (uint64_t)vec.spec().branches[(size_t)b]);
                    }
                }
                if (fused) {
                    vec.stepAndBuildObs(actions.data(), reward.data(), done.data(), nullptr, t,
                                        obs.data(), oppObs.data(),
                                        Dc > 0 ? cobs.data() : nullptr, 0, -1);
                } else {
                    vec.step(actions.data(), reward.data(), done.data(), nullptr, t, 0, -1);
                    vec.buildObs(obs.data(), oppObs.data(), Dc > 0 ? cobs.data() : nullptr);
                }
                hash.bytes(obs.data(), obs.size() * sizeof(float));
                hash.bytes(oppObs.data(), oppObs.size() * sizeof(float));
                if (Dc > 0) hash.bytes(cobs.data(), cobs.size() * sizeof(float));
                hash.bytes(reward.data(), reward.size() * sizeof(float));
                hash.bytes(done.data(), done.size());
            }
            std::vector<rl::EpisodeStat> stats = vec.drainStats();
            std::vector<uint64_t> keys;
            for (const rl::EpisodeStat& s : stats)
                keys.push_back(((uint64_t)(uint32_t)s.env << 32) ^ (uint64_t)(uint32_t)s.ticks);
            std::sort(keys.begin(), keys.end());
            for (uint64_t k : keys) hash.bytes(&k, sizeof(k));

            std::printf("  workers=%-3d fused=%-5s episodes=%-6zu digest=%016llx\n", workers,
                        fused ? "true" : "false", stats.size(),
                        (unsigned long long)hash.h);
            results.push_back({workers, fused, hash.h});
        }
    }

    bool ok = true;
    for (const Result& r : results)
        if (r.digest != results[0].digest) ok = false;
    std::printf("\n%s\n", ok ? "PASS: worker count and pass fusion do not change results"
                             : "FAIL: parallel decomposition changes results");
    return ok ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 2;
}
