#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "bot.h"
#include "config.h"
#include "env/env.h"
#include "env/registry.h"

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
    template <class T>
    void val(const T& v) {
        bytes(&v, sizeof(T));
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
    std::string cfgPath = argc > 1 ? argv[1] : "configs/sword.toml";
    const int NENV = argc > 2 ? atoi(argv[2]) : 256;
    const int TICKS = argc > 3 ? atoi(argv[3]) : 3000;
    const char* dumpPath = argc > 4 ? argv[4] : nullptr;

    rl::Config cfg = rl::Config::fromFile(cfgPath);

    std::vector<std::unique_ptr<rl::Env>> envs;
    envs.reserve((size_t)NENV);
    for (int i = 0; i < NENV; ++i)
        envs.push_back(std::make_unique<rl::Env>(i, 1234 + (uint64_t)i * 9973ULL,
                                                 rl::registry::makeComponents(cfg)));

    const int Do = envs[0]->obsSize();
    const int Dc = envs[0]->criticObsSize();
    const rl::ActionSpec spec = envs[0]->spec();
    const int NB = spec.numBranches();

    std::printf("simcheck: envs %d ticks %d obs %d critic %d branches %d\n", NENV, TICKS, Do, Dc,
                NB);
    std::printf("  branch sizes:");
    for (int b = 0; b < NB; ++b) std::printf(" %d", spec.branches[(size_t)b]);
    std::printf("\n");

    std::vector<float> obs((size_t)Do), cobs((size_t)std::max(Dc, 1));
    std::vector<int32_t> act((size_t)NB);

    std::vector<mc::SimpleBot> bots((size_t)NENV * 2);
    for (int e = 0; e < NENV; ++e)
        for (int s = 0; s < 2; ++s) {
            mc::SimpleBot& b = bots[(size_t)(e * 2 + s)];
            b.maxTurnPerTick = 25.0f + (float)((e + s) % 5) * 8.0f;
            b.clickInterval = 2 + ((e / 4 + s) % 4);
            b.minCharge = 0.5f + (float)((e + 2 * s) % 5) * 0.11f;
        }

    Hash64 all;
    Hash64 obsOnly;
    Hash64 rewOnly;
    long resets = 0, terminals = 0, truncs = 0;

    FILE* dump = dumpPath ? std::fopen(dumpPath, "w") : nullptr;

    for (int t = 0; t < TICKS; ++t) {
        for (int e = 0; e < NENV; ++e) {
            rl::Env& env = *envs[(size_t)e];

            mc::Input in[2];
            const int mode = e & 3;
            for (int s = 0; s < 2; ++s) {
                const bool useBot = mode == 0 || (mode == 1 && s == 0) || (mode == 2 && s == 1);
                if (useBot) {
                    in[s] = bots[(size_t)(e * 2 + s)].act(env.sim.client[s], env.sim.tickCount);
                    all.val(in[s].yawDelta);
                    all.val(in[s].pitchDelta);
                    all.val((uint8_t)in[s].attack);
                } else {
                    uint64_t r = splitmix(((uint64_t)e << 40) ^ ((uint64_t)t << 8) ^ (uint64_t)s);
                    for (int b = 0; b < NB; ++b) {
                        r = splitmix(r);
                        act[(size_t)b] = (int32_t)(r % (uint64_t)spec.branches[(size_t)b]);
                    }
                    in[s] = env.parseAction(s, act.data());
                    all.bytes(act.data(), (size_t)NB * sizeof(int32_t));
                }
            }

            rl::Env::StepOut out = env.step(in[0], in[1]);

            all.val(out.reward[0]);
            all.val(out.reward[1]);
            all.val((uint8_t)(out.done ? 1 : 0));
            all.val((uint8_t)(out.truncated ? 1 : 0));
            all.val((int8_t)out.winner);
            rewOnly.val(out.reward[0]);
            rewOnly.val(out.reward[1]);
            rewOnly.val((uint8_t)(out.done ? 1 : 0));
            rewOnly.val((int8_t)out.winner);
            if (out.done) {
                ++resets;
                if (out.truncated) ++truncs;
                else ++terminals;
            }

            for (int s = 0; s < 2; ++s) {
                const mc::Player& p = env.sim.client[s].self;
                const mc::RemoteView& rv = env.sim.client[s].remote;
                all.val(p.posX); all.val(p.posY); all.val(p.posZ);
                all.val(p.motionX); all.val(p.motionY); all.val(p.motionZ);
                all.val(p.yaw); all.val(p.pitch);
                all.val(p.health); all.val(p.hurtTime); all.val(p.hurtResistantTime);
                all.val((uint8_t)p.onGround); all.val((uint8_t)p.sprinting);
                all.val(p.attackStrengthTicker);
                all.val(rv.posX); all.val(rv.posY); all.val(rv.posZ);
                all.val(rv.yaw); all.val(rv.pitch); all.val(rv.health);
                all.val(env.sim.sv[s].hits);
                all.val(env.sim.sv[s].ent.health);
                all.val(env.sim.sv[s].ent.hurtResistantTime);
            }
            all.val(env.sim.tickCount);

            for (int s = 0; s < 2; ++s) {
                env.buildObs(s, obs.data());
                all.bytes(obs.data(), (size_t)Do * sizeof(float));
                obsOnly.bytes(obs.data(), (size_t)Do * sizeof(float));
                if (Dc > 0) {
                    env.buildCriticObs(s, obs.data(), cobs.data());
                    all.bytes(cobs.data(), (size_t)Dc * sizeof(float));
                    obsOnly.bytes(cobs.data(), (size_t)Dc * sizeof(float));
                }
            }

            if (out.done) env.reset();
        }

        if (dump && (t % 250 == 0 || t == TICKS - 1))
            std::fprintf(dump, "t=%d all=%016llx obs=%016llx rew=%016llx\n", t,
                         (unsigned long long)all.h, (unsigned long long)obsOnly.h,
                         (unsigned long long)rewOnly.h);
        if (t % 500 == 0 || t == TICKS - 1)
            std::printf("  t=%5d  all=%016llx  obs=%016llx  rew=%016llx\n", t,
                        (unsigned long long)all.h, (unsigned long long)obsOnly.h,
                        (unsigned long long)rewOnly.h);
    }
    if (dump) std::fclose(dump);

    std::printf("\nepisodes: %ld (terminated %ld, truncated %ld)\n", resets, terminals, truncs);
    std::printf("DIGEST all=%016llx obs=%016llx rew=%016llx\n", (unsigned long long)all.h,
                (unsigned long long)obsOnly.h, (unsigned long long)rewOnly.h);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "fatal: %s\n", e.what());
    return 1;
}
