#include "model/policy.h"

namespace rl {

namespace {

torch::nn::Sequential makeTrunk(int in, const std::vector<int>& hidden, bool layerNorm,
                                TrunkRef& ref) {
    torch::nn::Sequential t;
    int d = in;
    ref.hasNorm = layerNorm;
    for (int h : hidden) {
        auto lin = torch::nn::Linear(d, h);
        torch::nn::init::orthogonal_(lin->weight, std::sqrt(2.0));
        torch::nn::init::zeros_(lin->bias);
        t->push_back(lin);
        ref.lin.push_back(lin);
        if (layerNorm) {
            auto norm = torch::nn::LayerNorm(torch::nn::LayerNormOptions({h}));
            t->push_back(norm);
            ref.norm.push_back(norm);
        }
        t->push_back(torch::nn::SiLU());
        d = h;
    }
    return t;
}

torch::nn::Linear makeHead(int in, int out, double gain) {
    auto lin = torch::nn::Linear(in, out);
    torch::nn::init::orthogonal_(lin->weight, gain);
    torch::nn::init::zeros_(lin->bias);
    return lin;
}

}

torch::Tensor runTrunk(const TrunkRef& t, const torch::Tensor& x, torch::ScalarType dt) {
    const auto f32 = torch::kFloat32;
    torch::Tensor h = x.scalar_type() == dt ? x : x.to(dt);
    for (size_t i = 0; i < t.lin.size(); ++i) {
        const torch::nn::Linear& l = t.lin[i];
        h = torch::linear(h, l->weight.to(dt), l->bias.to(dt));
        if (t.hasNorm) {
            const torch::nn::LayerNorm& n = t.norm[i];
            const auto nd = t.normFp32 ? f32 : dt;
            h = torch::layer_norm(h.to(nd), n->options.normalized_shape(), n->weight.to(nd),
                                  n->bias.to(nd), n->options.eps());
            h = torch::silu(h);
            if (h.scalar_type() != dt) h = h.to(dt);
        } else {
            h = torch::silu(h);
        }
    }
    return h;
}

namespace {
torch::Tensor head(const torch::nn::Linear& l, const torch::Tensor& h, torch::ScalarType dt) {
    return torch::linear(h, l->weight.to(dt), l->bias.to(dt)).to(torch::kFloat32);
}
}

PolicyNetImpl::PolicyNetImpl(int obsDim, const ActionSpec& spec_,
                             const std::vector<int>& hidden, bool layerNorm)
    : spec(spec_), obsDim(obsDim) {
    trunk = register_module("trunk", makeTrunk(obsDim, hidden, layerNorm, layers));
    int last = hidden.empty() ? obsDim : hidden.back();
    pi = register_module("pi", makeHead(last, spec.totalLogits(), 0.01));
    v = register_module("v", makeHead(last, 1, 1.0));
}

std::pair<torch::Tensor, torch::Tensor> PolicyNetImpl::forward(const torch::Tensor& obs,
                                                               torch::ScalarType dt) {
    torch::Tensor h = runTrunk(layers, obs, dt);
    return {head(pi, h, dt), head(v, h, dt).squeeze(-1)};
}

torch::Tensor PolicyNetImpl::logitsOnly(const torch::Tensor& obs, torch::ScalarType dt) {
    return head(pi, runTrunk(layers, obs, dt), dt);
}

CriticNetImpl::CriticNetImpl(int obsDim, const std::vector<int>& hidden, bool layerNorm)
    : obsDim(obsDim) {
    trunk = register_module("trunk", makeTrunk(obsDim, hidden, layerNorm, layers));
    int last = hidden.empty() ? obsDim : hidden.back();
    v = register_module("v", makeHead(last, 1, 1.0));
}

torch::Tensor CriticNetImpl::forward(const torch::Tensor& obs, torch::ScalarType dt) {
    return head(v, runTrunk(layers, obs, dt), dt).squeeze(-1);
}

std::vector<int> hiddenSizes(const Config& cfg) {
    auto v = cfg.numArr("model.trunk");
    if (v.empty()) return {512, 512};
    std::vector<int> out;
    for (double d : v) out.push_back((int)d);
    return out;
}

PolicyNet buildPolicy(const Config& cfg, int obsDim, const ActionSpec& spec) {
    PolicyNet p(obsDim, spec, hiddenSizes(cfg), cfg.boolean("model.layernorm", true));
    p->layers.normFp32 = cfg.boolean("model.norm_fp32", true);
    return p;
}

CriticNet buildCritic(const Config& cfg, int criticObsDim) {
    CriticNet c(criticObsDim, hiddenSizes(cfg), cfg.boolean("model.layernorm", true));
    c->layers.normFp32 = cfg.boolean("model.norm_fp32", true);
    return c;
}

void copyWeights(const torch::nn::Module& src, torch::nn::Module& dst) {
    torch::NoGradGuard ng;
    auto sp = src.parameters();
    auto dp = dst.parameters();
    TORCH_CHECK(sp.size() == dp.size(), "copyWeights: architecture mismatch");
    for (size_t i = 0; i < sp.size(); ++i) dp[i].copy_(sp[i]);
    auto sb = src.buffers();
    auto db = dst.buffers();
    for (size_t i = 0; i < sb.size(); ++i) db[i].copy_(sb[i]);
}

}
