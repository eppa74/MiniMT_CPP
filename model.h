#pragma once
#include <torch/torch.h>
#include <cmath>
#include <vector>
#include <tuple>
#include <memory>
#include <limits>
#include <string>
#include "config.h"

inline torch::nn::Linear make_linear(int in_dim,
                                     int out_dim,
                                     bool bias = false) {
    return torch::nn::Linear(
        torch::nn::LinearOptions(in_dim, out_dim).bias(bias)
    );
}

struct RMSNorm : torch::nn::Module {
    torch::Tensor weight;
    float eps;

    RMSNorm(int dim, float eps_ = 1e-5f) : eps(eps_) {
        weight = register_parameter("weight", torch::ones({dim}));
    }

    torch::Tensor forward(torch::Tensor x) {
        auto norm = x * torch::rsqrt(
            x.pow(2).mean(-1, true) + eps
        );
        return norm * weight;
    }
};

inline torch::Tensor apply_rope(torch::Tensor x,
                                int start_pos,
                                float theta) {
    int B = (int)x.size(0);
    int H = (int)x.size(1);
    int T = (int)x.size(2);
    int hd = (int)x.size(3);

    auto device = x.device();
    auto long_opts =
        torch::TensorOptions().dtype(torch::kLong).device(device);
    auto float_opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(device);

    auto pos = torch::arange(start_pos, start_pos + T, long_opts)
                   .to(torch::kFloat32);

    auto idx = torch::arange(0, hd, 2, float_opts);

    auto log_theta = torch::log(
        torch::full({1}, theta, float_opts)
    );

    auto inv_freq = torch::exp(
        -(idx / (float)hd) * log_theta
    );

    auto emb = pos.unsqueeze(1) * inv_freq.unsqueeze(0);
    emb = torch::cat({emb, emb}, -1);

    auto cos =
        torch::cos(emb).unsqueeze(0).unsqueeze(0).to(x.dtype());
    auto sin =
        torch::sin(emb).unsqueeze(0).unsqueeze(0).to(x.dtype());

    auto x1 = x.slice(-1, 0, hd / 2);
    auto x2 = x.slice(-1, hd / 2, hd);
    auto rot = torch::cat({-x2, x1}, -1);

    return x * cos + rot * sin;
}

struct Attention : torch::nn::Module {
    int n_head;
    int n_kv_head;
    int head_dim;
    float rope_theta;

    torch::nn::Linear q_proj{nullptr};
    torch::nn::Linear k_proj{nullptr};
    torch::nn::Linear v_proj{nullptr};
    torch::nn::Linear o_proj{nullptr};

    Attention(int n_embd,
              int n_head_,
              int n_kv_head_,
              float theta)
        : n_head(n_head_),
          n_kv_head(n_kv_head_),
          rope_theta(theta) {
        head_dim = n_embd / n_head;

        q_proj = register_module(
            "q_proj",
            make_linear(n_embd, n_head * head_dim, false)
        );
        k_proj = register_module(
            "k_proj",
            make_linear(n_embd, n_kv_head * head_dim, false)
        );
        v_proj = register_module(
            "v_proj",
            make_linear(n_embd, n_kv_head * head_dim, false)
        );
        o_proj = register_module(
            "o_proj",
            make_linear(n_head * head_dim, n_embd, false)
        );
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    forward(torch::Tensor x,
            const torch::Tensor& past_k,
            const torch::Tensor& past_v) {
        int B = (int)x.size(0);
        int T = (int)x.size(1);

        auto q = q_proj->forward(x)
                     .view({B, T, n_head, head_dim})
                     .transpose(1, 2);

        auto k_new = k_proj->forward(x)
                         .view({B, T, n_kv_head, head_dim})
                         .transpose(1, 2);

        auto v_new = v_proj->forward(x)
                         .view({B, T, n_kv_head, head_dim})
                         .transpose(1, 2);

        int past_len = 0;
        if (past_k.defined() && past_k.numel() > 0) {
            past_len = (int)past_k.size(2);
        }

        q = apply_rope(q, past_len, rope_theta);
        k_new = apply_rope(k_new, past_len, rope_theta);

        auto k = k_new;
        auto v = v_new;

        if (past_k.defined() && past_k.numel() > 0) {
            k = torch::cat({past_k, k_new}, 2);
            v = torch::cat({past_v, v_new}, 2);
        }

        int S = (int)k.size(2);
        auto k_cache = k;
        auto v_cache = v;

        int reps = n_head / n_kv_head;
        if (reps > 1) {
            k = k.unsqueeze(2)
                 .expand({B, n_kv_head, reps, S, head_dim})
                 .reshape({B, n_head, S, head_dim});

            v = v.unsqueeze(2)
                 .expand({B, n_kv_head, reps, S, head_dim})
                 .reshape({B, n_head, S, head_dim});
        }

        auto scores =
            torch::matmul(q, k.transpose(-2, -1)) /
            std::sqrt((float)head_dim);

        auto long_opts =
            torch::TensorOptions().dtype(torch::kLong).device(x.device());

        auto q_pos =
            torch::arange(past_len, past_len + T, long_opts)
                .unsqueeze(1);

        auto k_pos =
            torch::arange(0, S, long_opts).unsqueeze(0);

        auto mask = k_pos > q_pos;

        scores = scores.masked_fill(
            mask.unsqueeze(0).unsqueeze(0),
            -std::numeric_limits<float>::infinity()
        );

        auto att = torch::softmax(scores, -1);

        auto y = torch::matmul(att, v)
                     .transpose(1, 2)
                     .contiguous()
                     .view({B, T, n_head * head_dim});

        return {o_proj->forward(y), k_cache, v_cache};
    }
};

struct SwiGLU : torch::nn::Module {
    torch::nn::Linear w1{nullptr};
    torch::nn::Linear w2{nullptr};
    torch::nn::Linear w3{nullptr};

    SwiGLU(int n_embd, int ff_dim) {
        w1 = register_module(
            "w1",
            make_linear(n_embd, ff_dim, false)
        );
        w3 = register_module(
            "w3",
            make_linear(n_embd, ff_dim, false)
        );
        w2 = register_module(
            "w2",
            make_linear(ff_dim, n_embd, false)
        );
    }

    torch::Tensor forward(torch::Tensor x) {
        auto gate = w1->forward(x);
        auto silu = gate * torch::sigmoid(gate);
        return w2->forward(silu * w3->forward(x));
    }
};

struct Block : torch::nn::Module {
    std::shared_ptr<RMSNorm> norm1;
    std::shared_ptr<Attention> attn;
    std::shared_ptr<RMSNorm> norm2;
    std::shared_ptr<SwiGLU> ffn;

    Block(const ModelConfig& cfg) {
        norm1 = std::make_shared<RMSNorm>(
            cfg.n_embd, cfg.norm_eps
        );
        attn = std::make_shared<Attention>(
            cfg.n_embd,
            cfg.n_head,
            cfg.n_kv_head,
            cfg.rope_theta
        );
        norm2 = std::make_shared<RMSNorm>(
            cfg.n_embd, cfg.norm_eps
        );
        ffn = std::make_shared<SwiGLU>(
            cfg.n_embd,
            cfg.ff_dim
        );

        register_module("norm1", norm1);
        register_module("attn", attn);
        register_module("norm2", norm2);
        register_module("ffn", ffn);
    }

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    forward(torch::Tensor x,
            const torch::Tensor& past_k,
            const torch::Tensor& past_v) {
        auto a = attn->forward(
            norm1->forward(x),
            past_k,
            past_v
        );

        auto y = x + std::get<0>(a);
        y = y + ffn->forward(norm2->forward(y));

        return {y, std::get<1>(a), std::get<2>(a)};
    }
};

struct MiniMModel : torch::nn::Module {
    ModelConfig cfg;
    torch::nn::Embedding tok_emb{nullptr};
    std::vector<std::shared_ptr<Block>> blocks;
    std::shared_ptr<RMSNorm> norm_f;
    torch::nn::Linear head{nullptr};

    MiniMModel(const ModelConfig& c) : cfg(c) {
        tok_emb = register_module(
            "tok_emb",
            torch::nn::Embedding(
                torch::nn::EmbeddingOptions(c.vocab_size, c.n_embd)
            )
        );

        for (int i = 0; i < c.n_layer; ++i) {
            auto b = std::make_shared<Block>(c);
            blocks.push_back(b);
            register_module(
                "block_" + std::to_string(i),
                b
            );
        }

        norm_f = std::make_shared<RMSNorm>(
            c.n_embd,
            c.norm_eps
        );
        register_module("norm_f", norm_f);

        head = register_module(
            "head",
            make_linear(c.n_embd, c.vocab_size, false)
        );
    }

    std::pair<
        torch::Tensor,
        std::vector<std::pair<torch::Tensor, torch::Tensor>>
    > forward(
        torch::Tensor idx,
        const std::vector<std::pair<torch::Tensor, torch::Tensor>>& past_kv =
            {},
        bool use_cache = false
    ) {
        auto x = tok_emb->forward(idx);
        std::vector<std::pair<torch::Tensor, torch::Tensor>> new_kv;

        for (size_t i = 0; i < blocks.size(); ++i) {
            torch::Tensor pk;
            torch::Tensor pv;

            if (i < past_kv.size()) {
                pk = past_kv[i].first;
                pv = past_kv[i].second;
            }

            auto out = blocks[i]->forward(x, pk, pv);
            x = std::get<0>(out);

            if (use_cache) {
                new_kv.push_back({
                    std::get<1>(out),
                    std::get<2>(out)
                });
            }
        }

        x = norm_f->forward(x);
        auto logits = head->forward(x);
        return {logits, new_kv};
    }
};