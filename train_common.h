#ifndef TRAIN_COMMON_H
#define TRAIN_COMMON_H

#include "zinc.h"
#include "config.h"
#include "model.h"
#include <torch/torch.h>
#include <tuple>

inline ModelConfig preset_0p5b() {
    ModelConfig c;
    c.vocab_size = 32000;
    c.n_embd = 1280;
    c.n_head = 16;
    c.n_kv_head = 4;
    c.n_layer = 24;
    c.block_size = 512;
    c.ff_dim = 3456;
    return c;
}

inline ModelConfig preset_1b() {
    ModelConfig c;
    c.vocab_size = 32000;
    c.n_embd = 2048;
    c.n_head = 16;
    c.n_kv_head = 4;
    c.n_layer = 20;
    c.block_size = 512;
    c.ff_dim = 5504;
    return c;
}

inline ModelConfig preset_6b() {
    ModelConfig c;
    c.vocab_size = 32000;
    c.n_embd = 4096;
    c.n_head = 32;
    c.n_kv_head = 8;
    c.n_layer = 32;
    c.block_size = 512;
    c.ff_dim = 11008;
    return c;
}

inline long long read_step(const str& path, long long def = 0) {
    std::ifstream f(path);
    long long v = def;
    if (f) f >> v;
    return v;
}

inline void write_step(const str& path, long long v) {
    std::ofstream f(path);
    f << v;
}

inline float cosine_lr(int step, int warmup, int total, float max_lr, float min_lr) {
    if (step < warmup) return max_lr * (step + 1) / (float)warmup;
    float p = (float)(step - warmup) / (float)std::max(1, total - warmup);
    return min_lr + 0.5f * (max_lr - min_lr) * (1.0f + (float)std::cos(PI * p));
}

inline void clip_grad_norm(torch::nn::Module& model, double max_norm = 1.0) {
    double total = 0.0;
    for (auto& p : model.parameters()) {
        if (p.grad().defined()) {
            double n = p.grad().norm().item<double>();
            total += n * n;
        }
    }
    total = std::sqrt(total);
    double coef = max_norm / (total + 1e-6);
    if (coef < 1.0) {
        for (auto& p : model.parameters()) {
            if (p.grad().defined()) p.grad().mul_(coef);
        }
    }
}

inline torch::Device pick_device() {
#ifdef USE_CUDA
    if (torch::cuda::is_available()) {
        print_info("device: CUDA");
        return torch::Device(torch::kCUDA, 0);
    }
#endif
    print_info("device: CPU");
    return torch::Device(torch::kCPU);
}

inline void ensure_dirs() {
    Path("configs").mkdir();
    Path("ckpt").mkdir();
    Path("data").mkdir();
    Path("tokenizer").mkdir();
}

inline bool load_vocab_size(ModelConfig& cfg, const str& vocab_path) {
    int n = (int)read_lines(Path(vocab_path)).size();
    if (n <= 0) {
        print_warn("未找到 vocab.txt，沿用 vocab_size=", cfg.vocab_size);
        return true;
    }
    if (n > 65535) {
        print_error("vocab.txt 超过 65535，tokens.bin 当前 uint16 装不下");
        return false;
    }
    cfg.vocab_size = n;
    return true;
}

inline void maybe_bf16(SP<MiniMindModel>& model, const Args& args) {
    if (args.has("--bf16") || args.value("--dtype", "") == "bf16") {
        print_info("cast model to bfloat16");
        model->to(torch::kBFloat16);
    }
}

inline SP<MiniMindModel> make_model(
    const ModelConfig& cfg,
    const Args& args,
    const str& ckpt_base = "",
    const str& ckpt_resume = ""
) {
    str err;
    if (!validate_config(cfg, err)) {
        print_error("配置非法: ", err);
        std::exit(1);
    }

    bool use_sdpa = !(args.has("--no-sdpa"));
    auto model = mksp<MiniMindModel>(cfg, use_sdpa);

    int64_t n_params = 0;
    for (auto& p : model->parameters()) n_params += p.numel();
    print_info(format("params {:.2f}M", (double)n_params / 1e6));

    if (!ckpt_base.empty() && Path(ckpt_base).exists()) {
        print_info("load ckpt: ", ckpt_base);
        torch::load(model, ckpt_base);
    }
    if (!ckpt_resume.empty() && Path(ckpt_resume).exists()) {
        print_info("resume: ", ckpt_resume);
        torch::load(model, ckpt_resume);
    }

    maybe_bf16(model, args);
    return model;
}

struct ModelChoice {
    ModelConfig cfg;
    str config_path;
    str ckpt_path;
    str step_file;
};

inline ModelChoice ask_model_preset() {
    str choice;
    while (true) {
        println("========================================");
        println("选择训练模型：");
        println("  y = 0.5B（约 500M）");
        println("  n = 1B  （约 1.02B）");
        println("  b = 6B  （约 6.0B，需大显存/BF16）");
        print("输入 y / n / b: ");
        std::getline(std::cin, choice);

        if (choice == "y" || choice == "Y")
            return {preset_0p5b(), "configs/config_0.5b.txt",
                    "ckpt/minimind_0.5b.pt", "ckpt/pretrain_step_0.5b.txt"};
        if (choice == "n" || choice == "N")
            return {preset_1b(), "configs/config_1b.txt",
                    "ckpt/minimind_1b.pt", "ckpt/pretrain_step_1b.txt"};
        if (choice == "b" || choice == "B")
            return {preset_6b(), "configs/config_6b.txt",
                    "ckpt/minimind_6b.pt", "ckpt/pretrain_step_6b.txt"};

        println("输入无效，请重新输入。");
    }
}

struct TrainArgs {
    int total_steps = 100000;
    int grad_accum = 8;
    int save_every = 100;
    int warmup = 500;
    float max_lr = 3e-4f;
    float min_lr = 3e-5f;
    str ckpt_path;
    str step_file;
};

template<typename GetBatchFn, typename LossFn>
void train_model(
    SP<MiniMindModel> model,
    torch::optim::SGD& optimizer,
    const torch::Device& device,
    const TrainArgs& ta,
    int start_step,
    GetBatchFn get_batch,
    LossFn loss_fn
) {
    model->train();
    KVVec empty_kv;
    Timer timer("train");

    for (int step = start_step; step < ta.total_steps; ++step) {
        float lr = cosine_lr(step, ta.warmup, ta.total_steps, ta.max_lr, ta.min_lr);
        for (auto& g : optimizer.param_groups()) g.options().set_lr(lr);

        optimizer.zero_grad();
        float loss_sum = 0.0f;
        bool skip = false;

        for (int g = 0; g < ta.grad_accum; ++g) {
            auto batch = get_batch(step, g);
            auto& x = batch.first;
            auto& y = batch.second;

            if (!x.defined()) {
                skip = true;
                break;
            }

            auto logits = model->forward(x, empty_kv, false).first;
            auto loss = loss_fn(logits, y);

            if (!torch::isfinite(loss).item<bool>()) {
                print_warn("Loss 非有限值，跳过 step ", step);
                skip = true;
                break;
            }

            loss = loss / ta.grad_accum;
            loss.backward();
            loss_sum += loss.item<float>() * ta.grad_accum;
        }

        if (!skip) {
            clip_grad_norm(*model, 1.0);
            optimizer.step();
        }

        if (step % 10 == 0) {
            if (skip) {
                print_warn(format("Step {} skipped", step));
            } else {
                print_info(format("Step {} | Loss {:.4f} | LR {:.6f}",
                                  step, loss_sum / ta.grad_accum, lr));
            }
        }

        if (ta.save_every > 0 && step > 0 && step % ta.save_every == 0) {
            torch::save(model, ta.ckpt_path);
            write_step(ta.step_file, step);
            print_ok("saved: ", ta.ckpt_path, " step=", step);
        }
    }

    torch::save(model, ta.ckpt_path);
    write_step(ta.step_file, ta.total_steps);
}

#endif // TRAIN_COMMON_H