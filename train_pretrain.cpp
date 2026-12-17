#include <torch/torch.h>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdlib>
#include "config.h"
#include "dataset.h"
#include "model.h"

std::string arg_value(int argc, char** argv,
                      const std::string& name,
                      const std::string& def) {
    for (int i = 1; i < argc - 1; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return def;
}

int arg_int(int argc, char** argv,
            const std::string& name, int def) {
    return std::stoi(arg_value(argc, argv, name, std::to_string(def)));
}

float arg_float(int argc, char** argv,
                const std::string& name, float def) {
    return std::stof(arg_value(argc, argv, name, std::to_string(def)));
}

long long read_ll(const std::string& path, long long def = 0) {
    std::ifstream f(path);
    long long v = def;
    if (f) f >> v;
    return v;
}

void write_ll(const std::string& path, long long v) {
    std::ofstream f(path);
    f << v;
}

int count_lines(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    int n = 0;
    while (std::getline(f, line)) n++;
    return n;
}

float cosine_lr(int step, int warmup, int total,
                float max_lr, float min_lr) {
    if (step < warmup) {
        return max_lr * (step + 1) / (float)warmup;
    }
    float p = (float)(step - warmup) /
              (float)std::max(1, total - warmup);
    return min_lr + 0.5f * (max_lr - min_lr) *
           (1.0f + std::cos(3.1415926535f * p));
}

void clip_grad_norm(torch::nn::Module& model, double max_norm = 1.0) {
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

void apply_config_1b(ModelConfig& cfg) {
    cfg.vocab_size = 32000;
    cfg.n_embd = 2048;
    cfg.n_head = 16;
    cfg.n_kv_head = 4;
    cfg.n_layer = 20;
    cfg.block_size = 512;
    cfg.ff_dim = 5504;
    cfg.rope_theta = 10000.0f;
    cfg.norm_eps = 1e-5f;
}

void apply_config_0p5b(ModelConfig& cfg) {
    cfg.vocab_size = 32000;
    cfg.n_embd = 1280;
    cfg.n_head = 16;
    cfg.n_kv_head = 4;
    cfg.n_layer = 24;
    cfg.block_size = 512;
    cfg.ff_dim = 3456;
    cfg.rope_theta = 10000.0f;
    cfg.norm_eps = 1e-5f;
}

std::string ask_model_choice() {
    std::string choice;
    while (true) {
        std::cout << "========================================\n";
        std::cout << "选择训练模型：\n";
        std::cout << "  y = 0.5B（约 500M）\n";
        std::cout << "  n = 1B  （约 1.02B）\n";
        std::cout << "输入 y 或 n: ";
        std::getline(std::cin, choice);

        if (choice == "y" || choice == "Y") return "0.5b";
        if (choice == "n" || choice == "N") return "1b";

        std::cout << "输入无效，请重新输入。\n";
    }
}

int main(int argc, char** argv) {
    torch::set_num_threads(arg_int(argc, argv, "--threads", 8));

    std::string data_path =
        arg_value(argc, argv, "--data", "data/tokens.bin");
    std::string vocab_path =
        arg_value(argc, argv, "--vocab", "tokenizer/vocab.txt");

    std::string model_choice = ask_model_choice();

    ModelConfig cfg;
    std::string default_config_path;
    std::string default_ckpt_path;
    std::string default_step_file;

    if (model_choice == "1b") {
        apply_config_1b(cfg);
        default_config_path = "configs/config_1b.txt";
        default_ckpt_path = "ckpt/minimind_1b.pt";
        default_step_file = "ckpt/pretrain_step_1b.txt";
        std::cout << "已选择：1B 模型\n";
    } else {
        apply_config_0p5b(cfg);
        default_config_path = "configs/config_0.5b.txt";
        default_ckpt_path = "ckpt/minimind_0.5b.pt";
        default_step_file = "ckpt/pretrain_step_0.5b.txt";
        std::cout << "已选择：0.5B 模型\n";
    }

    std::string config_path =
        arg_value(argc, argv, "--config", default_config_path);
    std::string ckpt_path =
        arg_value(argc, argv, "--ckpt", default_ckpt_path);
    std::string step_file =
        arg_value(argc, argv, "--step-file", default_step_file);

    int total_steps = arg_int(argc, argv, "--steps", 100000);
    int grad_accum = arg_int(argc, argv, "--grad-accum", 8);
    int save_every = arg_int(argc, argv, "--save-every", 100);
    int warmup = arg_int(argc, argv, "--warmup", 500);
    float max_lr = arg_float(argc, argv, "--lr", 3e-4f);
    float min_lr = arg_float(argc, argv, "--min-lr", 3e-5f);

    std::system("mkdir -p configs ckpt data tokenizer");

    int vlines = count_lines(vocab_path);
    if (vlines > 0) cfg.vocab_size = vlines;

    save_config(cfg, config_path);
    std::cout << "配置已保存: " << config_path << "\n";

    TokenBinDataset dataset(data_path);
    std::cout << "tokens: " << dataset.size()
              << " | vocab: " << cfg.vocab_size
              << " | block: " << cfg.block_size << std::endl;

    auto model = std::make_shared<MiniMModel>(cfg);

    int64_t n_params = 0;
    for (auto& p : model->parameters()) n_params += p.numel();
    std::cout << "params: " << (double)n_params / 1e6 << " M" << std::endl;

    if (std::ifstream(ckpt_path)) {
        std::cout << "load ckpt: " << ckpt_path << std::endl;
        torch::load(model, ckpt_path);
    } else {
        std::cout << "未找到权重，随机初始化: " << ckpt_path << std::endl;
    }

    torch::Device device(torch::kCPU);
#ifdef USE_CUDA
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA, 0);
        std::cout << "device: CUDA" << std::endl;
    }
#endif
    model->to(device);

    torch::optim::SGD optimizer(
        model->parameters(),
        torch::optim::SGDOptions(max_lr)
            .momentum(0.9)
            .weight_decay(0.01)
    );

    int start_step = (int)read_ll(step_file, 0);
    std::cout << "start step: " << start_step << std::endl;
    model->train();

    std::vector<std::pair<torch::Tensor, torch::Tensor>> empty_kv;

    for (int step = start_step; step < total_steps; ++step) {
        float lr = cosine_lr(step, warmup, total_steps, max_lr, min_lr);
        for (auto& g : optimizer.param_groups()) {
            g.options().set_lr(lr);
        }

        optimizer.zero_grad();
        float loss_sum = 0.0f;

        for (int g = 0; g < grad_accum; ++g) {
            size_t start = dataset.random_start(cfg.block_size);
            std::vector<int64_t> chunk;
            dataset.get_chunk(start, cfg.block_size, chunk);

            auto x = torch::from_blob(
                chunk.data(),
                {1, cfg.block_size},
                torch::kLong
            ).clone().to(device);

            auto y = torch::from_blob(
                chunk.data() + 1,
                {1, cfg.block_size},
                torch::kLong
            ).clone().to(device);

            auto out = model->forward(x, empty_kv, false);
            auto logits = out.first;

            auto loss = torch::nn::functional::cross_entropy(
                logits.view({-1, (int64_t)cfg.vocab_size}),
                y.view({-1})
            );

            loss = loss / grad_accum;
            loss.backward();

            loss_sum += loss.item<float>() * grad_accum;
        }

        clip_grad_norm(*model, 1.0);
        optimizer.step();

        if (step % 10 == 0) {
            std::cout << "Step " << step
                      << " | Loss: " << (loss_sum / grad_accum)
                      << " | LR: " << lr << std::endl;
        }

        if (step > 0 && step % save_every == 0) {
            torch::save(model, ckpt_path);
            write_ll(step_file, step);
            std::cout << "saved: " << ckpt_path
                      << " step=" << step << std::endl;
        }
    }

    torch::save(model, ckpt_path);
    write_ll(step_file, total_steps);
    std::cout << "pretrain done" << std::endl;
    return 0;
}