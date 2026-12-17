#include <torch/torch.h>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <random>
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

int main(int argc, char** argv) {
    torch::set_num_threads(arg_int(argc, argv, "--threads", 8));

    std::string data_path =
        arg_value(argc, argv, "--data", "data/sft.bin");
    std::string config_path =
        arg_value(argc, argv, "--config", "configs/config_1b.txt");
    std::string base_ckpt =
        arg_value(argc, argv, "--base", "ckpt/minimind_1b.pt");
    std::string out_ckpt =
        arg_value(argc, argv, "--out", "ckpt/minimind_1b_sft.pt");
    std::string step_file =
        arg_value(argc, argv, "--step-file", "ckpt/sft_step.txt");

    int total_steps = arg_int(argc, argv, "--steps", 5000);
    int grad_accum = arg_int(argc, argv, "--grad-accum", 4);
    int save_every = arg_int(argc, argv, "--save-every", 200);
    float lr = arg_float(argc, argv, "--lr", 1e-4f);

    ModelConfig cfg;
    load_config(cfg, config_path);

    SftBinDataset dataset(data_path, cfg.block_size);
    std::cout << "sft records: " << dataset.size()
              << " | block: " << cfg.block_size << std::endl;

    auto model = std::make_shared<MiniMModel>(cfg);
    std::cout << "load base: " << base_ckpt << std::endl;
    torch::load(model, base_ckpt);

    torch::Device device(torch::kCPU);
#ifdef USE_CUDA
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA, 0);
    }
#endif
    model->to(device);

    if (std::ifstream(out_ckpt)) {
        std::cout << "resume sft: " << out_ckpt << std::endl;
        torch::load(model, out_ckpt);
        model->to(device);
    }

    torch::optim::SGD optimizer(
        model->parameters(),
        torch::optim::SGDOptions(lr)
            .momentum(0.9)
            .weight_decay(0.01)
    );

    int start_step = (int)read_ll(step_file, 0);
    model->train();

    std::mt19937 rng(42);
    std::vector<int64_t> x_ids;
    std::vector<int64_t> y_ids;
    std::vector<std::pair<torch::Tensor, torch::Tensor>> empty_kv;

    for (int step = start_step; step < total_steps; ++step) {
        optimizer.zero_grad();
        float loss_sum = 0.0f;

        for (int g = 0; g < grad_accum; ++g) {
            size_t idx = rng() % dataset.size();
            if (!dataset.get_record(idx, x_ids, y_ids)) {
                g--;
                continue;
            }

            auto x = torch::from_blob(
                x_ids.data(),
                {1, cfg.block_size},
                torch::kLong
            ).clone().to(device);

            auto y = torch::from_blob(
                y_ids.data(),
                {1, cfg.block_size},
                torch::kLong
            ).clone().to(device);

            auto out = model->forward(x, empty_kv, false);
            auto loss = masked_cross_entropy(out.first, y);

            loss = loss / grad_accum;
            loss.backward();

            loss_sum += loss.item<float>() * grad_accum;
        }

        clip_grad_norm(*model, 1.0);
        optimizer.step();

        if (step % 10 == 0) {
            std::cout << "SFT Step " << step
                      << " | Loss: " << (loss_sum / grad_accum)
                      << std::endl;
        }

        if (step > start_step && step % save_every == 0) {
            torch::save(model, out_ckpt);
            write_ll(step_file, step);
            std::cout << "saved: " << out_ckpt
                      << " step=" << step << std::endl;
        }
    }

    torch::save(model, out_ckpt);
    write_ll(step_file, total_steps);
    std::cout << "sft done" << std::endl;
    return 0;
}