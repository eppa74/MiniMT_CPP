#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <cmath>
#include "config.h"
#include "tokenizer.h"
#include "model.h"

std::string arg_value(int argc, char** argv,
                      const std::string& name,
                      const std::string& def) {
    for (int i = 1; i < argc - 1; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return def;
}

int sample_token(torch::Tensor logits,
                 float temp,
                 int top_k,
                 float top_p,
                 float rep_pen,
                 const std::vector<int>& recent) {
    logits = logits.clone().to(torch::kCPU);

    if (rep_pen > 1.0f) {
        for (int id : recent) {
            if (id < 0 || id >= (int)logits.size(0)) continue;
            float v = logits[id].item<float>();
            logits[id] = v > 0 ? v / rep_pen : v * rep_pen;
        }
    }

    if (temp <= 1e-5f) {
        return (int)torch::argmax(logits, 0).item<int64_t>();
    }

    logits = logits / temp;

    if (top_k > 0 && top_k < (int)logits.size(0)) {
        auto topv = std::get<0>(torch::topk(logits, top_k));
        logits = logits.masked_fill(
            logits < topv.min(),
            -std::numeric_limits<float>::infinity()
        );
    }

    auto probs = torch::softmax(logits, 0);

    if (top_p > 0.0f && top_p < 1.0f) {
        auto sorted = torch::sort(probs, 0, true);
        auto sp = std::get<0>(sorted);
        auto si = std::get<1>(sorted);

        auto cum = torch::cumsum(sp, 0);
        auto prev_cum = cum - sp;
        auto keep = prev_cum < top_p;

        sp = sp * keep.to(sp.dtype());
        sp = sp / sp.sum();

        int chosen = (int)torch::multinomial(sp, 1).item<int64_t>();
        return (int)si[chosen].item<int64_t>();
    }

    return (int)torch::multinomial(probs, 1).item<int64_t>();
}

int main(int argc, char** argv) {
    torch::set_num_threads(8);

    std::string config_path =
        arg_value(argc, argv, "--config", "configs/config_1b.txt");
    std::string vocab_path =
        arg_value(argc, argv, "--vocab", "tokenizer/vocab.txt");
    std::string merges_path =
        arg_value(argc, argv, "--merges", "tokenizer/merges.txt");
    std::string ckpt_path =
        arg_value(argc, argv, "--ckpt", "ckpt/minimind_1b_sft.pt");

    int max_new = std::stoi(arg_value(argc, argv, "--max-new", "512"));
    float temp = std::stof(arg_value(argc, argv, "--temp", "0.7"));
    int top_k = std::stoi(arg_value(argc, argv, "--top-k", "40"));
    float top_p = std::stof(arg_value(argc, argv, "--top-p", "0.9"));
    float rep_pen = std::stof(arg_value(argc, argv, "--rep-penalty", "1.1"));

    ModelConfig cfg;
    load_config(cfg, config_path);

    BPETokenizer tok;
    if (!tok.load(vocab_path, merges_path)) {
        std::cerr << "load tokenizer failed" << std::endl;
        return 1;
    }

    auto model = std::make_shared<MiniMModel>(cfg);
    std::cout << "load ckpt: " << ckpt_path << std::endl;
    torch::load(model, ckpt_path);

    torch::Device device(torch::kCPU);
#ifdef USE_CUDA
    if (torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA, 0);
    }
#endif
    model->to(device);
    model->eval();

    torch::NoGradGuard no_grad;

    while (true) {
        std::cout << "\n你: ";
        std::string input;
        std::getline(std::cin, input);

        if (input == "q" || input == "quit") break;
        if (input.empty()) continue;

        std::string prompt_text =
            "<|user|>" + input + "<|assistant|><think>";

        auto ids = tok.encode(prompt_text);
        if (ids.empty()) continue;

        auto tensor = torch::from_blob(
            ids.data(),
            {1, (int64_t)ids.size()},
            torch::kLong
        ).clone().to(device);

        std::vector<std::pair<torch::Tensor, torch::Tensor>> past_kv;
        auto out = model->forward(tensor, past_kv, true);
        past_kv = out.second;
        auto logits = out.first[0][out.first.size(1) - 1];

        std::cout << "\n[思考] " << std::flush;

        std::vector<int> recent;

        for (int i = 0; i < max_new; ++i) {
            int next_id = sample_token(
                logits,
                temp,
                top_k,
                top_p,
                rep_pen,
                recent
            );

            if (next_id == tok.end_id() || next_id == tok.eos_id()) break;

            if (next_id == tok.think_end_id()) {
                std::cout << "\n[回答] " << std::flush;
            } else if (next_id == tok.think_start_id() ||
                       next_id == tok.user_id() ||
                       next_id == tok.assistant_id()) {
                // ignore
            } else {
                std::cout << tok.decode_token(next_id) << std::flush;
            }

            recent.push_back(next_id);
            if (recent.size() > 64) recent.erase(recent.begin());

            auto next_tensor = torch::full(
                {1, 1},
                next_id,
                torch::TensorOptions()
                    .dtype(torch::kLong)
                    .device(device)
            );

            out = model->forward(next_tensor, past_kv, true);
            past_kv = out.second;
            logits = out.first[0][out.first.size(1) - 1];
        }

        std::cout << std::endl;
    }

    return 0;
}