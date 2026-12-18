#include "zinc.h"
#include "config.h"
#include "tokenizer.h"
#include "sampling.h"
#include "model.h"

ZINC_MAIN {
    Args args(argc, argv);
    torch::set_num_threads(std::stoi(args.value("--threads", "8")));

    ModelConfig cfg;
    if (!load_config(cfg, args.value("--config", "configs/config_1b.txt"))) {
        print_error("无法读取配置");
        return 1;
    }

    str err;
    if (!validate_config(cfg, err)) {
        print_error("配置非法: ", err);
        return 1;
    }

    BPETokenizer tok;
    if (!tok.load(args.value("--vocab", "tokenizer/vocab.txt"),
                  args.value("--merges", "tokenizer/merges.txt"))) {
        print_error("加载 tokenizer 失败");
        return 1;
    }

    str ckpt_path = args.value("--ckpt", "ckpt/minimind_1b_sft.pt");
    if (!Path(ckpt_path).exists()) {
        print_error("找不到权重: ", ckpt_path);
        return 1;
    }

    try {
        auto model = mksp<MiniMindModel>(cfg);

        print_info("load ckpt: ", ckpt_path);
        torch::load(model, ckpt_path);

        bool use_bf16 =
            args.has("--bf16") || args.value("--dtype", "") == "bf16";

        if (use_bf16) {
            print_info("cast model to bfloat16");
            model->to(torch::kBFloat16);
        }

        torch::Device device(torch::kCPU);
#ifdef USE_CUDA
        if (torch::cuda::is_available()) {
            device = torch::Device(torch::kCUDA, 0);
            print_info("device: CUDA");
        } else {
            print_info("device: CPU");
        }
#else
        print_info("device: CPU");
#endif

        model->to(device);
        model->eval();
        torch::NoGradGuard no_grad;

        int   max_new = std::stoi(args.value("--max-new", "512"));
        float temp    = std::stof(args.value("--temp", "0.7"));
        int   top_k   = std::stoi(args.value("--top-k", "40"));
        float top_p   = std::stof(args.value("--top-p", "0.9"));
        float rep_pen = std::stof(args.value("--rep-penalty", "1.15"));

        while (true) {
            print("\n你: ");
            str input;
            if (!std::getline(std::cin, input)) break;

            input = trim(input);
            if (input == "q" || input == "quit") break;
            if (input.empty()) continue;

            str prompt = "<|user|>" + input + "<|assistant|><think>";
            auto ids = tok.encode(prompt);
            if (ids.empty()) continue;

            if ((int)ids.size() > cfg.block_size) {
                print_warn("prompt 过长，截断到 block_size");
                ids.erase(ids.begin(), ids.end() - cfg.block_size);
            }

            auto input_tensor = torch::from_blob(
                ids.data(), {1, (int64_t)ids.size()}, torch::kLong
            ).clone().to(device);

            KVVec past_kv;
            auto out = model->forward(input_tensor, past_kv, true);
            past_kv = out.second;

            auto logits = out.first[0][out.first.size(1) - 1]
                              .to(torch::kFloat32);

            print("\n[思考] ");
            Vec<int> recent;

            for (int i = 0; i < max_new; ++i) {
                int next_id = sample_token(
                    logits, temp, top_k, top_p, rep_pen, recent
                );

                if (next_id == tok.end_id() || next_id == tok.eos_id()) {
                    break;
                }

                if (next_id == tok.think_end_id()) {
                    print("\n[回答] ");
                } else if (next_id != tok.think_start_id()
                        && next_id != tok.user_id()
                        && next_id != tok.assistant_id()) {
                    print(tok.decode_token(next_id));
                }

                recent.push_back(next_id);
                if (recent.size() > 64) recent.erase(recent.begin());

                auto next_tensor = torch::full(
                    {1, 1}, next_id,
                    torch::TensorOptions()
                        .dtype(torch::kLong)
                        .device(device)
                );

                out = model->forward(next_tensor, past_kv, true);
                past_kv = out.second;

                logits = out.first[0][out.first.size(1) - 1]
                             .to(torch::kFloat32);
            }

            println();
        }
    } catch (const std::exception& e) {
        print_error("推理失败: ", e.what());
        return 1;
    }

    return 0;
}