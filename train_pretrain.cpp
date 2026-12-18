#include "zinc.h"
#include "train_common.h"
#include "dataset.h"

ZINC_MAIN {
    Args args(argc, argv);
    torch::set_num_threads(std::stoi(args.value("--threads", "8")));
    ensure_dirs();

    auto mc = ask_model_preset();

    str vocab_path  = args.value("--vocab", "tokenizer/vocab.txt");
    str config_path = args.value("--config", mc.config_path);
    str ckpt_path   = args.value("--ckpt", mc.ckpt_path);
    str step_file   = args.value("--step-file", mc.step_file);

    if (!load_vocab_size(mc.cfg, vocab_path)) return 1;
    save_config(mc.cfg, config_path);

    try {
        TokenBinDataset dataset(args.value("--data", "data/tokens.bin"));

        if (dataset.size() <= (size_t)mc.cfg.block_size + 1) {
            print_error("tokens.bin 太小");
            return 1;
        }

        print_info(format("tokens={} vocab={} block={}",
                          dataset.size(), mc.cfg.vocab_size, mc.cfg.block_size));

        auto model = make_model(mc.cfg, args, ckpt_path);
        auto device = pick_device();
        model->to(device);

        TrainArgs ta;
        ta.total_steps = std::stoi(args.value("--steps", "100000"));
        ta.grad_accum  = std::stoi(args.value("--grad-accum", "8"));
        ta.save_every  = std::stoi(args.value("--save-every", "100"));
        ta.warmup      = std::stoi(args.value("--warmup", "500"));
        ta.max_lr      = std::stof(args.value("--lr", "3e-4"));
        ta.min_lr      = std::stof(args.value("--min-lr", "3e-5"));
        ta.ckpt_path   = ckpt_path;
        ta.step_file   = step_file;

        torch::optim::SGD optimizer(
            model->parameters(),
            torch::optim::SGDOptions(ta.max_lr).momentum(0.9).weight_decay(0.01)
        );

        auto get_batch = [&](int, int) {
            Vec<i64> chunk;
            dataset.get_chunk(dataset.random_start(mc.cfg.block_size),
                              mc.cfg.block_size, chunk);

            auto x = torch::from_blob(chunk.data(),
                                      {1, mc.cfg.block_size}, torch::kLong)
                         .clone().to(device);
            auto y = torch::from_blob(chunk.data() + 1,
                                      {1, mc.cfg.block_size}, torch::kLong)
                         .clone().to(device);
            return std::make_pair(x, y);
        };

        auto loss_fn = [&](torch::Tensor logits, torch::Tensor y) {
            auto logits_f = logits.to(torch::kFloat32);
            return torch::nn::functional::cross_entropy(
                logits_f.view({-1, mc.cfg.vocab_size}), y.view({-1}));
        };

        train_model(model, optimizer, device, ta,
                    (int)read_step(step_file), get_batch, loss_fn);

        print_ok("pretrain done");
    } catch (const std::exception& e) {
        print_error("训练失败: ", e.what());
        return 1;
    }

    return 0;
}