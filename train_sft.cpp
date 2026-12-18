#include "zinc.h"
#include "train_common.h"
#include "dataset.h"

ZINC_MAIN {
    Args args(argc, argv);
    torch::set_num_threads(std::stoi(args.value("--threads", "8")));
    Path("ckpt").mkdir();

    ModelConfig cfg;
    if (!load_config(cfg, args.value("--config", "configs/config_1b.txt"))) {
        print_error("无法读取配置");
        return 1;
    }

    str base_ckpt = args.value("--base", "ckpt/minimind_1b.pt");
    str out_ckpt  = args.value("--out",  "ckpt/minimind_1b_sft.pt");
    str step_file = args.value("--step-file", "ckpt/sft_step.txt");

    try {
        SftBinDataset dataset(args.value("--data", "data/sft.bin"), cfg.block_size);

        if (dataset.size() == 0) {
            print_error("sft.bin 没有有效记录");
            return 1;
        }

        print_info(format("sft records={} block={}",
                          dataset.size(), cfg.block_size));

        if (!Path(base_ckpt).exists()) {
            print_error("找不到基础权重: ", base_ckpt);
            return 1;
        }

        auto model = make_model(cfg, args, base_ckpt, out_ckpt);
        auto device = pick_device();
        model->to(device);

        TrainArgs ta;
        ta.total_steps = std::stoi(args.value("--steps", "5000"));
        ta.grad_accum  = std::stoi(args.value("--grad-accum", "4"));
        ta.save_every  = std::stoi(args.value("--save-every", "200"));
        ta.warmup      = 0;
        ta.max_lr      = std::stof(args.value("--lr", "1e-4"));
        ta.min_lr      = ta.max_lr;
        ta.ckpt_path   = out_ckpt;
        ta.step_file   = step_file;

        torch::optim::SGD optimizer(
            model->parameters(),
            torch::optim::SGDOptions(ta.max_lr).momentum(0.9).weight_decay(0.01)
        );

        Random rng(42);

        auto get_batch = [&](int, int) {
            Vec<i64> x_ids, y_ids;
            size_t idx = (size_t)rng.next_i64((i64)dataset.size() - 1);

            if (!dataset.get_record(idx, x_ids, y_ids)) {
                return std::pair<torch::Tensor, torch::Tensor>{};
            }

            auto x = torch::from_blob(x_ids.data(),
                                      {1, cfg.block_size}, torch::kLong)
                         .clone().to(device);
            auto y = torch::from_blob(y_ids.data(),
                                      {1, cfg.block_size}, torch::kLong)
                         .clone().to(device);
            return std::make_pair(x, y);
        };

        auto loss_fn = [](torch::Tensor logits, torch::Tensor y) {
            auto logits_f = logits.to(torch::kFloat32);
            return masked_cross_entropy(logits_f, y);
        };

        train_model(model, optimizer, device, ta,
                    (int)read_step(step_file), get_batch, loss_fn);

        print_ok("sft done");
    } catch (const std::exception& e) {
        print_error("SFT 失败: ", e.what());
        return 1;
    }

    return 0;
}