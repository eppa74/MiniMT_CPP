# MiniMT_CPP

[![License: GPL-3.0](https://img.shields.io/badge/License-GPLv3-blue.svg)](./LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/compiler_support)

[English Version](./README_EN.md)

> 📖 **完整全流程命令请看：[命令集.md](./命令集.md)**
>
> 包含电脑端 / 服务器端、手机端 Termux、Python 生成 tokenizer / tokens.bin / sft.bin、贴吧/鲁迅语料清洗、预训练、SFT、推理、断点续训和全部文件清单。
>
> ⚠️ 本项目的 0.5B / 1B / 6B 参数和显存需求偏高，不一定适合个人或小团队直接全参训练。手机 Termux 只建议编译验证和 smoke 测试；正式训练请使用 Linux / WSL2 + CUDA 服务器，或改用 LoRA / QLoRA。6B 当前只是配置和 BF16/SDPA 支持，不代表消费级单卡能训练。

一个用 **C++ + LibTorch** 从底层手写的现代小型大语言模型项目。

它不是“作为 AI 助手，我很乐意为您服务”的套壳聊天机器人，而是尽量把一个小型 LLM 的关键链路完整走通：

- 现代 Transformer：RMSNorm / RoPE / GQA / SwiGLU / KV Cache
- ByteLevel BPE 分词与固定词表
- 二进制 token 流 `tokens.bin`
- 预训练 / SFT 思维链微调 / 推理分离
- 终端交互选择训练 **0.5B / 1B / 6B**
- 训练默认启用 SDPA，避免物化 `T×T` 注意力分数矩阵
- 支持 `--bf16` 混合精度
- Termux 手机端编译验证 + 极小配置冒烟测试
- Linux / WSL2 + CUDA 服务器正式训练
- 为后续人类风格、角色风格、`<think>` 思维链数据微调提供骨架
- 支持贴吧 / 鲁迅等本地语料清洗、混合与 SFT 数据生成

> 本仓库**不包含**以下文件：
>
> - `data/raw/*.jsonl`：原始训练语料
> - `data/sft_think.jsonl`：SFT 思维链原始数据
> - `data/tokens.bin`：由 `prepare_data.py` 生成
> - `data/sft.bin`：由 `prepare_data.py` 生成
> - `data/test_tokens.bin`：手机冒烟测试随机 token
> - `tokenizer/tokenizer.json`：由 `prepare_data.py` 生成
> - `tokenizer/vocab.txt`：由 `prepare_data.py` 生成
> - `tokenizer/merges.txt`：由 `prepare_data.py` 生成
> - `ckpt/*.pt`：训练生成的权重
> - `ckpt/*step*.txt`：断点续训步数文件
>
> 这些文件体积大，应由使用者在本地准备或生成。GitHub 仓库只保留代码、配置、脚本和文档。

---

## 一、仓库结构

```text
MiniMT_CPP/
├── README.md
├── README_EN.md
├── 命令集.md
├── LICENSE
├── .gitignore
├── CMakeLists.txt
├── zinc.h
├── config.h
├── tokenizer.h
├── dataset.h
├── model.h
├── train_common.h
├── sampling.h
├── train_pretrain.cpp
├── train_sft.cpp
├── infer.cpp
├── prepare_data.py
├── configs/
│   ├── config_smoke.txt
│   ├── config_0.5b.txt
│   ├── config_1b.txt
│   └── config_6b.txt
└── scripts/
    ├── clean_tieba.py
    ├── make_mix.py
    └── make_sft_zsr.py
```

仓库包含

· zinc.h：项目精简基础工具头（Args / Path / 日志 / Timer / Random / format 等）
· config.h：模型配置读写、validate_config
· tokenizer.h：ByteLevel BPE 的 C++ 实现
· dataset.h：tokens.bin / sft.bin 的 mmap 读取与 masked_cross_entropy
· model.h：RMSNorm / RoPE / GQA / SwiGLU / KV Cache，训练默认 SDPA
· train_common.h：0.5B / 1B / 6B 预设、LR、梯度裁剪、设备选择、模型加载、通用训练循环
· sampling.h：温度 / top-k / top-p / 重复惩罚采样
· prepare_data.py：BPE 训练、tokens.bin、sft.bin 生成
· train_pretrain.cpp：预训练，启动时交互选择 0.5B / 1B / 6B
· train_sft.cpp：SFT / <think> 思维链微调
· infer.cpp：KV Cache 推理，支持 --bf16
· CMakeLists.txt：Linux / WSL2 / 服务器编译
· configs/：smoke、0.5B、1B、6B 配置
· scripts/：贴吧清洗、语料混合、狂风格 SFT 数据生成
· 命令集.md：完整全流程命令
· LICENSE：GPL-3.0

仓库不包含

```text
data/raw/*.jsonl          原始训练语料
data/sft_think.jsonl      SFT 思维链原始数据
data/tokens.bin           由 prepare_data.py 生成
data/sft.bin              由 prepare_data.py 生成
data/test_tokens.bin      手机冒烟测试随机 token
tokenizer/tokenizer.json  由 prepare_data.py 生成
tokenizer/vocab.txt       由 prepare_data.py 生成
tokenizer/merges.txt      由 prepare_data.py 生成
ckpt/*.pt                 训练生成的权重
ckpt/*step*.txt           断点续训步数文件
```

Git 不追踪空文件夹。首次本地运行前先建目录：

```bash
mkdir -p data/raw ckpt tokenizer configs
```

---

二、模型配置

smoke

configs/config_smoke.txt

```text
vocab_size 32000
n_embd 128
n_head 4
n_kv_head 2
n_layer 2
block_size 64
ff_dim 344
rope_theta 10000
norm_eps 1e-5
```

只用于手机 / Termux 编译验证和最小前向、反向、保存测试，不具备实际语言能力。

0.5B

configs/config_0.5b.txt

```text
vocab_size 32000
n_embd 1280
n_head 16
n_kv_head 4
n_layer 24
block_size 512
ff_dim 3456
rope_theta 10000
norm_eps 1e-5
```

约 5 亿参数。

1B

configs/config_1b.txt

```text
vocab_size 32000
n_embd 2048
n_head 16
n_kv_head 4
n_layer 20
block_size 512
ff_dim 5504
rope_theta 10000
norm_eps 1e-5
```

约 1.02B 参数。

6B

configs/config_6b.txt

```text
vocab_size 32000
n_embd 4096
n_head 32
n_kv_head 8
n_layer 32
block_size 512
ff_dim 11008
rope_theta 10000
norm_eps 1e-5
```

约 6B 参数。需要 BF16、大显存或多卡；24G / 48G 单卡不足以从零全参训练。

---

三、环境准备

1. Linux / WSL2 / GPU 服务器

```bash
sudo apt update
sudo apt install -y build-essential cmake python3 python3-pip
pip install numpy tokenizers
```

下载对应版本 LibTorch，解压到例如 ~/libtorch：

```bash
export LIBTORCH=$HOME/libtorch
export LD_LIBRARY_PATH=$LIBTORCH/lib:$LD_LIBRARY_PATH
```

CUDA 版编译时使用 -DUSE_CUDA=ON，并在代码中通过 USE_CUDA 宏切换设备。

2. 手机 Termux

· 使用 F-Droid 或 GitHub 版 Termux，不建议用 Play Store 旧版
· 安装 clang、cmake、Python、PyTorch C++ 库
· 安卓共享存储 /storage/... 不能直接执行二进制，需要先复制到 ~ 再运行
· 手机只建议编译验证和 smoke 测试，不要真正训练 0.5B / 1B / 6B 全参数

---

四、数据准备

1. 原始语料

放到：

```text
data/raw/lccc.jsonl
```

或：

```text
data/raw/tieba_raw.txt
data/raw/luxun.jsonl
```

每行至少：

```json
{"text": "一段中文语料"}
```

纯文本行也兼容。可以放多个 .jsonl 文件。

2. 贴吧语料清洗

```bash
cd MiniMT_CPP

python3 scripts/clean_tieba.py \
  --inputs data/raw/tieba_raw.txt \
  --out data/raw/tieba.jsonl \
  --min-len 4 \
  --max-len 1000 \
  --max-lines 500000
```

3. 贴吧 + 鲁迅混合

```bash
python3 scripts/make_mix.py \
  --tieba data/raw/tieba.jsonl \
  --luxun data/raw/luxun.jsonl \
  --out data/raw/mix.jsonl \
  --tieba-per-luxun 4 \
  --max-tieba-lines 500000
```

默认约 80% 贴吧 + 20% 鲁迅。只训贴吧可直接用 data/raw/tieba.jsonl。

4. 训练 BPE 分词器

```bash
python3 prepare_data.py \
  --mode tokenizer \
  --inputs data/raw/mix.jsonl \
  --vocab-size 32000 \
  --tokenizer-dir tokenizer
```

生成：

```text
tokenizer/tokenizer.json
tokenizer/vocab.txt
tokenizer/merges.txt
```

词表一旦生成后，预训练、SFT、推理都必须使用同一份，否则 embedding 和输出层形状对不上。

5. 生成预训练 tokens.bin

```bash
python3 prepare_data.py \
  --mode pretrain \
  --inputs data/raw/mix.jsonl \
  --tokenizer-dir tokenizer \
  --out data/tokens.bin
```

tokens.bin 是 uint16 的 token ID 流，不是文本，不要用文本编辑器直接打开。

6. 生成狂风格 SFT 数据

```bash
python3 scripts/make_sft_zsr.py \
  --out data/sft_think.jsonl \
  --repeat 300
```

准备 data/sft_think.jsonl 后转换：

```bash
python3 prepare_data.py \
  --mode sft \
  --input data/sft_think.jsonl \
  --tokenizer-dir tokenizer \
  --block-size 512 \
  --out data/sft.bin
```

SFT 使用格式：

```text
<|user|>问题<|assistant|><think>思考</think>回答<|end|>
```

训练时对 prompt 部分做 loss mask，只训练 assistant / think / answer 部分。

---

五、编译

Linux / WSL2

```bash
cd MiniMT_CPP

# CUDA 版
cmake -B build -DCMAKE_PREFIX_PATH=$LIBTORCH -DUSE_CUDA=ON
cmake --build build -j

# CPU 版
cmake -B build -DCMAKE_PREFIX_PATH=$LIBTORCH -DUSE_CUDA=OFF
cmake --build build -j
```

Termux 直接 clang++ 编译示例

```bash
export TORCH_INC=$PREFIX/lib/python3.14/site-packages/torch/include
export TORCH_API=$TORCH_INC/torch/csrc/api/include
export TORCH_LIB=$PREFIX/lib/python3.14/site-packages/torch/lib

clang++ train_pretrain.cpp -o train_pretrain \
-D_GLIBCXX_USE_CXX11_ABI=1 \
-I$TORCH_INC -I$TORCH_API -L$TORCH_LIB \
-ltorch -ltorch_cpu -lc10 \
-std=c++20 -O1

cp train_pretrain ~/train_pretrain
chmod +x ~/train_pretrain
cd ~
export LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH
```

---

六、预训练

train_pretrain 启动后会在终端交互选择模型规模：

```text
选择训练模型：
  y = 0.5B（约 500M）
  n = 1B  （约 1.02B）
  b = 6B  （约 6.0B，需大显存/BF16）
输入 y / n / b:
```

对应默认路径：

```text
y -> configs/config_0.5b.txt, ckpt/minimind_0.5b.pt, ckpt/pretrain_step_0.5b.txt
n -> configs/config_1b.txt,   ckpt/minimind_1b.pt,   ckpt/pretrain_step_1b.txt
b -> configs/config_6b.txt,   ckpt/minimind_6b.pt,   ckpt/pretrain_step_6b.txt
```

运行：

```bash
./build/train_pretrain \
  --data data/tokens.bin \
  --vocab tokenizer/vocab.txt \
  --steps 100000 \
  --grad-accum 8 \
  --lr 3e-4 \
  --min-lr 3e-5 \
  --warmup 500 \
  --save-every 100 \
  --threads 8
```

6B / 显存紧张时加 BF16：

```bash
./build/train_pretrain \
  --data data/tokens.bin \
  --vocab tokenizer/vocab.txt \
  --steps 100000 \
  --grad-accum 8 \
  --lr 3e-4 \
  --min-lr 3e-5 \
  --warmup 500 \
  --save-every 100 \
  --threads 8 \
  --bf16
```

说明：

· 训练默认使用 SDPA（scaled_dot_product_attention），不再物化完整 T×T 分数矩阵
· 需要回退旧注意力路径时加 --no-sdpa
· --bf16 会把模型转 BF16，loss 前 logits 转 FP32
· 1B 可不用 BF16；6B 基本必须 BF16

也可以显式覆盖路径：

```bash
./build/train_pretrain \
  --data data/tokens.bin \
  --vocab tokenizer/vocab.txt \
  --config configs/config_1b.txt \
  --ckpt ckpt/minimind_1b.pt \
  --step-file ckpt/pretrain_step_1b.txt
```

断点续训

权重和步数文件分开保存。重启同一模型选择后会自动读取：

```text
ckpt/minimind_0.5b.pt + ckpt/pretrain_step_0.5b.txt
ckpt/minimind_1b.pt   + ckpt/pretrain_step_1b.txt
ckpt/minimind_6b.pt   + ckpt/pretrain_step_6b.txt
```

OOM 被杀后可直接重新运行，也可以套自动重启：

```bash
while true; do
  ./build/train_pretrain \
    --data data/tokens.bin \
    --vocab tokenizer/vocab.txt \
    --steps 100000 \
    --grad-accum 8 \
    --lr 3e-4 \
    --min-lr 3e-5 \
    --warmup 500 \
    --save-every 100 \
    --bf16
  echo "进程退出，5 秒后从断点继续..."
  sleep 5
done
```

---

七、SFT / 思维链微调

```bash
./build/train_sft \
  --data data/sft.bin \
  --config configs/config_1b.txt \
  --base ckpt/minimind_1b.pt \
  --out ckpt/minimind_1b_sft.pt \
  --step-file ckpt/sft_step.txt \
  --steps 5000 \
  --grad-accum 4 \
  --lr 1e-4 \
  --save-every 200
```

6B SFT：

```bash
./build/train_sft \
  --data data/sft.bin \
  --config configs/config_6b.txt \
  --base ckpt/minimind_6b.pt \
  --out ckpt/minimind_6b_sft.pt \
  --step-file ckpt/sft_step_6b.txt \
  --steps 5000 \
  --grad-accum 4 \
  --lr 1e-4 \
  --save-every 200 \
  --bf16
```

---

八、推理

```bash
./build/infer \
  --config configs/config_1b.txt \
  --vocab tokenizer/vocab.txt \
  --merges tokenizer/merges.txt \
  --ckpt ckpt/minimind_1b_sft.pt \
  --max-new 512 \
  --temp 0.7 \
  --top-k 40 \
  --top-p 0.9 \
  --rep-penalty 1.15
```

6B 推理建议 BF16：

```bash
./build/infer \
  --config configs/config_6b.txt \
  --vocab tokenizer/vocab.txt \
  --merges tokenizer/merges.txt \
  --ckpt ckpt/minimind_6b_sft.pt \
  --max-new 512 \
  --temp 0.7 \
  --top-k 40 \
  --top-p 0.9 \
  --rep-penalty 1.15 \
  --bf16
```

输出分两段：

```text
[思考] ...
[回答] ...
```

支持 KV Cache、temperature、top-k、top-p、repetition penalty、BF16。

---

九、手机 Termux 冒烟测试

手机不要跑 0.5B / 1B / 6B 正式训练，只验证编译和最小链路。

生成随机 test_tokens.bin：

```bash
python3 - << 'PY'
import numpy as np
arr = np.random.randint(0, 100, size=10000, dtype=np.uint16)
arr.tofile("data/test_tokens.bin")
PY
```

用 config_smoke.txt 跑 2 步：

```bash
cd ~
export LD_LIBRARY_PATH=$TORCH_LIB:$LD_LIBRARY_PATH

./train_pretrain \
  --data /storage/emulated/0/My_500M_AI/MiniMT_CPP/data/test_tokens.bin \
  --config /storage/emulated/0/My_500M_AI/MiniMT_CPP/configs/config_smoke.txt \
  --vocab /storage/emulated/0/My_500M_AI/MiniMT_CPP/tokenizer/vocab.txt \
  --ckpt ~/smoke_1b.pt \
  --step-file ~/smoke_step.txt \
  --steps 2 \
  --grad-accum 1 \
  --save-every 1 \
  --threads 1
```

---

十、硬件与数据现实

0.5B

· 推理 / LoRA：16G～24G 卡即可
· 全参预训练：24G 可极限折腾，48G / 80G 更稳
· 单卡 4090 需要 SGD、小上下文、梯度累积、频繁存档、接受 OOM 重启

1B

· 推理 / LoRA：16G～24G 够用
· 全参预训练：24G 需要极限优化；48G / 80G 更稳
· 1B 从零训练实际数据量远大于 LCCC 的 100 多万字，通常需要几十 B token 级语料，具体取决于目标和数据质量

6B

· 推理：FP32 约 24GB，BF16 约 12GB；24G 单卡紧张，48G / 80G 更稳
· 全参预训练：BF16 + SGD momentum 静态约 36GB，加激活值需要 80G 单卡或多卡
· 当前代码还没有梯度检查点、DDP / FSDP / ZeRO
· 24G / 48G 单卡跑 6B 全参不现实
· 建议 80G 级单卡极限实验，或后续补多卡并行再正式训

手机

· Termux 只适合编译验证和 smoke 测试
· 共享存储不能直接执行二进制
· 不要用手机硬训全参数 0.5B / 1B / 6B

GitHub

· 不放大数据集、tokenizer 产物、tokens.bin、sft.bin、.pt 权重
· 单文件不要超过 25MB，大文件分片或外链
· App 不能直接建空文件夹，上传时在路径里写完整路径，例如 data/raw/lccc_sample.jsonl

---

十一、注意事项

1. 旧 473M ZSR-CPP 权重不能直接加载到新架构
      旧版是 LayerNorm + 普通 Attention；新版是 RMSNorm + RoPE + GQA + SwiGLU，形状和模块名不同。
2. 词表必须固定
      一旦生成 tokenizer/vocab.txt，预训练、SFT、推理都用同一个。
3. 结构变了就换新 checkpoint 名
      修改 n_embd / n_head / n_kv_head / n_layer / ff_dim / vocab_size / block_size 后不能加载旧 .pt。
4. <think> 只是训练格式
      真正推理能力取决于数据质量、模型规模和训练量；标签本身不等于真实深度推理。
5. Git 不追踪空文件夹
      首次本地运行前手动建 data/raw、ckpt、tokenizer、configs。
6. .gitignore 要生效
      防止把大权重、tokens.bin、sft.bin、原始语料误提交。
7. 贴吧语料注意隐私和版权
      只本地使用，清洗手机号、QQ、微信、链接、广告、刷屏；不要把原始贴吧数据提交 GitHub。
8. 当前 tokens.bin 使用 uint16
      vocab_size 不能超过 65535；要更大词表需把 uint16_t 改成 uint32_t。
9. 6B 当前只是配置和 BF16/SDPA 支持
      不代表单卡消费级设备能训；没有梯度检查点、DDP / FSDP / ZeRO，正式 6B 训练仍需工程升级。

---

十二、推荐 .gitignore

```gitignore
data/raw/*.jsonl
data/tokens.bin
data/sft.bin
data/test_tokens.bin
data/sft_think.jsonl
tokenizer/tokenizer.json
tokenizer/vocab.txt
tokenizer/merges.txt
ckpt/
*.pt
*.bin
*.log
__pycache__/
build/
```

---

十三、常用命令速查

```bash
# 建目录
mkdir -p data/raw ckpt tokenizer configs

# 训练 BPE
python3 prepare_data.py \
  --mode tokenizer \
  --inputs data/raw/*.jsonl \
  --vocab-size 32000 \
  --tokenizer-dir tokenizer

# 生成 tokens.bin
python3 prepare_data.py \
  --mode pretrain \
  --inputs data/raw/*.jsonl \
  --tokenizer-dir tokenizer \
  --out data/tokens.bin

# 生成 sft.bin
python3 prepare_data.py \
  --mode sft \
  --input data/sft_think.jsonl \
  --tokenizer-dir tokenizer \
  --block-size 512 \
  --out data/sft.bin

# 编译 CUDA
cmake -B build -DCMAKE_PREFIX_PATH=$LIBTORCH -DUSE_CUDA=ON
cmake --build build -j

# 预训练（启动后输入 y=0.5B / n=1B / b=6B）
./build/train_pretrain \
  --data data/tokens.bin \
  --vocab tokenizer/vocab.txt \
  --grad-accum 8 \
  --save-every 100

# 6B 预训练加 BF16
./build/train_pretrain \
  --data data/tokens.bin \
  --vocab tokenizer/vocab.txt \
  --grad-accum 8 \
  --save-every 100 \
  --bf16

# SFT
./build/train_sft \
  --data data/sft.bin \
  --config configs/config_1b.txt \
  --base ckpt/minimind_1b.pt \
  --out ckpt/minimind_1b_sft.pt \
  --steps 5000 \
  --grad-accum 4 \
  --lr 1e-4

# 推理
./build/infer \
  --config configs/config_1b.txt \
  --vocab tokenizer/vocab.txt \
  --merges tokenizer/merges.txt \
  --ckpt ckpt/minimind_1b_sft.pt \
  --max-new 512 \
  --temp 0.7 \
  --top-k 40 \
  --top-p 0.9
```

---

十四、路线图

☑ SDPA 训练路径
☑ BF16 支持
☐ FlashAttention 集成
☐ 梯度检查点
☐ 多卡 DDP / FSDP / ZeRO
☐ MoE 稀疏专家实验
☐ 更多人类风格 / 角色 / 思维链 SFT 数据
☐ 导出 GGUF / 端侧推理接入
☐ 安卓 JNI / APK 推理壳
☐ 与文件管理器 / 代码编辑器整合的本地 AI 工具

---

十五、说明与致谢

· PyTorch / LibTorch
· HuggingFace Tokenizers
· 致 开源社区 MiniMind、llama.cpp 等小模型与端侧推理项目
· 致 所有在手机上硬跑大模型、被 Termux OOM 和安卓杀后台折磨过的极客

---

License

本项目采用 GPL-3.0（GNU General Public License v3.0） 开源协议。

任何人可以自由使用、修改、分发本项目及其衍生作品，但衍生作品必须以相同协议开源，并保留原版权与协议声明。

详见仓库根目录的 LICENSE 文件。

