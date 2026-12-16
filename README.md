# MiniMT_CPP

一个用 **C++ + LibTorch** 从底层手写的现代小型大语言模型项目。

目标不是做一个“作为 AI 助手，我很乐意为您服务”的客服机器人，而是探索：

- 用纯 C++ 实现现代 Transformer（RoPE / GQA / RMSNorm / SwiGLU / KV Cache）
- 从 BPE 分词、二进制 token 流、预训练、SFT 到推理的完整链路
- 支持终端交互选择训练 **0.5B** 或 **1B** 模型
- 为后续人类风格、角色风格、思维链 `<think>` 数据微调提供基础
- 既能在手机 Termux 上编译和冒烟测试，也能迁移到 Linux / WSL2 / GPU 服务器训练

> 说明：模型最终效果取决于数据规模、算力和训练时长。0.5B/1B 更适合作为个人/小团队的现代 LLM 手写工程实验与风格模型，不等同于大型通用推理模型。

---

## ✨ 特性

- **现代 Transformer 组件**
  - RMSNorm
  - RoPE 旋转位置编码
  - GQA 分组查询注意力
  - SwiGLU 前馈网络
  - 因果掩码 Attention
  - KV Cache 推理
- **纯 C++ 训练/推理骨架**
  - LibTorch C++ API
  - 手动反向传播训练循环
  - 梯度累积
  - 梯度裁剪
  - 余弦学习率 + warmup
  - 手动保存 / 断点续训
- **数据链路**
  - Python 离线训练 ByteLevel BPE tokenizer
  - 语料转 `uint16` 二进制 `tokens.bin`
  - `mmap` 流式读取，避免一次性加载大文件
  - SFT 数据转定长 `sft.bin`
  - `<think>...</think>` 格式与 prompt loss mask
- **交互式模型规模选择**
  - `y`：训练 0.5B
  - `n`：训练 1B
- **跨端思路**
  - Termux：编译验证 + 极小配置冒烟测试
  - Linux / WSL2 + CUDA LibTorch：真正训练
  - 单卡 24G 可用 SGD + 小上下文极限折腾；80G 更稳

---

## 📁 目录结构

```text
MiniMT_CPP/
├── prepare_data.py          # BPE 词表训练、tokens.bin / sft.bin 生成
├── config.h                 # 模型配置读写
├── tokenizer.h              # ByteLevel BPE C++ 实现
├── dataset.h                # mmap token 数据集 + masked cross entropy
├── model.h                  # MiniMind/Modern Transformer 模型
├── train_pretrain.cpp       # 预训练（交互选择 0.5B / 1B）
├── train_sft.cpp            # SFT / 思维链微调
├── infer.cpp                # KV Cache 推理
├── CMakeLists.txt
├── configs/
│   ├── config_0.5b.txt
│   ├── config_1b.txt
│   └── config_smoke.txt
├── data/
│   ├── raw/                 # 原始 jsonl / txt 语料
│   ├── tokens.bin           # 预训练 token 流
│   ├── sft.bin              # SFT 二进制数据
│   └── sft_think.jsonl      # SFT 原始 jsonl
├── tokenizer/
│   ├── tokenizer.json
│   ├── vocab.txt
│   └── merges.txt
└── ckpt/
    ├── minimind_0.5b.pt
    ├── minimind_1b.pt
    ├── minimind_1b_sft.pt
    ├── pretrain_step_0.5b.txt
    ├── pretrain_step_1b.txt
    └── sft_step.txt