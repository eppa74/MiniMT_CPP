# MiniMT_CPP
[README_EN.md](./README_EN.md)
> 📖 **完整全流程命令请看：[命令集.md](./命令集.md)**
>
> 包含电脑端 / 服务器端、手机端 Termux、Python 生成 tokenizer / tokens.bin / sft.bin、预训练、SFT、推理、断点续训和全部文件清单。
一个用 **C++ + LibTorch** 从底层手写的现代小型大语言模型项目。

它不是“作为 AI 助手，我很乐意为您服务”的套壳聊天机器人，而是尽量把一个小型 LLM 的关键链路完整走通：

- 现代 Transformer：RMSNorm / RoPE / GQA / SwiGLU / KV Cache
- ByteLevel BPE 分词与固定词表
- 二进制 token 流 `tokens.bin`
- 预训练 / SFT 思维链微调 / 推理分离
- 终端交互选择训练 **0.5B** 或 **1B**
- Termux 手机端编译验证 + 极小配置冒烟测试
- Linux / WSL2 + CUDA 服务器正式训练
- 为后续人类风格、角色风格、`<think>` 思维链数据微调提供骨架

> 本仓库**不包含**data/raw/*.jsonl          原始训练语料
data/sft_think.jsonl      SFT 思维链原始数据
data/tokens.bin           由 prepare_data.py 生成
data/sft.bin              由 prepare_data.py 生成
data/test_tokens.bin      手机冒烟测试随机 token
tokenizer/tokenizer.json  由 prepare_data.py 生成
tokenizer/vocab.txt       由 prepare_data.py 生成
tokenizer/merges.txt      由 prepare_data.py 生成
ckpt/*.pt                 训练生成的权重
ckpt/*step*.txt           断点续训步数文件`。  
> 这些文件体积大，应由使用者在本地准备或生成。GitHub 仓库只保留代码、配置、脚本和文档。

---

## 一、仓库结构

```text
MiniMT_CPP/
├── README.md
├── .gitignore
├── CMakeLists.txt
├── config.h
├── tokenizer.h
├── dataset.h
├── model.h
├── prepare_data.py
├── train_pretrain.cpp
├── train_sft.cpp
├── infer.cpp
├── configs/
│   ├── config_0.5b.txt
│   ├── config_1b.txt
│   └── config_smoke.txt
└── commands_1b_server.txt