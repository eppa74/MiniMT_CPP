#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

SPECIAL_TOKENS = [
    "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
    "<|user|>", "<|assistant|>",
    "<think>", "</think>", "<|end|>"
]

MAX_VOCAB = 65535


def read_text_line(line: str) -> str:
    line = line.strip()
    if not line:
        return ""
    if line.startswith("{"):
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                if "text" in obj:
                    return str(obj["text"])
                if "content" in obj:
                    return str(obj["content"])
        except Exception:
            return line
    return line


def ensure_parent(path: str):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def train_tokenizer(inputs, vocab_size, out_dir):
    if vocab_size > MAX_VOCAB:
        raise ValueError(f"vocab_size={vocab_size} > {MAX_VOCAB}，uint16 tokens.bin 装不下")

    os.makedirs(out_dir, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True
    )

    tok.train(inputs, trainer)
    tok.save(os.path.join(out_dir, "tokenizer.json"))

    vocab = tok.get_vocab(with_added_tokens=True)
    if len(vocab) > MAX_VOCAB:
        raise ValueError(f"实际词表 {len(vocab)} > {MAX_VOCAB}，uint16 tokens.bin 装不下")

    id_to_tok = [None] * len(vocab)
    for t, i in vocab.items():
        id_to_tok[i] = t

    with open(os.path.join(out_dir, "vocab.txt"), "w", encoding="utf-8") as f:
        for t in id_to_tok:
            f.write((t if t is not None else "<|unk|>") + "\n")

    with open(os.path.join(out_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
        tj = json.load(f)

    merges = tj.get("model", {}).get("merges", [])

    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for m in merges:
            if isinstance(m, str):
                f.write(m + "\n")
            elif isinstance(m, (list, tuple)) and len(m) >= 2:
                f.write(f"{m[0]} {m[1]}\n")

    return tok


def load_tokenizer(path):
    return Tokenizer.from_file(os.path.join(path, "tokenizer.json"))


def build_pretrain_bin(tok, inputs, out_path, add_eos=True):
    eos_id = tok.token_to_id("<|eos|>")
    tmp = out_path + ".tmp"
    ensure_parent(tmp)

    n = 0
    max_id = 0

    with open(tmp, "wb") as f:
        for p in inputs:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    t = read_text_line(line)
                    if not t:
                        continue

                    ids = tok.encode(t, add_special_tokens=False).ids
                    if not ids:
                        continue

                    if max(ids) > MAX_VOCAB:
                        raise ValueError("token id 超过 uint16 上限")

                    max_id = max(max_id, max(ids))
                    np.asarray(ids, dtype=np.uint16).tofile(f)

                    if add_eos:
                        np.asarray([eos_id], dtype=np.uint16).tofile(f)

                    n += len(ids) + (1 if add_eos else 0)

    os.replace(tmp, out_path)
    print(f"[ok] pretrain tokens: {n}, max_id={max_id} -> {out_path}")


def build_sft_bin(tok, input_path, out_path, block_size):
    if block_size <= 0:
        raise ValueError("block_size 必须大于 0")

    pad_id = tok.token_to_id("<|pad|>")
    ensure_parent(out_path)

    total_written = 0

    with open(out_path, "wb") as out:
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                if "prompt" in obj or "instruction" in obj:
                    prompt = obj.get("prompt", obj.get("instruction", ""))
                    thinking = obj.get("thinking", "")
                    answer = obj.get("answer", obj.get("output", ""))

                    prefix = f"<|user|>{prompt}<|assistant|>"
                    target = f"<think>{thinking}</think>{answer}<|end|>"

                    p_ids = tok.encode(prefix, add_special_tokens=False).ids
                    t_ids = tok.encode(target, add_special_tokens=False).ids

                    seq = p_ids + t_ids
                    prefix_len = len(p_ids)

                elif "text" in obj:
                    seq = tok.encode(obj["text"], add_special_tokens=False).ids
                    prefix_len = 0
                else:
                    continue

                seq = seq[:block_size + 1]
                if not seq:
                    continue

                if max(seq) > MAX_VOCAB:
                    raise ValueError("token id 超过 uint16 上限")

                x = [pad_id] * block_size
                y = [-100] * block_size

                L = len(seq)
                valid = 0

                for i in range(block_size):
                    if i < L - 1:
                        x[i] = seq[i]
                        if i >= max(0, prefix_len - 1):
                            y[i] = seq[i + 1]
                            valid += 1
                    else:
                        x[i] = pad_id
                        y[i] = -100

                if valid == 0:
                    continue

                np.asarray(x, dtype=np.uint16).tofile(out)
                np.asarray(y, dtype=np.int32).tofile(out)
                total_written += 1

    print(f"[ok] sft records: {total_written}, block_size={block_size} -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tokenizer", "pretrain", "sft"], required=True)
    ap.add_argument("--inputs", nargs="*", default=[])
    ap.add_argument("--input", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--tokenizer-dir", default="tokenizer")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--block-size", type=int, default=512)
    args = ap.parse_args()

    if args.mode == "tokenizer":
        assert args.inputs, "需要 --inputs"
        train_tokenizer(args.inputs, args.vocab_size, args.tokenizer_dir)
        print("[ok] tokenizer saved")

    elif args.mode == "pretrain":
        tok = load_tokenizer(args.tokenizer_dir)
        build_pretrain_bin(tok, args.inputs, args.out or "data/tokens.bin")

    elif args.mode == "sft":
        tok = load_tokenizer(args.tokenizer_dir)
        build_sft_bin(
            tok,
            args.input,
            args.out or "data/sft.bin",
            args.block_size
        )


if __name__ == "__main__":
    main()