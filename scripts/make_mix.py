#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path


def load_small(path):
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                lines.append(line)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tieba", default="data/raw/tieba.jsonl")
    ap.add_argument("--luxun", default="data/raw/luxun.jsonl")
    ap.add_argument("--out", default="data/raw/mix.jsonl")
    ap.add_argument("--tieba-per-luxun", type=int, default=4)
    ap.add_argument("--max-tieba-lines", type=int, default=500000)
    args = ap.parse_args()

    if args.tieba_per_luxun <= 0:
        raise ValueError("--tieba-per-luxun 必须大于 0")

    luxun = load_small(args.luxun) if Path(args.luxun).exists() else []
    if not luxun:
        print("[warn] luxun 文件为空或不存在，将只输出贴吧")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_tieba = 0
    n_luxun = 0
    li = 0

    with open(args.tieba, "r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            fout.write(line + "\n")
            n_tieba += 1

            if luxun and n_tieba % args.tieba_per_luxun == 0:
                fout.write(luxun[li % len(luxun)] + "\n")
                li += 1
                n_luxun += 1

            if n_tieba >= args.max_tieba_lines:
                break

    print(f"[ok] tieba={n_tieba}, luxun={n_luxun}, out={out_path}")


if __name__ == "__main__":
    main()