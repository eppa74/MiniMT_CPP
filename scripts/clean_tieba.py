#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import html
import json
import re
from pathlib import Path

URL_RE = re.compile(r'https?://\S+|www\.\S+')
HTML_TAG_RE = re.compile(r'<[^>]+>')
REPLY_RE = re.compile(r'^回复\s*@[^:：]+[:：]\s*')
AT_RE = re.compile(r'@[^\s:：，。！？]{1,24}')
FLOOR_RE = re.compile(r'^\s*\d+\s*楼\s*')
TIME_RE = re.compile(r'^\s*\d{4}[-/年]\d{1,2}[-/月]\d{1,2}.*')
PHONE_RE = re.compile(r'1[3-9]\d{9}')
QQ_RE = re.compile(r'(?<!\d)[1-9]\d{4,10}(?!\d)')
WX_RE = re.compile(r'(微信|vx|VX|v信|加我|薇信)[:：]?\s*[A-Za-z0-9_-]{5,}')
AD_RE = re.compile(r'(加微信|加vx|代练|兼职|刷单|福利群|二维码|扫码|低价出|买鞋|莆田|楼主好人|回复可见)')
CJK_RE = re.compile(r'[\u4e00-\u9fff]')
PUNCT_RE = re.compile(r'[\s，。！？；：、“”‘’（）《》…—·,.!?;:\'"()\[\]<>~`@#$%^&*_+=\\/|]+')


def read_lines(path):
    p = Path(path)
    with p.open("r", encoding="utf-8", errors="replace") as f:
        if p.suffix.lower() in (".jsonl", ".json"):
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        t = obj.get("text") or obj.get("content") or obj.get("comment") or ""
                        if t:
                            yield str(t)
                    elif isinstance(obj, str):
                        yield obj
                except Exception:
                    yield line
        else:
            for line in f:
                yield line.rstrip("\n")


def clean_line(s):
    s = html.unescape(s)
    s = HTML_TAG_RE.sub("", s)
    s = REPLY_RE.sub("", s.strip())
    s = FLOOR_RE.sub("", s)
    s = TIME_RE.sub("", s).strip()
    s = URL_RE.sub("", s)
    s = AT_RE.sub("", s)
    s = WX_RE.sub("", s)
    s = PHONE_RE.sub("", s)
    s = QQ_RE.sub("", s)
    s = s.replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r'\s+', " ", s).strip()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", default="data/raw/tieba.jsonl")
    ap.add_argument("--min-len", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--cjk-min", type=float, default=0.25)
    ap.add_argument("--max-lines", type=int, default=500000)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    kept = 0
    skipped = 0

    with out_path.open("w", encoding="utf-8") as out:
        for inp in args.inputs:
            for raw in read_lines(inp):
                s = clean_line(raw)
                if len(s) < args.min_len or len(s) > args.max_len:
                    skipped += 1
                    continue
                if AD_RE.search(s):
                    skipped += 1
                    continue
                if not CJK_RE.search(s):
                    skipped += 1
                    continue
                cjk = len(CJK_RE.findall(s))
                if cjk / max(1, len(s)) < args.cjk_min:
                    skipped += 1
                    continue

                key = PUNCT_RE.sub("", s)
                if len(key) < 2 or key in seen:
                    skipped += 1
                    continue
                seen.add(key)

                out.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
                kept += 1
                if kept >= args.max_lines:
                    break
            if kept >= args.max_lines:
                break

    print(f"[ok] kept={kept}, skipped={skipped}, out={out_path}")


if __name__ == "__main__":
    main()