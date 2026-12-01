"""按需下载小份语料，先划分文档，再分词和拼接定长训练序列。"""

import argparse
import hashlib
import json
import random
import ssl
from pathlib import Path
from urllib.request import urlopen

import certifi
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
TOKENIZER_SOURCE = "https://modelscope.cn/models/Qwen/Qwen3-0.6B-Base/resolve/master/"
DATA_SOURCE = "https://modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/pretrain_t2t_mini.jsonl"


def open_url(url):
    return urlopen(url, timeout=30, context=ssl.create_default_context(cafile=certifi.where()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=128)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--output", type=Path, default=ROOT / "Data" / "processed")
    args = parser.parse_args()
    if args.documents < 10 or not 2 <= args.sequence_length <= 1024:
        parser.error("Require at least 10 documents and sequence length in [2, 1024].")
    tokenizer_dir = ROOT / "artifacts" / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        destination = tokenizer_dir / name
        if not destination.exists():
            with open_url(TOKENIZER_SOURCE + name) as response:
                content = response.read()
            json.loads(content)
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(content)
            temporary.replace(destination)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    assert tokenizer.eos_token_id == tokenizer.pad_token_id == 151643
    assert max(tokenizer.get_vocab().values()) < 151936
    example = "今天不加班\n  yyds 😂\nRTX 4060"
    assert tokenizer.decode(tokenizer.encode(example, add_special_tokens=False), clean_up_tokenization_spaces=False) == example

    raw = ROOT / "Data" / "raw" / f"minimind_{args.documents}.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        # 流式读取前 N 条后关闭连接，避免下载整个数据集。
        with open_url(DATA_SOURCE) as response:
            lines = []
            for _ in range(args.documents):
                line = response.readline(2_000_000)
                if not line:
                    break
                json.loads(line)
                lines.append(line)
        raw.write_bytes(b"".join(lines))

    documents = []
    seen = set()
    for line in raw.read_text(encoding="utf-8").splitlines():
        text = json.loads(line)["text"].replace("\r\n", "\n").strip()
        if text and text not in seen:
            documents.append(text)
            seen.add(text)
    if len(documents) < 10:
        raise ValueError("Too few unique documents after cleaning.")
    random.Random(42).shuffle(documents)
    boundary = max(1, len(documents) // 10)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"source": DATA_SOURCE, "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                "tokenizer_source": TOKENIZER_SOURCE, "tokenizer_sha256": {},
                "sequence_length": args.sequence_length, "seed": 42, "splits": {}}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        manifest["tokenizer_sha256"][name] = hashlib.sha256((tokenizer_dir / name).read_bytes()).hexdigest()
    for split, texts in (("train", documents[boundary:]), ("validation", documents[:boundary])):
        tokens = []
        for text in texts:
            tokens.extend(tokenizer.encode(text, add_special_tokens=False))
            tokens.append(tokenizer.eos_token_id)
        # 本阶段用拼接定长序列，无填充；尾部不足一段的 token 单独计数。
        blocks = len(tokens) // args.sequence_length
        if blocks == 0:
            raise ValueError(f"Not enough tokens for {split}.")
        tensor = torch.tensor(tokens[:blocks * args.sequence_length], dtype=torch.long).view(blocks, args.sequence_length)
        torch.save(tensor, output / f"{split}.pt")
        manifest["splits"][split] = {"documents": len(texts), "blocks": blocks,
                                    "tokens": tensor.numel(), "dropped_tokens": len(tokens) % args.sequence_length}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["splits"], ensure_ascii=False), flush=True)
    print("Tokenizer round-trip passed.", flush=True)


if __name__ == "__main__":
    main()
