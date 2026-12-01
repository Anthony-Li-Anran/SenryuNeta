"""加载本地训练检查点，验证文本生成链路。"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "smoke" / "checkpoint.pt")
    parser.add_argument("--prompt", default="今天下班以后")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Qwen3ForCausalLM(Qwen3Config(**state["identity"]["config"]))
    model.load_state_dict(state["model"])
    del state
    model.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "artifacts" / "tokenizer", local_files_only=True)
    encoded = tokenizer(args.prompt, return_tensors="pt").to("cuda")
    if not 1 <= encoded.input_ids.shape[1] <= model.config.max_position_embeddings - 32:
        raise ValueError("Prompt must leave space for 32 generated tokens.")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = model.generate(**encoded, max_new_tokens=32, do_sample=False, use_cache=True)
    print(tokenizer.decode(result[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
