"""加载本地训练检查点，验证文本生成链路。"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from training_utils import sha256,write_json

ROOT = Path(__file__).resolve().parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs" / "smoke" / "checkpoint.pt")
    parser.add_argument("--prompt", default="今天下班以后")
    parser.add_argument('--prompts-file',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--max-new-tokens',type=int,default=32)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Qwen3ForCausalLM(Qwen3Config(**state["identity"]["config"]))
    model.load_state_dict(state["model"])
    del state
    model.cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "artifacts" / "tokenizer", local_files_only=True)
    prompts=json.loads(args.prompts_file.read_text(encoding='utf-8')) if args.prompts_file else [args.prompt]
    results=[]
    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt").to("cuda")
        if args.max_new_tokens<1 or not 1 <= encoded.input_ids.shape[1] <= model.config.max_position_embeddings-args.max_new_tokens:
            raise ValueError('Prompt must leave room for requested continuation')
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            result = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
        text=tokenizer.decode(result[0],skip_special_tokens=True)
        results.append({'prompt':prompt,'text':text,'new_tokens':result.shape[1]-encoded.input_ids.shape[1]})
        print(text,flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(args.output,{'checkpoint_sha256':sha256(args.checkpoint),
            'prompts_sha256':sha256(args.prompts_file) if args.prompts_file else None,
            'max_new_tokens':args.max_new_tokens,'do_sample':False,'results':results})


if __name__ == "__main__":
    main()
