"""单卡预训练入口：梯度累积、验证、日志与可恢复检查点。"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from model import DEFAULT_CONFIG, build_model

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4, help="Target total optimizer steps, including resumed steps")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "smoke")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Data" / "processed")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--decay-steps", type=int, default=0, help="Fixed schedule horizon; 0 uses constant LR")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=0, help="Evaluate before training and every N steps; 0 evaluates only at the end")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.accumulation) < 1 or args.lr <= 0:
        parser.error("Steps, batch size, accumulation and learning rate must be positive.")
    if args.save_every < 1 or args.eval_every < 0 or args.warmup_steps < 0 or args.decay_steps < 0:
        parser.error("Invalid checkpoint or schedule interval.")
    if args.decay_steps and not args.warmup_steps < args.decay_steps:
        parser.error("Warmup must be shorter than decay horizon.")
    if args.warmup_steps and not args.decay_steps:
        parser.error("Warmup requires --decay-steps.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA with BF16 support is required.")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output / "checkpoint.pt"
    if checkpoint_path.exists() and args.resume is None:
        raise SystemExit("Output already contains a checkpoint. Use --resume or a new --output.")

    torch.manual_seed(42)
    data_dir = args.data_dir
    training = torch.load(data_dir / "train.pt", weights_only=True)
    validation = torch.load(data_dir / "validation.pt", weights_only=True)
    config = json.loads(DEFAULT_CONFIG.read_text())
    for tensor in (training, validation):
        if tensor.ndim != 2 or not 2 <= tensor.shape[1] <= config["max_position_embeddings"]:
            raise ValueError("Invalid sequence dimensions.")
        if tensor.min() < 0 or tensor.max() >= config["vocab_size"]:
            raise ValueError("Token ID outside the model vocabulary.")

    # 校验数据和配置，防止断点续训时悄悄换了语料、词表或批大小。
    identity = {"config": config, "batch_size": args.batch_size, "accumulation": args.accumulation,
                "lr": args.lr, "files": {}}
    if args.decay_steps:
        identity["schedule"] = {"warmup": args.warmup_steps, "decay": args.decay_steps, "minimum_ratio": 0.1}
    for name in ("train.pt", "validation.pt", "manifest.json"):
        identity["files"][name] = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
    generator = torch.Generator().manual_seed(42)
    # 文档已在预处理阶段固定打乱。顺序读取让断点的数据位置直观可恢复。
    loader = DataLoader(TensorDataset(training), batch_size=args.batch_size, shuffle=False,
                        generator=generator, num_workers=0)
    model = build_model().cuda()
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    step, consumed = 0, 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint configuration/data do not match this run.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, consumed = state["step"], state["consumed"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        print(f"Resumed optimizer step {step}, next batch offset {consumed % len(loader)}", flush=True)

    def save_checkpoint():
        # 保存发生在完整更新后；临时文件写完再替换，保留上一次完整检查点。
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "identity": identity,
                 "step": step, "consumed": consumed, "cpu_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state()}
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)
        print(f"Saved step {step}: {checkpoint_path}", flush=True)

    def evaluate():
        model.eval()
        total_loss, total_targets = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for (batch,) in DataLoader(TensorDataset(validation), batch_size=args.batch_size, generator=generator):
                ids = batch.cuda()
                count = ids.shape[0] * (ids.shape[1] - 1)
                total_loss += model(input_ids=ids, labels=ids).loss.item() * count
                total_targets += count
        result = {"step": step, "loss": total_loss / total_targets}
        (args.output / "validation.json").write_text(json.dumps(result), encoding="utf-8")
        with (args.output / "validation_history.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(result) + "\n")
        print(f"Validation step {step}: {result['loss']:.4f}", flush=True)
        model.train()

    iterator = iter(loader)
    for _ in range(consumed % len(loader)):
        next(iterator)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    run_started = time.perf_counter()
    initial_step = step
    if args.eval_every:
        evaluate()
    while step < args.steps:
        # 从恢复后的全局 step 计算学习率，续训时保持同一调度。
        ratio = 1.0
        if args.decay_steps:
            if step < args.warmup_steps:
                ratio = (step + 1) / args.warmup_steps
            else:
                progress = min(1.0, (step - args.warmup_steps) / max(1, args.decay_steps - args.warmup_steps - 1))
                ratio = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = args.lr * ratio
        torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, targets = 0.0, 0
        # 累积按有效预测位置数归一化，兼容每轮最后一个不足批大小的 batch。
        batches = []
        for _ in range(args.accumulation):
            try:
                (batch,) = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                (batch,) = next(iterator)
            batches.append(batch)
            targets += batch.shape[0] * (batch.shape[1] - 1)
        for batch in batches:
            ids = batch.cuda()
            count = ids.shape[0] * (ids.shape[1] - 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            (loss * count / targets).backward()
            loss_sum += loss.item() * count
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        consumed += args.accumulation
        torch.cuda.synchronize()
        entry = {"step": step, "train_loss": loss_sum / targets, "lr": args.lr * ratio,
                 "target_tokens_per_second": targets / (time.perf_counter() - started),
                 "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}
        with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")
        print(json.dumps(entry), flush=True)
        if step % args.save_every == 0:
            save_checkpoint()
        if args.eval_every and step % args.eval_every == 0:
            evaluate()

    if not args.eval_every or step % args.eval_every:
        evaluate()
    if step % args.save_every:
        save_checkpoint()
    (args.output / "timing.json").write_text(json.dumps({"initial_step": initial_step, "final_step": step,
        "seconds_including_evaluation_and_saving": time.perf_counter() - run_started}), encoding="utf-8")


if __name__ == "__main__":
    main()
