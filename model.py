"""按照项目配置，创建随机初始化的 SenryuNeta 模型。"""

import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "model.json"


def build_model(config_path: str | Path = DEFAULT_CONFIG) -> Qwen3ForCausalLM:
    """读取架构参数并初始化权重，返回 CPU 上的 FP32 模型。"""
    settings = json.loads(Path(config_path).read_text(encoding="utf-8"))
    config = Qwen3Config(**settings)

    # 构造函数根据配置创建层并初始化权重，所有参数都参与后续训练。
    # Qwen3 的前馈层内部实现 SwiGLU，hidden_act="silu" 指定门控分支的激活。
    return Qwen3ForCausalLM(config)


def main():
    # 固定初始化种子，便于在相同环境下复现实验起点。
    torch.manual_seed(42)
    model = build_model()
    embedding = model.get_input_embeddings().weight
    output = model.get_output_embeddings().weight

    # parameters() 对共享 Parameter 去重，因此不会重复计算输入/输出权重。
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model: {type(model).__name__}")
    print(f"Layers: {model.config.num_hidden_layers}")
    print(f"Total parameters: {total:,}")
    print(f"Shared embedding parameters: {embedding.numel():,}")
    print(f"Transformer parameters: {total - embedding.numel():,}")
    print(f"Input/output weights shared: {embedding is output}")


if __name__ == "__main__":
    main()
