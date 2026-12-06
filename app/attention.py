from math import sqrt, sumprod

from app.config import ModelConfig
from app.ops import Matrix, linear, softmax
from app.tensors import Tensor


def attend(queries: Matrix, keys: Matrix, values: Matrix, width: int) -> Matrix:
    scale = 1.0 / sqrt(width)
    mixed = []
    for position, query in enumerate(queries, start=1):
        scores = [sumprod(query, key) * scale for key in keys[:position]]
        probabilities = softmax(scores)
        mixed.append([
            sumprod(probabilities, column) for column in zip(*values[:position])
        ])
    return mixed


def attention(
    rows: Matrix, tensors: dict[str, Tensor], config: ModelConfig, layer: int
) -> Matrix:
    if config.n_head != 1:
        raise ValueError("This version of attention expects one head")
    if not 0 <= layer < config.n_layer:
        raise ValueError(f"Layer index out of range: {layer}")
    width = config.n_embd
    prefix = f"h.{layer}.attn"
    projected = linear(
        rows, tensors[f"{prefix}.c_attn.weight"], tensors[f"{prefix}.c_attn.bias"]
    )
    queries = [row[:width] for row in projected]
    keys = [row[width:2 * width] for row in projected]
    values = [row[2 * width:] for row in projected]
    mixed = attend(queries, keys, values, width)
    return linear(
        mixed, tensors[f"{prefix}.c_proj.weight"], tensors[f"{prefix}.c_proj.bias"]
    )
