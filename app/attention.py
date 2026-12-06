from dataclasses import dataclass, field
from math import sqrt, sumprod

from app.config import ModelConfig
from app.ops import Matrix, linear, softmax
from app.tensors import Tensor


@dataclass(slots=True)
class HeadCache:
    keys: Matrix = field(default_factory=list)
    values: Matrix = field(default_factory=list)


def attend(
    queries: Matrix, keys: Matrix, values: Matrix, width: int, past: int = 0
) -> Matrix:
    scale = 1.0 / sqrt(width)
    mixed = []
    for position, query in enumerate(queries, start=past + 1):
        scores = [sumprod(query, key) * scale for key in keys[:position]]
        probabilities = softmax(scores)
        mixed.append([
            sumprod(probabilities, column) for column in zip(*values[:position])
        ])
    return mixed


def attention(
    rows: Matrix,
    tensors: dict[str, Tensor],
    config: ModelConfig,
    layer: int,
    cache: list[HeadCache] | None = None,
) -> Matrix:
    if not 0 <= layer < config.n_layer:
        raise ValueError(f"Layer index out of range: {layer}")
    width = config.n_embd
    head_width = width // config.n_head
    prefix = f"h.{layer}.attn"
    projected = linear(
        rows, tensors[f"{prefix}.c_attn.weight"], tensors[f"{prefix}.c_attn.bias"]
    )
    mixed = [[] for _ in rows]
    for head in range(config.n_head):
        start = head * head_width
        end = start + head_width
        queries = [row[start:end] for row in projected]
        keys = [row[width + start:width + end] for row in projected]
        values = [row[2 * width + start:2 * width + end] for row in projected]

        past = 0
        if cache is not None:
            cached_head = cache[head]
            past = len(cached_head.keys)
            cached_head.keys.extend(keys)
            cached_head.values.extend(values)
            keys = cached_head.keys
            values = cached_head.values
        head_rows = attend(queries, keys, values, head_width, past)
        for output, head_row in zip(mixed, head_rows, strict=True):
            output.extend(head_row)
    return linear(
        mixed, tensors[f"{prefix}.c_proj.weight"], tensors[f"{prefix}.c_proj.bias"]
    )
