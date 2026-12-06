from app.attention import HeadCache, attention
from app.config import ModelConfig
from app.ops import Matrix, add_rows, gelu, layer_norm, linear
from app.tensors import Tensor


def block(
    rows: Matrix,
    tensors: dict[str, Tensor],
    config: ModelConfig,
    layer: int,
    cache: list[HeadCache] | None = None,
) -> Matrix:
    prefix = f"h.{layer}"
    normalized = layer_norm(
        rows, tensors[f"{prefix}.ln_1.weight"], tensors[f"{prefix}.ln_1.bias"]
    )
    residual = add_rows(rows, attention(normalized, tensors, config, layer, cache))
    normalized = layer_norm(
        residual, tensors[f"{prefix}.ln_2.weight"], tensors[f"{prefix}.ln_2.bias"]
    )
    expanded = linear(
        normalized, tensors[f"{prefix}.mlp.c_fc.weight"], tensors[f"{prefix}.mlp.c_fc.bias"]
    )
    activated = [[gelu(value) for value in row] for row in expanded]
    projected = linear(
        activated, tensors[f"{prefix}.mlp.c_proj.weight"], tensors[f"{prefix}.mlp.c_proj.bias"]
    )
    return add_rows(residual, projected)
