from app.attention import attention
from app.config import ModelConfig
from app.ops import Matrix, add_rows, layer_norm
from app.tensors import Tensor


def block(
    rows: Matrix, tensors: dict[str, Tensor], config: ModelConfig, layer: int
) -> Matrix:
    prefix = f"h.{layer}"
    normalized = layer_norm(
        rows, tensors[f"{prefix}.ln_1.weight"], tensors[f"{prefix}.ln_1.bias"]
    )
    return add_rows(rows, attention(normalized, tensors, config, layer))
