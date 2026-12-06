from dataclasses import dataclass
from math import sumprod

from app.attention import HeadCache
from app.block import block
from app.config import ModelConfig
from app.embedding import embed
from app.ops import Matrix, layer_norm
from app.tensors import Tensor


@dataclass(slots=True)
class GPT2:
    tensors: dict[str, Tensor]
    config: ModelConfig

    def new_cache(self) -> list[list[HeadCache]]:
        return [
            [HeadCache() for _ in range(self.config.n_head)]
            for _ in range(self.config.n_layer)
        ]

    def forward(
        self,
        ids: list[int],
        *,
        start_position: int = 0,
        cache: list[list[HeadCache]] | None = None,
    ) -> Matrix:
        rows = embed(self.tensors, ids, start_position)
        for layer in range(self.config.n_layer):
            layer_cache = cache[layer] if cache is not None else None
            rows = block(rows, self.tensors, self.config, layer, layer_cache)
        return rows

    def project(self, hidden: list[float]) -> list[float]:
        normalized = layer_norm(
            [hidden], self.tensors["ln_f.weight"], self.tensors["ln_f.bias"]
        )[0]
        embedding = self.tensors["wte.weight"]
        return [
            sumprod(normalized, embedding.row(token))
            for token in range(self.config.vocab_size)
        ]

    def logits(self, ids: list[int]) -> list[float]:
        if not ids:
            raise ValueError("Logits require at least one token")
        return self.project(self.forward(ids)[-1])
