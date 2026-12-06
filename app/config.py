from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelConfig:
    n_embd: int
    n_head: int
    n_layer: int
    n_positions: int
    vocab_size: int

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        config = cls(
            n_embd=data["n_embd"],
            n_head=data["n_head"],
            n_layer=data["n_layer"],
            n_positions=data["n_positions"],
            vocab_size=data["vocab_size"],
        )
        if any(
            type(value) is not int or value <= 0
            for value in (
                config.n_embd, config.n_head, config.n_layer,
                config.n_positions, config.vocab_size,
            )
        ):
            raise ValueError("Model sizes must be positive integers")
        if config.n_embd % config.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        return config
