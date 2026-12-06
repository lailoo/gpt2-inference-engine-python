from app.tensors import Tensor


def embed(
    tensors: dict[str, Tensor], ids: list[int], start_position: int = 0
) -> list[list[float]]:
    tokens = tensors["wte.weight"]
    positions = tensors["wpe.weight"]
    rows = []
    for position, token in enumerate(ids, start=start_position):
        if type(token) is not int:
            raise ValueError("Token IDs must be integers")
        rows.append([
            token_value + position_value
            for token_value, position_value in zip(
                tokens.row(token), positions.row(position), strict=True
            )
        ])
    return rows
