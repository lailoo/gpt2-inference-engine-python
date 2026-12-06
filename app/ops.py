from math import exp, fsum, sumprod

from app.tensors import Tensor

Matrix = list[list[float]]


def linear(rows: Matrix, weight: Tensor, bias: Tensor) -> Matrix:
    columns_and_biases = list(zip(weight.columns(), bias.values, strict=True))
    return [
        [sumprod(row, column) + offset for column, offset in columns_and_biases]
        for row in rows
    ]


def softmax(scores: list[float]) -> list[float]:
    maximum = max(scores)
    weights = [exp(score - maximum) for score in scores]
    total = fsum(weights)
    return [value / total for value in weights]
