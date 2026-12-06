from math import exp, fsum, pi, sqrt, sumprod, tanh

from app.tensors import Tensor

Matrix = list[list[float]]
GELU_SCALE = sqrt(2.0 / pi)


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


def layer_norm(rows: Matrix, weight: Tensor, bias: Tensor) -> Matrix:
    normalized = []
    for row in rows:
        mean = fsum(row) / len(row)
        centered = [value - mean for value in row]
        variance = sumprod(centered, centered) / len(row)
        standard_deviation = sqrt(variance + 1e-5)
        normalized.append([
            (value / standard_deviation) * scale + offset
            for value, scale, offset in zip(centered, weight.values, bias.values, strict=True)
        ])
    return normalized


def add_rows(left: Matrix, right: Matrix) -> Matrix:
    return [
        [first + second for first, second in zip(x, y, strict=True)]
        for x, y in zip(left, right, strict=True)
    ]


def gelu(value: float) -> float:
    return 0.5 * value * (1.0 + tanh(GELU_SCALE * (value + 0.044715 * value**3)))
