from collections.abc import Iterator
from math import isfinite

from app.model import GPT2
from app.ops import softmax


def sample(scores: list[float], temperature: float, top_p: float, draw: float) -> int:
    if not 0 <= draw < 1:
        raise ValueError("Sampling draws must be in [0, 1)")
    maximum = max(scores)
    probabilities = softmax([(score - maximum) / temperature for score in scores])
    order = sorted(range(len(scores)), key=lambda index: (-probabilities[index], index))
    kept = []
    mass = 0.0
    for token in order:
        probability = probabilities[token]
        if probability == 0:
            break
        kept.append(token)
        mass += probability
        if top_p < 1.0 and mass >= top_p:
            break

    running = 0.0
    for token in kept:
        running += probabilities[token] / mass
        if running > draw:
            return token
    return kept[-1]  # Guard against rounding in the final cumulative sum.


def select_token(
    scores: list[float], temperature: float | None, top_p: float,
    draws: Iterator[float] | None,
) -> int:
    if temperature is None:
        return max(range(len(scores)), key=scores.__getitem__)
    if draws is None:
        raise ValueError("Sampling requires a draw for each new token")
    try:
        draw = next(draws)
    except StopIteration:
        raise ValueError("Sampling requires a draw for each new token") from None
    return sample(scores, temperature, top_p, draw)


def generate(
    model: GPT2,
    prompt: list[int],
    count: int,
    *,
    temperature: float | None = None,
    top_p: float = 1.0,
    draws: Iterator[float] | None = None,
) -> list[int]:
    if type(count) is not int or count < 0:
        raise ValueError("Token count must be a nonnegative integer")
    if count == 0:
        return []
    if not prompt:
        raise ValueError("Generation requires at least one input token")
    if len(prompt) + count - 1 > model.config.n_positions:
        raise ValueError("Generation would exceed the model's position table")
    if temperature is not None:
        if not isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    cache = model.new_cache()
    hidden = model.forward(prompt, cache=cache)[-1]
    generated = []
    for step in range(count):
        scores = model.project(hidden)
        token = select_token(scores, temperature, top_p, draws)
        generated.append(token)
        if step + 1 < count:
            hidden = model.forward(
                [token], start_position=len(prompt) + step, cache=cache
            )[-1]
    return generated
