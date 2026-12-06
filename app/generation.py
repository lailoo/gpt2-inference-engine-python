from app.model import GPT2


def generate(model: GPT2, prompt: list[int], count: int) -> list[int]:
    if type(count) is not int or count < 0:
        raise ValueError("Token count must be a nonnegative integer")
    if count == 0:
        return []
    if not prompt:
        raise ValueError("Generation requires at least one input token")
    if len(prompt) + count - 1 > model.config.n_positions:
        raise ValueError("Generation would exceed the model's position table")

    sequence = list(prompt)
    generated = []
    for _ in range(count):
        scores = model.logits(sequence)
        token = max(range(len(scores)), key=scores.__getitem__)
        sequence.append(token)
        generated.append(token)
    return generated
