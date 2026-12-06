import unittest
from array import array
from math import prod
from random import Random

from app.config import ModelConfig
from app.generation import generate
from app.model import GPT2
from app.tensors import Tensor


class RecordingGPT2(GPT2):
    def __init__(self, tensors, config):
        super().__init__(tensors, config)
        self.forward_sizes = []

    def forward(self, ids, **kwargs):
        self.forward_sizes.append(len(ids))
        return super().forward(ids, **kwargs)


def toy_model():
    rng = Random(735)

    def weight(*shape):
        values = array("f", (rng.uniform(-1, 1) for _ in range(prod(shape))))
        return Tensor("F32", shape, memoryview(values).toreadonly())

    tensors = {
        "wte.weight": weight(5, 4),
        "wpe.weight": weight(16, 4),
        "ln_f.weight": weight(4),
        "ln_f.bias": weight(4),
    }
    for layer in range(2):
        for name, shape in (
            ("ln_1.weight", (4,)),
            ("ln_1.bias", (4,)),
            ("attn.c_attn.weight", (4, 12)),
            ("attn.c_attn.bias", (12,)),
            ("attn.c_proj.weight", (4, 4)),
            ("attn.c_proj.bias", (4,)),
            ("ln_2.weight", (4,)),
            ("ln_2.bias", (4,)),
            ("mlp.c_fc.weight", (4, 16)),
            ("mlp.c_fc.bias", (16,)),
            ("mlp.c_proj.weight", (16, 4)),
            ("mlp.c_proj.bias", (4,)),
        ):
            tensors[f"h.{layer}.{name}"] = weight(*shape)
    return RecordingGPT2(tensors, ModelConfig(4, 2, 2, 16, 5))


class CacheTests(unittest.TestCase):
    def test_generation_only_forwards_new_tokens(self):
        model = toy_model()
        prompt = [2, 0, 1]
        sequence = list(prompt)
        for _ in range(4):
            scores = model.logits(sequence)
            sequence.append(max(range(len(scores)), key=scores.__getitem__))

        model.forward_sizes.clear()
        self.assertEqual(generate(model, prompt, 4), sequence[len(prompt):])
        self.assertEqual(model.forward_sizes, [3, 1, 1, 1])

    def test_cached_logits_match_the_full_forward(self):
        model = toy_model()
        ids = [2, 0, 1, 3, 1, 4]
        cache = model.new_cache()
        model.forward(ids[:2], cache=cache)

        for position in range(2, len(ids)):
            cached = model.forward([ids[position]], start_position=position, cache=cache)
            expected = model.logits(ids[:position + 1])
            for score, exact in zip(model.project(cached[-1]), expected, strict=True):
                self.assertAlmostEqual(score, exact, places=12)
