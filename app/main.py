import argparse
import json
import sys
from pathlib import Path

from app.attention import attention
from app.block import block
from app.config import ModelConfig
from app.embedding import embed
from app.generation import generate
from app.model import GPT2
from app.tensors import load_gpt2_tensors, load_tensors


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def inspect_model(args):
    tensors = load_tensors(args.model)
    return [
        {
            "name": name,
            "dtype": tensor.dtype,
            "shape": tensor.shape,
            "first": list(tensor.values[:4]),
        }
        for name, tensor in sorted(tensors.items())
    ]


def embed_ids(args):
    return embed(load_gpt2_tensors(args.model), read_json(args.ids))


def run_attention(args):
    config = ModelConfig.from_dict(read_json(args.config))
    tensors = load_gpt2_tensors(args.model)
    return attention(read_json(args.input), tensors, config, args.layer)


def run_block(args):
    config = ModelConfig.from_dict(read_json(args.config))
    tensors = load_gpt2_tensors(args.model)
    return block(read_json(args.input), tensors, config, args.layer)


def load_model(args):
    config = ModelConfig.from_dict(read_json(args.config))
    return GPT2(load_gpt2_tensors(args.model), config)


def score_tokens(args):
    return load_model(args).logits(read_json(args.ids))


def generate_tokens(args):
    settings = read_json(args.tokens)
    return generate(
        load_model(args), read_json(args.ids), settings["count"],
        temperature=settings.get("temperature"),
        top_p=settings.get("top_p", 1.0),
        draws=(float(line) for line in sys.stdin),
    )


def add_sequence_command(commands, name, help_text, run):
    command = commands.add_parser(name, help=help_text)
    command.add_argument("model", type=Path)
    command.add_argument("config", type=Path)
    command.add_argument("ids", type=Path)
    command.set_defaults(run=run)
    return command


def add_layer_command(commands, name, help_text, run):
    command = commands.add_parser(name, help=help_text)
    command.add_argument("model", type=Path)
    command.add_argument("config", type=Path)
    command.add_argument("layer", type=int)
    command.add_argument("input", type=Path)
    command.set_defaults(run=run)


def main():
    parser = argparse.ArgumentParser(description="Run a small GPT-2 inference engine")
    commands = parser.add_subparsers(required=True)
    inspect = commands.add_parser("inspect", help="Print a summary of the weight file")
    inspect.add_argument("model", type=Path)
    inspect.set_defaults(run=inspect_model)

    embedding = commands.add_parser("embed", help="Embed a JSON array of token IDs")
    embedding.add_argument("model", type=Path)
    embedding.add_argument("ids", type=Path)
    embedding.set_defaults(run=embed_ids)

    add_layer_command(commands, "attn", "Run causal attention in one layer", run_attention)
    add_layer_command(commands, "block", "Run one Transformer block", run_block)

    add_sequence_command(commands, "logits", "Score the vocabulary", score_tokens)
    generation = add_sequence_command(commands, "generate", "Generate token IDs", generate_tokens)
    generation.add_argument("tokens", type=Path)

    args = parser.parse_args()
    try:
        output = json.dumps(args.run(args), allow_nan=False)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
