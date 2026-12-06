import argparse
import json
from pathlib import Path

from app.tensors import load_tensors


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


def main():
    parser = argparse.ArgumentParser(description="Run a small GPT-2 inference engine")
    commands = parser.add_subparsers(required=True)
    inspect = commands.add_parser("inspect", help="Print a summary of the weight file")
    inspect.add_argument("model", type=Path)
    inspect.set_defaults(run=inspect_model)

    args = parser.parse_args()
    try:
        output = json.dumps(args.run(args), allow_nan=False)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
