import json
import sys
from array import array
from dataclasses import dataclass, field
from itertools import chain
from math import prod
from pathlib import Path

FORMATS = {"F32": ("f", 4), "I32": ("i", 4)}
MAX_HEADER_BYTES = 100_000_000


@dataclass(slots=True)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    values: memoryview
    _columns: tuple[memoryview, ...] | None = field(default=None, init=False, repr=False)

    def row(self, index: int) -> memoryview:
        row_count, width = self.shape
        if not 0 <= index < row_count:
            raise ValueError(f"Row {index} is outside a tensor with {row_count} rows")
        start = index * width
        return self.values[start:start + width]

    def columns(self) -> tuple[memoryview, ...]:
        if self._columns is None:
            height, width = self.shape
            rows = (self.row(index) for index in range(height))
            # Keep the transposed weights packed instead of caching Python floats.
            packed = array(self.values.format, chain.from_iterable(zip(*rows)))
            view = memoryview(packed).toreadonly()
            self._columns = tuple(
                view[index * height:(index + 1) * height] for index in range(width)
            )
        return self._columns


def load_tensors(path: Path | str) -> dict[str, Tensor]:
    if sys.byteorder != "little":
        raise ValueError("The safetensors loader requires a little-endian CPU")
    with Path(path).open("rb") as source:
        prefix = source.read(8)
        if len(prefix) != 8:
            raise ValueError("Missing safetensors header length")
        header_size = int.from_bytes(prefix, "little")
        if not 2 <= header_size <= MAX_HEADER_BYTES:
            raise ValueError("Invalid safetensors header length")
        raw_header = source.read(header_size)
        if len(raw_header) != header_size:
            raise ValueError("Truncated safetensors header")
        header = json.loads(raw_header)
        if not isinstance(header, dict):
            raise ValueError("The safetensors header must be a JSON object")
        data = memoryview(source.read())

    tensors = {}
    for name, description in header.items():
        if name == "__metadata__":
            continue
        dtype = description["dtype"]
        if dtype not in FORMATS:
            raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")
        code, item_size = FORMATS[dtype]
        shape = tuple(description["shape"])
        start, end = description["data_offsets"]
        if any(type(size) is not int or size < 0 for size in shape):
            raise ValueError(f"Invalid shape for tensor {name}")
        if not 0 <= start <= end <= len(data) or end - start != prod(shape) * item_size:
            raise ValueError(f"Invalid data offsets for tensor {name}")
        tensors[name] = Tensor(dtype, shape, data[start:end].cast(code))
    return tensors


def load_gpt2_tensors(path: Path | str) -> dict[str, Tensor]:
    tensors = {}
    for original, tensor in load_tensors(path).items():
        name = original.removeprefix("transformer.")
        if name in tensors:
            raise ValueError(f"Duplicate GPT-2 tensor name: {name}")
        tensors[name] = tensor
    return tensors
