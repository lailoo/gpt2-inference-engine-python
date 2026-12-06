# GPT-2 inference engine

A standard-library Python 3.12+ implementation of the CodeCrafters Inference
Engine course. The eleven commits follow the course order. The engine accepts
GPT-2 F32 safetensors checkpoints with tied token embeddings and generates
token IDs from a JSON prompt.

## Commands

Run the entry point from this checkout. Set `PYTHON` to a Python 3.12+ executable
when your default `python3` is older.

```sh
./your_program.sh inspect model.safetensors
./your_program.sh embed model.safetensors ids.json
./your_program.sh attn model.safetensors config.json 0 input.json
./your_program.sh block model.safetensors config.json 0 input.json
./your_program.sh logits model.safetensors config.json ids.json
./your_program.sh generate model.safetensors config.json ids.json tokens.json
```

`ids.json` is an array of input token IDs. `input.json` is an array of hidden
rows. `tokens.json` specifies the number of new IDs as `{"count": 6}`. To use
sampling, add `temperature` and `top_p` and pass one draw in `[0, 1)` per line
on stdin. Generation uses a per-layer, per-head KV cache.

## Local checkpoints

The checkpoints and fixtures in this local checkout are stored under
`.artifacts/models/`. The micro checkpoint has five layers, four heads and
1,000 vocabulary entries. It uses random weights for numerical verification.

```sh
tiny=.artifacts/models/tiny
./your_program.sh generate "$tiny/model.safetensors" "$tiny/config.json" \
  "$tiny/ids.json" "$tiny/tokens.json"
```

The reference result for the micro checkpoint is
`[17, 477, 477, 477, 477, 927, 927, 927]`. The Go oracle result and the
engine's logits and generated IDs are available alongside the fixture.
[Micro checkpoint](https://huggingface.co/hf-internal-testing/tiny-random-gpt2)

```sh
gpt2=.artifacts/models/gpt2
./your_program.sh generate "$gpt2/model.safetensors" "$gpt2/config.json" \
  "$gpt2/ids.json" "$gpt2/tokens.json"
```

The published GPT-2 Small fixture starts with "The capital of France is".
The expected IDs are `[262, 3139, 286, 262, 4141, 2066]`, which decode to
" the capital of the French Republic".
[GPT-2 Small checkpoint](https://huggingface.co/openai-community/gpt2)

## Verification

```sh
python3 -m unittest discover -s tests -v
git log --reverse --oneline
```

The cache tests compare incremental and full logits and check how many rows
generation forwards. The local artifacts directory holds the public tester
logs for each stage and the micro-checkpoint comparison.
[CodeCrafters course](https://github.com/codecrafters-io/build-your-own-inference-engine)
[Public tester](https://github.com/codecrafters-io/inference-engine-tester/tree/72c5715962c0dd7a33428e8bdce0b0b9c9c1a7f9)
