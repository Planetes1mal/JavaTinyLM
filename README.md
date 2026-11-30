# JavaTinyLM

A Java implementation of CPU inference for Qwen3-0.6B.

## Model files

The model is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) by the Qwen team at Alibaba
Cloud, released under the Apache License 2.0. The folder `models/Qwen3-0.6B/` holds the files the
engine reads, pinned to the Hub revision in `models/Qwen3-0.6B/REVISION`:

| File | What it is |
| --- | --- |
| `config.json` | the architecture: layers, heads, hidden size, RoPE base, norm epsilon |
| `tokenizer.json` | the vocabulary and the byte-level BPE merges |
| `tokenizer_config.json` | the chat template the prompt is rendered with |
| `generation_config.json` | the end-of-sequence token IDs |
| `model.safetensors` | the weights, 1.5 GB in BF16 |
| `LICENSE` | the model's license, Apache License 2.0 |

If the weights are missing (for example after cloning a repository that leaves them out), run

```bash
scripts/download-models.sh
```

It downloads each file from the pinned revision and checks its SHA-256. `scripts/download-models.sh --check`
verifies the files that are there.

## Build

Use JDK 25.

```bash
./mvnw -q package
```

The first build downloads Maven and the libraries and takes a few
minutes; later builds take seconds. The build produces `server/target/javatinylm-server-1.0.0.jar`.

## Start the server

```bash
scripts/run-server.sh
```

The script builds the server jar and starts it. The server loads the weights (a few seconds), then
listens on `http://127.0.0.1:8080`; it is ready when the log says `Started ServerApplication`.
Press Ctrl+C to stop it. Options:

- `scripts/run-server.sh --server.port=8081` changes the port.
- `JAVATINYLM_THREADS=8 scripts/run-server.sh` changes the number of worker threads (default 4).
- `JAVATINYLM_MODEL_PATH=/path/to/Qwen3-0.6B scripts/run-server.sh` loads the same model from another folder.

## Use the API directly

The server speaks JSON over HTTP and streams answers as Server-Sent Events:

```bash
curl -N http://127.0.0.1:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_new_tokens":64}'
```

The server processes one reply at a time. Each `token` event carries a token ID, its index and a text fragment. The final `done` event reports the stop reason and the number of generated tokens.
