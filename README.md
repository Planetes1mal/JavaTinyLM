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

## Start the client

```bash
scripts/run-client.sh
```

A window titled "JavaTinyLM chat" opens. Type a question and press Send (or Cmd+Enter on macOS,
Ctrl+Enter elsewhere); the answer appears word by word as the server generates it. Stop cancels the
answer. The line under the buttons shows the time to the first token, the generation speed, the
position in the server's queue and the number of tokens. The Server field at the top holds the
server address; `JAVATINYLM_ENDPOINT=http://host:port scripts/run-client.sh` presets it.

Start the script again in a second terminal to open a second client: the server serves both at once.

## Use the API directly

The server speaks JSON over HTTP and streams answers as Server-Sent Events:

```bash
curl -N http://127.0.0.1:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_new_tokens":64}'
```

- `POST /api/chat` takes `messages` (roles `system`, `user`, `assistant`), `max_new_tokens`
  (1 to 1024, default 128), `temperature` (0 selects greedy decoding, the default) and `seed`. The
  response is an event stream: `token` events carry one piece of text each, `stats` events the
  timing and queue position, and a final `done` event the reason the answer ended (`eos`,
  `max_new_tokens`, `context_full` or `cancelled`). The `X-Request-Id` header identifies the request.
- `DELETE /api/chat/{requestId}` cancels a running request.
- `GET /api/status` reports the model name, the active sessions and the queue length.

The server runs up to 4 answers at the same time and queues up to 8 more; a request beyond that is
refused with HTTP 429.
