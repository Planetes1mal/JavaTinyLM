# JavaTinyLM

JavaTinyLM runs a small large language model, Qwen3-0.6B, with an inference engine written in
plain Java: it reads the model's safetensors weights, tokenizes the prompt, runs the Transformer
forward pass with a KV cache and samples the answer token by token, with no native or Python
inference library. A Spring Boot server streams the answer over HTTP, and a JavaFX client shows the
conversation. The project is the final project for NYU CS-GY 6103, Introduction to Java (Fall 2026).

## What you need

- A JDK 25, for example [Eclipse Temurin 25](https://adoptium.net/). `java -version` should print `25`.
- Internet access for the first build: the Maven Wrapper (`mvnw`, `mvnw.cmd`) downloads Apache Maven
  3.9.16, Spring Boot and JavaFX into your local Maven repository. Nothing else has to be installed.
- About 3 GB of free memory for the server, which maps the 1.5 GB of weights into memory.
- The scripts under `scripts/` are Bash scripts (macOS, Linux, or Git Bash on Windows).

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

The Git repository includes the configuration and tokenizer. After cloning, download the weights from the repository root:

```bash
scripts/download-models.sh
```

The script requires Bash, curl and shasum. It downloads missing files from the pinned revision and checks their SHA-256 hashes. `scripts/download-models.sh --check`
verifies the files that are there.

## Build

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
Ctrl+Enter elsewhere); the answer appears word by word as the server generates it, with its Markdown
(bold, lists, code blocks, tables) rendered. Stop cancels the answer, and the Copy button under a
message puts its text on the clipboard. The badge at the top right shows what the request is doing,
and the four tiles under it show the time to the first token, the generation speed, the position in
the server's queue and the number of tokens. The Server field at the top holds the server address;
`JAVATINYLM_ENDPOINT=http://host:port scripts/run-client.sh` presets it.

Start the script in a second terminal to open another chat window. The default server
can generate both replies at once.

To demonstrate the queue and cancellation:

1. Stop the server with Ctrl+C and restart it with `scripts/run-server.sh --javatinylm.max-active=1`.
2. In the first window, ask the model to count from 1 to 500, one number per line.
   While it is answering, send a short question in the second window. Its queue position should be `#1`.
3. Click Stop in the first window. Its partial reply stays visible, and the second
   window starts receiving tokens.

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

## How it works

- `engine` (package `javatinylm.engine`) is the inference engine. `safetensors` maps the weight
  file and checks every tensor's name, type and shape against `config.json`; the weights stay BF16
  in memory and are widened to FP32 for arithmetic. `tokenizer` implements the Qwen3 tokenizer:
  NFC normalization, the pre-tokenizer regex, byte-level BPE merges, the added special tokens and a
  streaming decoder that assembles UTF-8 across tokens; `Qwen3ChatTemplate` renders the chat
  messages the way the model was trained on. `forward` runs the Transformer: RMSNorm, grouped-query
  attention with QK-norm and rotary position embeddings, SwiGLU feed-forward, the tied output
  projection, with a `KeyValueCache` so that each new token costs one position. `sampling` picks
  the next token greedily or by temperature sampling. `concurrent.WorkerPool` splits the
  matrix-vector products and the attention heads over worker threads.
- `server` (package `javatinylm.server`) is a Spring Boot application. One scheduler thread
  advances every active conversation one token at a time, so several users share the model fairly;
  `ChatApi` exposes the endpoints and streams the tokens as SSE.
- `client` (package `javatinylm.client`) is the JavaFX window. It sends requests with
  `java.net.http`, reads the event stream on a virtual thread, and keeps the conversation in an
  immutable state object that the JavaFX thread renders.

## About this project

- **Advanced concepts used.** A JavaFX GUI; networking with HTTP and Server-Sent Events, using
  `java.net.http` on the client and Spring MVC on the server; multithreading, in the engine's worker
  pool, the server's scheduler thread and the client's background reader; and the Spring Framework,
  through Spring Boot's web starter and configuration properties.
- **Beyond the baseline.** The language model is not called through a library: the loading,
  tokenization, forward pass, KV cache and sampling are all implemented in this code base. The
  server handles several users at once with bounded admission, fair round-robin scheduling and
  cancellation, which is also what the two-client demo shows.
- **Topic.** Running a language model on the JVM and showing what it does while it answers.
- **External libraries.** Spring Boot 4.1.2 (`spring-boot-starter-webmvc`) for the server and
  JavaFX 27.0.1 (`javafx-controls`) for the client. The engine itself uses only the JDK.
- **Size.** About 4,300 non-empty lines of Java in three Maven modules: `engine` about 2,820,
  `server` about 400 and `client` about 1,100.

## Layout

```
JavaTinyLM/
├── pom.xml
├── mvnw
├── mvnw.cmd
├── .mvn/wrapper/maven-wrapper.properties
├── .gitignore
├── README.md
├── engine/
│   ├── pom.xml
│   └── src/main/java/javatinylm/engine/
│       ├── concurrent/
│       ├── forward/
│       ├── json/
│       ├── kernels/
│       ├── model/
│       ├── safetensors/
│       ├── sampling/
│       ├── tokenizer/
│       └── weights/
├── server/
│   ├── pom.xml
│   └── src/main/
│       ├── java/javatinylm/server/
│       └── resources/application.properties
├── client/
│   ├── pom.xml
│   └── src/main/
│       ├── java/javatinylm/client/
│       └── resources/javatinylm/client/chat.css
├── models/
│   └── Qwen3-0.6B/
│       ├── LICENSE
│       ├── REVISION
│       ├── config.json
│       ├── generation_config.json
│       ├── model.safetensors
│       ├── tokenizer.json
│       └── tokenizer_config.json
└── scripts/
    ├── download-models.sh
    ├── run-client.sh
    └── run-server.sh
```
