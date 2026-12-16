# JavaTinyLM

JavaTinyLM runs Qwen3-0.6B on the CPU. The inference engine uses only the JDK. A Spring Boot server streams replies to multiple JavaFX clients.

This is my final project for NYU CS-GY 6103, Introduction to Java, Fall 2026.

## After the presentation on Dec 10

### Inference and server

The server trims older turns from long prompts while the client keeps the full chat history. The engine reuses the KV cache across turns and skips unnecessary output layer calculations.

Each reply now streams on a separate virtual thread.

### Tests

New tests compare the engine's output with Hugging Face Transformers and cover streaming, cancellation, request queues, and cache reuse.

### Client interface

The chat, sampling controls, and [server monitor](screenshots/server-monitor.png) now share one window. The client renders Markdown as replies arrive and highlights Java code.

The client supports Top-K and Top-P sampling. A chart shows candidate tokens and their probabilities at each step.

| Before | After |
| --- | --- |
| ![The chat window before the redesign](screenshots/client-before.png) | ![The chat window after the redesign](screenshots/chat-sampling.png) |

## Requirements

- JDK 25
- Bash, `curl`, and `shasum`
- About 3 GB of free memory

I tested the project on macOS.

## Start a chat

1. Download the model weights and verify the files.

	```bash
	scripts/download-models.sh
	```

2. Start the server.

	```bash
	scripts/run-server.sh
	```

3. Wait for `Started ServerApplication` in the log.
4. Open another terminal in the project directory and start the client.

	```bash
	scripts/run-client.sh
	```

5. Type a question and click **Send**. Click **Stop** to end the reply early.

## Try the request queue

1. Restart the server with one generation slot.

	```bash
	scripts/run-server.sh --javatinylm.max-active=1
	```

2. In another terminal, start the client with two chat panes.

	```bash
	JAVATINYLM_DUAL_WINDOW=1 scripts/run-client.sh
	```

3. In **Window A**, ask the model to count from 1 to 500.
4. While **Window A** answers, send a question in **Window B**. It waits in the queue.
5. Click **Stop** in **Window A**. **Window B** starts to answer.

## Run the tests

After downloading the weights, run the tests from the project directory.

```bash
./mvnw -q test
```

The engine tests compare tokenization, forward pass scores, and greedy output with saved results from Hugging Face Transformers. Server tests cover streaming, cancellation, long conversations, cache reuse, and slow clients. Client tests cover chat state and Markdown rendering.

### Regenerate the reference data

This optional step overwrites [`qwen3-reference.json`](engine/src/test/resources/javatinylm/engine/qwen3-reference.json). The Java tests use the checked-in file and run without Python.

```bash
python3 -m venv target/reference-env
target/reference-env/bin/pip install torch==2.15.0 transformers==5.27.0
target/reference-env/bin/python scripts/hf-reference.py
```

## Advanced Java concepts

- **GUI.** The JavaFX client shows the chat, token candidates, and server metrics.
- **Networking.** The client sends prompts over HTTP and receives replies through Server-Sent Events.
- **Multithreading.** A worker pool runs matrix calculations in parallel. The server uses a separate virtual thread for each reply.
- **Spring Framework.** Spring Boot provides endpoints for chat, cancellation, and server metrics.

## Project structure

```
JavaTinyLM/
├── engine/        Inference engine
├── server/        Spring Boot server
├── client/        JavaFX client
├── models/        Model files
├── screenshots/   Screenshots for this README
└── scripts/       Download, run, and test scripts
```

## Model license

The Qwen team releases Qwen3-0.6B under the [Apache License 2.0](models/Qwen3-0.6B/LICENSE).
