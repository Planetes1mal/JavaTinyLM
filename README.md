# JavaTinyLM

JavaTinyLM runs the Qwen3-0.6B language model on the CPU with an inference engine written in plain Java.
A Spring Boot server streams replies to several users at the same time, and a JavaFX client shows the chat.
It is the final project for NYU CS-GY 6103, Introduction to Java, Fall 2026.

## After the presentation on Dec 10

### Reference and scheduler tests

Run the tests:

```bash
./mvnw -q test
```

The tests compare tokenization, the forward pass, and greedy generation with Hugging Face Transformers.
They also check streaming, Stop, and the request queue on the server.

To regenerate the Hugging Face reference values, run:

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 transformers==5.27.0
.venv/bin/python scripts/hf-reference.py
rm -rf .venv
```

### Client interface

The client shows each message in a bubble.
It renders the Markdown in replies as headings, bold text, lists, tables, and code blocks.
A status badge shows the state of the request.
Four tiles show the time to the first token, the generation rate, the queue position, and the token count.
A **Copy** button puts a message on the clipboard.
New text scrolls the view down only while you are at the bottom of the chat.

| Before | After |
| --- | --- |
| ![The chat window before the redesign](screenshots/client-before.png) | ![The chat window after the redesign](screenshots/client-after.png) |

## Requirements

- JDK 25
- Bash, curl, and shasum
- About 3 GB of free memory

The project is tested on macOS.

## Getting started

1. Download the model weights:

	```bash
	scripts/download-models.sh
	```

2. Start the server, and wait until the log prints `Started ServerApplication`:

	```bash
	scripts/run-server.sh
	```

3. In another terminal, start the client:

	```bash
	scripts/run-client.sh
	```

4. Type a question and click **Send**. To end a reply early, click **Stop**.

To open two chat panes in one window, run `JAVATINYLM_DUAL_WINDOW=1 scripts/run-client.sh`.

## Demonstrate the queue and Stop

1. Restart the server with one generation slot: `scripts/run-server.sh --javatinylm.max-active=1`.
2. Open two chat panes: `JAVATINYLM_DUAL_WINDOW=1 scripts/run-client.sh`.
3. In Window A, ask the model to count from 1 to 500.
4. While Window A answers, send a question in Window B. Window B waits in the queue.
5. Click **Stop** in Window A. Window B starts to answer.

## Advanced Java concepts

- **GUI.** A JavaFX chat client.
- **Networking.** HTTP and Server-Sent Events between the client and the server.
- **Multithreading.** Parallel math in the engine, a scheduler thread on the server, and background reads in the client.
- **Spring Framework.** A Spring Boot web server.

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

The Qwen team releases Qwen3-0.6B under the Apache License 2.0.
