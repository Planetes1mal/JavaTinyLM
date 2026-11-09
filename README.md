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

Use JDK 25 and run `./mvnw -pl engine -am package` from the project root.
