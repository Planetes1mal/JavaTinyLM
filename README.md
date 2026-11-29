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

## Generate a reply

Build the engine, start `jshell --class-path engine/target/classes` from the repository
root, and run the following example. For seeded temperature sampling, replace
`new GreedySampler()` with `new TemperatureSampler(0.6, 42)`.

```java
import java.nio.file.*;
import java.util.*;
import javatinylm.engine.tokenizer.*;
import javatinylm.engine.weights.*;
import javatinylm.engine.model.*;
import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.forward.*;
import javatinylm.engine.sampling.*;

var dir = Path.of("models/Qwen3-0.6B");
var tokenizer = Tokenizer.load(dir.resolve("tokenizer.json"));
var prompt = List.of(new ChatTemplate.Message("user", "What is the capital of France?"));
var ids = ChatTemplate.load(dir).encode(tokenizer, prompt, true);
var stop = GenerationConfig.load(dir.resolve("generation_config.json")).eosTokenIds();
try (var weights = ModelWeights.load(dir); var pool = new WorkerPool(4)) {
    var session = new InferenceSession(new Transformer(weights, pool, 128), 128);
    var sampler = new GreedySampler();
    var logits = session.feed(ids);
    var answer = new ArrayList<Integer>();
    for (int i = 0; i < 32; i++) {
        int next = sampler.next(logits);
        if (stop.contains(next)) break;
        answer.add(next);
        if (session.length() == session.maxContext()) break;
        logits = session.step(next);
    }
    System.out.println(tokenizer.decode(answer.stream().mapToInt(Integer::intValue).toArray()));
}
```
