package javatinylm.server;

import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.forward.InferenceSession;
import javatinylm.engine.forward.Transformer;
import javatinylm.engine.model.GenerationConfig;
import javatinylm.engine.sampling.GreedySampler;
import javatinylm.engine.sampling.Sampler;
import javatinylm.engine.sampling.TemperatureSampler;
import javatinylm.engine.tokenizer.ChatTemplate;
import javatinylm.engine.tokenizer.StreamingDecoder;
import javatinylm.engine.tokenizer.Tokenizer;
import javatinylm.engine.weights.ModelWeights;
import java.io.IOException;
import java.util.Set;
import java.util.function.Supplier;

/** Weights, tokenizer and worker pool are shared; mutable generation state is per request. */
final class EngineModel implements AutoCloseable {
    private final ModelWeights weights;
    private final WorkerPool pool;
    private final Transformer transformer;
    private final Tokenizer tokenizer;
    private final ChatTemplate template;
    private final Set<Integer> eos;
    private final String name;

    EngineModel(ServerApplication.Settings settings) throws IOException {
        var path = settings.modelPath();
        name = path.getFileName().toString();
        tokenizer = Tokenizer.load(path.resolve("tokenizer.json"));
        template = ChatTemplate.load(path);
        eos = Set.copyOf(GenerationConfig.load(path.resolve("generation_config.json")).eosTokenIds());
        weights = ModelWeights.load(path);
        WorkerPool openedPool = null;
        try {
            openedPool = new WorkerPool(settings.threads());
            transformer = new Transformer(weights, openedPool,
                    Math.min(settings.maxContext(), weights.config().maxPositionEmbeddings()));
            pool = openedPool;
        } catch (RuntimeException exception) {
            if (openedPool != null) openedPool.close();
            weights.close();
            throw exception;
        }
    }

    String name() { return name; }

    Supplier<Generation> prepare(ChatRequest request) {
        int[] prompt = template.encode(tokenizer, request.messages(), true);
        if (prompt.length == 0 || prompt.length >= transformer.maxPositions())
            throw new IllegalArgumentException("prompt must leave at least one context position for an answer");
        return () -> new Run(prompt, request);
    }

    private final class Run implements Generation {
        private InferenceSession session;
        private final StreamingDecoder decoder = new StreamingDecoder(tokenizer);
        private final Sampler sampler;
        private final int[] prompt;
        private final int limit;
        private int fed, generated, previous;

        Run(int[] prompt, ChatRequest request) {
            this.prompt = prompt;
            limit = request.max_new_tokens();
            session = new InferenceSession(transformer, true,
                    Math.min(transformer.maxPositions(), prompt.length + limit));
            sampler = request.temperature() == 0 ? new GreedySampler()
                    : new TemperatureSampler(request.temperature(), request.seed());
        }

        @Override public Step advance() {
            float[] logits = session.step(fed < prompt.length ? prompt[fed++] : previous);
            if (fed < prompt.length) return new Step(null, "", null);
            previous = sampler.next(logits);
            generated++;
            String reason = eos.contains(previous) ? "eos" : generated >= limit ? "max_new_tokens"
                    : session.length() + 1 >= session.maxContext() ? "context_full" : null;
            return new Step(previous, decoder.push(previous), reason);
        }
        @Override public String finish() { return decoder.finish(); }
        // Dropping the last strong session reference releases the cache for garbage collection.
        @Override public void close() { session = null; }
    }

    @Override public void close() { pool.close(); weights.close(); }
}
