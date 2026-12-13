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
import java.util.UUID;
import java.util.function.Supplier;

final class EngineModel implements AutoCloseable {
    private final ModelWeights weights;
    private final WorkerPool pool;
    private final Transformer transformer;
    private final Tokenizer tokenizer;
    private final ChatTemplate template;
    private final Set<Integer> eos;
    private final String name;
    private final TurnCache cache;

    EngineModel(ServerApplication.Settings settings, TurnCache cache) throws IOException {
        this.cache = cache;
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

    Supplier<Generation> prepare(ChatRequest request, UUID conversation) {
        if (request.top_k() > weights.config().vocabSize())
            throw new IllegalArgumentException("top_k exceeds the vocabulary size");
        int[] prompt = request.prompt(template, tokenizer, transformer.maxPositions());
        return () -> new Run(prompt, request, conversation);
    }

    private final class Run implements Generation {
        private InferenceSession session;
        private final StreamingDecoder decoder = new StreamingDecoder(tokenizer);
        private final Sampler sampler;
        private final int[] prompt;
        private final int limit, candidateCount, reused;
        private final UUID conversation;
        private int fed, generated, previous;

        Run(int[] prompt, ChatRequest request, UUID conversation) {
            this.conversation = conversation;
            this.prompt = prompt;
            limit = request.max_new_tokens();
            candidateCount = request.include_candidates() ? 5 : 0;
            session = new InferenceSession(transformer, true,
                    Math.min(transformer.maxPositions(), prompt.length + limit));
            var last = conversation == null ? null : cache.take(conversation);
            reused = last == null ? 0 : session.reusePrefix(last, prompt);
            fed = reused;
            sampler = request.temperature() == 0 ? new GreedySampler()
                    : new TemperatureSampler(request.temperature(), request.seed(), request.top_k(), request.top_p());
        }

        @Override public Step advance() {
            if (fed < prompt.length - 1) {
                session.prefill(prompt[fed++]);
                return new Step(null, "", null);
            }
            float[] logits = session.step(fed < prompt.length ? prompt[fed++] : previous);
            var sample = sampler.sample(logits, candidateCount);
            previous = sample.tokenId();
            generated++;
            String reason = eos.contains(previous) ? "eos" : generated >= limit ? "max_new_tokens"
                    : session.length() + 1 >= session.maxContext() ? "context_full" : null;
            var candidates = sample.candidates().stream().map(c -> new Candidate(c.tokenId(),
                    tokenizer.tokenPiece(c.tokenId()), c.modelProbability(), c.probability())).toList();
            return new Step(previous, decoder.push(previous), reason, candidates);
        }
        @Override public int promptTokens() { return prompt.length; }
        @Override public int reusedTokens() { return reused; }
        @Override public long cacheBytes() { return session.cache().bytes(); }
        @Override public void retain() {
            if (conversation != null) cache.save(conversation, session);
        }
        @Override public String finish() { return decoder.finish(); }
        @Override public void close() { session = null; }
    }

    @Override public void close() { pool.close(); weights.close(); }
}
