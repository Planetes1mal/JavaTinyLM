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

/** Weights, tokenizer and worker pool are shared; mutable generation state is per request. */
final class EngineModel implements AutoCloseable {
    private final ModelWeights weights;
    private final WorkerPool pool;
    private final Transformer transformer;
    private final Tokenizer tokenizer;
    private final ChatTemplate template;
    private final Set<Integer> eos;

    EngineModel(ServerApplication.Settings settings) throws IOException {
        var path = settings.modelPath();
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

    @FunctionalInterface
    interface TokenSink {
        void send(Integer tokenId, int index, String text) throws IOException;
    }

    record Done(String reason, int generated_tokens) { }

    int[] encode(ChatRequest request) {
        int[] prompt = template.encode(tokenizer, request.messages(), true);
        if (prompt.length == 0 || prompt.length >= transformer.maxPositions())
            throw new IllegalArgumentException("prompt must leave at least one context position for an answer");
        return prompt;
    }

    /** Runs one reply at a time on the shared model. */
    synchronized Done generate(ChatRequest request, int[] prompt, TokenSink sink) throws IOException {
        int limit = request.max_new_tokens();
        var session = new InferenceSession(transformer, true,
                Math.min(transformer.maxPositions(), prompt.length + limit));
        var decoder = new StreamingDecoder(tokenizer);
        Sampler sampler = request.temperature() == 0 ? new GreedySampler()
                : new TemperatureSampler(request.temperature(), request.seed());

        for (int i = 0; i < prompt.length - 1; i++) {
            session.step(prompt[i]);
        }
        int token = prompt[prompt.length - 1];
        String reason;
        int generated = 0;
        while (true) {
            token = sampler.next(session.step(token));
            sink.send(token, generated++, decoder.push(token));
            if (eos.contains(token)) {
                reason = "eos";
                break;
            }
            if (generated == limit) {
                reason = "max_new_tokens";
                break;
            }
            if (session.length() + 1 >= session.maxContext()) {
                reason = "context_full";
                break;
            }
        }
        String tail = decoder.finish();
        if (!tail.isEmpty()) sink.send(null, generated, tail);
        return new Done(reason, generated);
    }



    @Override public void close() { pool.close(); weights.close(); }
}
