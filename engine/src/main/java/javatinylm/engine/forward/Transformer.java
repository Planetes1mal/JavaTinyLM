package javatinylm.engine.forward;

import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.kernels.Kernels;
import javatinylm.engine.kernels.RotaryEmbedding;
import javatinylm.engine.model.ModelConfig;
import javatinylm.engine.weights.LayerWeights;
import javatinylm.engine.weights.ModelWeights;
import javatinylm.engine.weights.WeightMatrix;

public final class Transformer {
    private final ModelWeights weights;
    private final ModelConfig config;
    private final WorkerPool pool;
    private final int maxPositions;
    private final RotaryEmbedding rope;
    private final float epsilon;
    private final float attentionScale;
    private ForwardProfile profile;

    public Transformer(ModelWeights weights, WorkerPool pool, int maxPositions) {
        this.weights = weights;
        this.config = weights.config();
        this.pool = pool;
        if (maxPositions < 1 || maxPositions > config.maxPositionEmbeddings()) {
            throw new IllegalArgumentException("maxPositions must be in [1, " + config.maxPositionEmbeddings() + "], got " + maxPositions);
        }
        this.maxPositions = maxPositions;
        this.rope = new RotaryEmbedding(config.headDim(), config.ropeTheta(), maxPositions);
        this.epsilon = (float) config.rmsNormEps();
        this.attentionScale = (float) (1.0 / Math.sqrt(config.headDim()));
    }

    public Transformer(ModelWeights weights, WorkerPool pool) {
        this(weights, pool, weights.config().maxPositionEmbeddings());
    }

    public ModelConfig config() {
        return config;
    }

    public int maxPositions() {
        return maxPositions;
    }

    public void setProfile(ForwardProfile profile) {
        this.profile = profile;
    }

    public KeyValueCache newCache(int maxPositions) {
        return new KeyValueCache(config, maxPositions);
    }

    public float[][] forward(int[] tokens, ForwardObserver observer) {
        return forward(tokens, new KeyValueCache(config, tokens.length), observer);
    }

    public float[][] forward(int[] tokens, KeyValueCache cache, ForwardObserver observer) {
        return forward(tokens, cache, observer, tokens.length);
    }

    float[][] forward(int[] tokens, KeyValueCache cache, ForwardObserver observer, int outputCount) {
        int count = tokens.length;
        if (count == 0) {
            throw new IllegalArgumentException("At least one token is required");
        }
        int start = cache.length();
        int end = start + count;
        if (end > cache.maxPositions()) {
            throw new IllegalStateException("Positions " + start + ".." + (end - 1) + " exceed the cache of " + cache.maxPositions());
        }
        if (end > maxPositions) {
            throw new IllegalStateException("Positions " + start + ".." + (end - 1) + " exceed this model's limit of " + maxPositions);
        }
        long started = profile == null ? 0 : System.nanoTime();

        float[][] hidden = new float[count][];
        for (int i = 0; i < count; i++) {
            hidden[i] = embed(tokens[i]);
        }
        observe(observer, "embed", hidden);

        for (int layer = 0; layer < config.numHiddenLayers(); layer++) {
            for (int i = 0; i < count; i++) {
                decoderBlock(layer, start + i, hidden[i], cache);
            }
            observe(observer, "layer_" + layer, hidden);
        }

        float[][] normed = new float[outputCount][config.hiddenSize()];
        for (int i = 0; i < outputCount; i++) {
            Kernels.rmsNorm(hidden[count - outputCount + i], weights.finalNorm(), epsilon, normed[i]);
        }
        observe(observer, "final_norm", normed);
        float[][] logits = new float[outputCount][config.vocabSize()];
        for (int i = 0; i < outputCount; i++) {
            matvec(weights.embedding(), normed[i], logits[i]);
        }
        observe(observer, "logits", logits);
        if (profile != null) {
            profile.addForward(System.nanoTime() - started, count);
        }
        return logits;
    }

    private float[] embed(int token) {
        if (token < 0 || token >= config.vocabSize()) {
            throw new IllegalArgumentException("Token " + token + " is outside the vocabulary of " + config.vocabSize());
        }
        float[] row = new float[config.hiddenSize()];
        for (int i = 0; i < row.length; i++) {
            row[i] = weights.embedding().get(token, i);
        }
        return row;
    }

    private void decoderBlock(int layer, int position, float[] x, KeyValueCache cache) {
        LayerWeights w = weights.layer(layer);
        int hiddenSize = config.hiddenSize();
        int headDim = config.headDim();
        int heads = config.numAttentionHeads();
        int kvHeads = config.numKeyValueHeads();

        float[] normed = new float[hiddenSize];
        Kernels.rmsNorm(x, w.inputNorm(), epsilon, normed);

        float[] q = new float[heads * headDim];
        float[] k = new float[kvHeads * headDim];
        float[] v = new float[kvHeads * headDim];
        matvec(w.q(), normed, q);
        matvec(w.k(), normed, k);
        matvec(w.v(), normed, v);

        if (w.hasQkNorm()) {
            qkNorm(w, q, k);
        }
        for (int head = 0; head < heads; head++) {
            rope.rotate(q, head * headDim, position);
        }
        for (int kvHead = 0; kvHead < kvHeads; kvHead++) {
            rope.rotate(k, kvHead * headDim, position);
        }

        for (int kvHead = 0; kvHead < kvHeads; kvHead++) {
            cache.store(layer, kvHead, position, k, kvHead * headDim, v, kvHead * headDim);
        }

        float[] attention = new float[heads * headDim];
        int headsPerKvHead = heads / kvHeads;
        long started = profile == null ? 0 : System.nanoTime();
        pool.run(heads, head -> attendOneHead(layer, position, head, head / headsPerKvHead, q, cache, attention));
        if (profile != null) {
            profile.addAttention(System.nanoTime() - started);
        }

        float[] projected = new float[hiddenSize];
        matvec(w.o(), attention, projected);
        for (int i = 0; i < hiddenSize; i++) {
            x[i] += projected[i];
        }

        Kernels.rmsNorm(x, w.postAttentionNorm(), epsilon, normed);
        float[] gate = new float[config.intermediateSize()];
        float[] up = new float[config.intermediateSize()];
        matvec(w.gate(), normed, gate);
        matvec(w.up(), normed, up);
        for (int i = 0; i < gate.length; i++) {
            gate[i] = Kernels.silu(gate[i]) * up[i];
        }
        matvec(w.down(), gate, projected);
        for (int i = 0; i < hiddenSize; i++) {
            x[i] += projected[i];
        }
    }

    private void qkNorm(LayerWeights w, float[] q, float[] k) {
        int headDim = config.headDim();
        for (int head = 0; head < config.numAttentionHeads(); head++) {
            Kernels.rmsNorm(q, head * headDim, headDim, w.qNorm(), epsilon, q);
        }
        for (int kvHead = 0; kvHead < config.numKeyValueHeads(); kvHead++) {
            Kernels.rmsNorm(k, kvHead * headDim, headDim, w.kNorm(), epsilon, k);
        }
    }

    private void attendOneHead(int layer, int position, int head, int kvHead, float[] q, KeyValueCache cache, float[] out) {
        int headDim = config.headDim();
        float[] keys = cache.keys(layer, kvHead);
        float[] values = cache.values(layer, kvHead);
        int visible = position + 1;
        float[] scores = new float[visible];
        for (int j = 0; j < visible; j++) {
            scores[j] = Kernels.dot(q, head * headDim, keys, j * headDim, headDim) * attentionScale;
        }
        Kernels.softmaxInPlace(scores, visible);
        int base = head * headDim;
        for (int j = 0; j < visible; j++) {
            float weight = scores[j];
            for (int d = 0; d < headDim; d++) {
                out[base + d] += weight * values[j * headDim + d];
            }
        }
    }

    private void matvec(WeightMatrix w, float[] x, float[] y) {
        if (profile == null) {
            Kernels.matvec(w, x, y, pool);
            return;
        }
        long started = System.nanoTime();
        Kernels.matvec(w, x, y, pool);
        profile.addMatvec(System.nanoTime() - started);
    }

    private static void observe(ForwardObserver observer, String name, float[][] values) {
        if (observer != null) {
            observer.observe(name, values);
        }
    }
}
