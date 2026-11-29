package javatinylm.engine.forward;

import javatinylm.engine.concurrent.WorkerPool;
import javatinylm.engine.kernels.Kernels;
import javatinylm.engine.kernels.RotaryEmbedding;
import javatinylm.engine.model.ModelConfig;
import javatinylm.engine.weights.LayerWeights;
import javatinylm.engine.weights.ModelWeights;
import javatinylm.engine.weights.WeightMatrix;

/**
 * The decoder-only Transformer forward pass for Llama and Qwen3, in scalar FP32.
 *
 * <p>The structure follows Touvron et al. (2023, section 2.2): token embedding, a stack of
 * pre-normalized decoder blocks, a final RMSNorm and the tied output projection. One block is
 * <pre>
 *   h = x + Attention(RMSNorm(x))        (grouped-query attention with RoPE, causal)
 *   y = h + SwiGLU(RMSNorm(h))           (down(silu(gate(h')) ⊙ up(h')))
 * </pre>
 * The only differences between the two families come from {@link ModelConfig}: Qwen3 applies
 * QK-norm to each query and key head and has an explicit {@code head_dim}.
 *
 * <p>Positions are processed one at a time inside each layer, which is exactly what decoding does.
 * New tokens are appended after the positions already held by a {@link KeyValueCache}, and
 * attention reads the keys and values of all earlier positions from it, so a decode step costs one
 * position and a prompt is just several positions in one call.
 */
public final class Transformer {
    private final ModelWeights weights;
    private final ModelConfig config;
    private final WorkerPool pool;
    private final int maxPositions;
    private final RotaryEmbedding rope;
    private final float epsilon;
    private final float attentionScale;
    private ForwardProfile profile;

    /**
     * @param maxPositions the largest sequence length this instance will see; the RoPE tables are
     *                     built for it once. Must not exceed {@code max_position_embeddings}.
     */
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
        // 1/sqrt(d_k), Vaswani et al. (2017) section 3.2.1.
        this.attentionScale = (float) (1.0 / Math.sqrt(config.headDim()));
    }

    /** Uses the model's own {@code max_position_embeddings} as the position limit. */
    public Transformer(ModelWeights weights, WorkerPool pool) {
        this(weights, pool, weights.config().maxPositionEmbeddings());
    }

    public ModelConfig config() {
        return config;
    }

    public int maxPositions() {
        return maxPositions;
    }

    /** Attaches a timing profile (or null to detach); for measurements only. */
    public void setProfile(ForwardProfile profile) {
        this.profile = profile;
    }

    /** A cache sized for {@code maxPositions} positions of this model. */
    public KeyValueCache newCache(int maxPositions) {
        return new KeyValueCache(config, maxPositions);
    }

    /**
     * Runs a whole sequence from position 0 with a fresh cache and returns the logits of every
     * position, {@code [tokens.length][vocab_size]}.
     */
    public float[][] forward(int[] tokens, ForwardObserver observer) {
        return forward(tokens, new KeyValueCache(config, tokens.length), observer);
    }

    /**
     * Appends {@code tokens} after the {@code cache.length()} positions already in the cache and
     * returns the logits of each new position, {@code [tokens.length][vocab_size]}. An optional
     * observer receives the intermediate results of the new positions under the reference-data
     * names.
     */
    public float[][] forward(int[] tokens, KeyValueCache cache, ForwardObserver observer) {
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

        // Embedding: one row of the embedding matrix per token.
        float[][] hidden = new float[count][];
        for (int i = 0; i < count; i++) {
            hidden[i] = embed(tokens[i]);
        }
        observe(observer, "embed", hidden);

        // Decoder blocks; each block updates the hidden state of every new position in order.
        for (int layer = 0; layer < config.numHiddenLayers(); layer++) {
            for (int i = 0; i < count; i++) {
                decoderBlock(layer, start + i, hidden[i], cache);
            }
            observe(observer, "layer_" + layer, hidden);
        }

        // Final RMSNorm, then logits = h · Eᵀ with the embedding matrix as the tied lm_head.
        float[][] normed = new float[count][config.hiddenSize()];
        for (int i = 0; i < count; i++) {
            Kernels.rmsNorm(hidden[i], weights.finalNorm(), epsilon, normed[i]);
        }
        observe(observer, "final_norm", normed);
        float[][] logits = new float[count][config.vocabSize()];
        for (int i = 0; i < count; i++) {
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

    /** One decoder block at one position, updating {@code x} (the residual stream) in place. */
    private void decoderBlock(int layer, int position, float[] x, KeyValueCache cache) {
        LayerWeights w = weights.layer(layer);
        int hiddenSize = config.hiddenSize();
        int headDim = config.headDim();
        int heads = config.numAttentionHeads();
        int kvHeads = config.numKeyValueHeads();

        // --- Attention sub-layer: h = x + o_proj(Attention(RMSNorm(x))) ---
        float[] normed = new float[hiddenSize];
        Kernels.rmsNorm(x, w.inputNorm(), epsilon, normed);

        // Projections. q has one head_dim slice per query head, k and v one per KV head (GQA).
        float[] q = new float[heads * headDim];
        float[] k = new float[kvHeads * headDim];
        float[] v = new float[kvHeads * headDim];
        matvec(w.q(), normed, q);
        matvec(w.k(), normed, k);
        matvec(w.v(), normed, v);

        // Qwen3 QK-norm (Qwen3 report section 2.1): RMSNorm over each head's query and key, before RoPE.
        if (w.hasQkNorm()) {
            qkNorm(w, q, k);
        }
        // RoPE (RoFormer): rotate each query head and each key head by its position.
        for (int head = 0; head < heads; head++) {
            rope.rotate(q, head * headDim, position);
        }
        for (int kvHead = 0; kvHead < kvHeads; kvHead++) {
            rope.rotate(k, kvHead * headDim, position);
        }

        // The rotated key and the value of this position join the cache before attention reads it.
        for (int kvHead = 0; kvHead < kvHeads; kvHead++) {
            cache.store(layer, kvHead, position, k, kvHead * headDim, v, kvHead * headDim);
        }

        // Causal scaled dot-product attention over positions 0..position, one task per head.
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

        // --- Feed-forward sub-layer: y = h + down(silu(gate(RMSNorm(h))) ⊙ up(RMSNorm(h))) ---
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

    /** Applies RMSNorm with the per-head gains to every query head and every key head. */
    private void qkNorm(LayerWeights w, float[] q, float[] k) {
        int headDim = config.headDim();
        for (int head = 0; head < config.numAttentionHeads(); head++) {
            Kernels.rmsNorm(q, head * headDim, headDim, w.qNorm(), epsilon, q);
        }
        for (int kvHead = 0; kvHead < config.numKeyValueHeads(); kvHead++) {
            Kernels.rmsNorm(k, kvHead * headDim, headDim, w.kNorm(), epsilon, k);
        }
    }

    /**
     * Attention for one query head at one position (Vaswani et al., 2017, sections 3.2.1 and
     * 3.2.3): scores against positions {@code 0..position} of its KV head, scaled by
     * {@code 1/sqrt(head_dim)}, softmax, then the weighted sum of the values. Later positions are
     * never visited, which is the causal mask.
     */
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

    /** {@code y = W x} on the pool, timed when a profile is attached. */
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
