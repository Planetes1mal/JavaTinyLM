package javatinylm.engine.forward;

import javatinylm.engine.kernels.Kernels;
import javatinylm.engine.kernels.RotaryEmbedding;
import javatinylm.engine.model.ModelConfig;
import javatinylm.engine.weights.LayerWeights;
import javatinylm.engine.weights.ModelWeights;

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
 * <p>Each call evaluates the entire sequence. Keys and values live for one decoder layer.
 */
public final class Transformer {
    private final ModelWeights weights;
    private final ModelConfig config;
    private final int maxPositions;
    private final RotaryEmbedding rope;
    private final float epsilon;
    private final float attentionScale;

    /**
     * @param maxPositions the largest sequence length this instance will see; the RoPE tables are
     *                     built for it once. Must not exceed {@code max_position_embeddings}.
     */
    public Transformer(ModelWeights weights, int maxPositions) {
        this.weights = weights;
        this.config = weights.config();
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
    public Transformer(ModelWeights weights) {
        this(weights, weights.config().maxPositionEmbeddings());
    }

    public ModelConfig config() {
        return config;
    }

    public int maxPositions() {
        return maxPositions;
    }

    /** Returns next-token scores at every position of a complete sequence. */
    public float[][] forward(int[] tokens, ForwardObserver observer) {
        int count = tokens.length;
        if (count == 0 || count > maxPositions) {
            throw new IllegalArgumentException("Sequence length must be in [1, " + maxPositions + "]");
        }

        // Embedding: one row of the embedding matrix per token.
        float[][] hidden = new float[count][];
        for (int i = 0; i < count; i++) {
            hidden[i] = embed(tokens[i]);
        }
        observe(observer, "embed", hidden);

        // Causal attention only needs the rows through the current position.
        for (int layer = 0; layer < config.numHiddenLayers(); layer++) {
            float[][] keys = new float[count][];
            float[][] values = new float[count][];
            for (int i = 0; i < count; i++) {
                decoderBlock(layer, i, hidden[i], keys, values);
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
            Kernels.matvec(weights.embedding(), normed[i], logits[i]);
        }
        observe(observer, "logits", logits);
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
    private void decoderBlock(int layer, int position, float[] x, float[][] keys, float[][] values) {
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
        Kernels.matvec(w.q(), normed, q);
        Kernels.matvec(w.k(), normed, k);
        Kernels.matvec(w.v(), normed, v);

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

        keys[position] = k;
        values[position] = v;
        float[] attention = new float[heads * headDim];
        int headsPerKvHead = heads / kvHeads;
        for (int head = 0; head < heads; head++) {
            attendOneHead(position, head, head / headsPerKvHead, q, keys, values, attention);
        }

        float[] projected = new float[hiddenSize];
        Kernels.matvec(w.o(), attention, projected);
        for (int i = 0; i < hiddenSize; i++) {
            x[i] += projected[i];
        }

        // --- Feed-forward sub-layer: y = h + down(silu(gate(RMSNorm(h))) ⊙ up(RMSNorm(h))) ---
        Kernels.rmsNorm(x, w.postAttentionNorm(), epsilon, normed);
        float[] gate = new float[config.intermediateSize()];
        float[] up = new float[config.intermediateSize()];
        Kernels.matvec(w.gate(), normed, gate);
        Kernels.matvec(w.up(), normed, up);
        for (int i = 0; i < gate.length; i++) {
            gate[i] = Kernels.silu(gate[i]) * up[i];
        }
        Kernels.matvec(w.down(), gate, projected);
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
    private void attendOneHead(int position, int head, int kvHead, float[] q,
                               float[][] keys, float[][] values, float[] out) {
        int headDim = config.headDim();
        int offset = kvHead * headDim;
        int visible = position + 1;
        float[] scores = new float[visible];
        for (int j = 0; j < visible; j++) {
            scores[j] = Kernels.dot(q, head * headDim, keys[j], offset, headDim) * attentionScale;
        }
        Kernels.softmaxInPlace(scores, visible);
        int base = head * headDim;
        for (int j = 0; j < visible; j++) {
            float weight = scores[j];
            for (int d = 0; d < headDim; d++) {
                out[base + d] += weight * values[j][offset + d];
            }
        }
    }

    private static void observe(ForwardObserver observer, String name, float[][] values) {
        if (observer != null) {
            observer.observe(name, values);
        }
    }
}
