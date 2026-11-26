package javatinylm.engine.forward;

import javatinylm.engine.model.ModelConfig;

/**
 * The keys and values of every position seen so far, per layer and KV head, in FP32.
 *
 * <p>Layout per layer: {@code [kv head][position][head_dim]}, stored as one flat array per KV
 * head so that position {@code p} occupies {@code [p·head_dim, (p+1)·head_dim)}. Attention at
 * position {@code t} reads positions {@code 0..t} of the same layer; in GQA several query heads
 * share one KV head (Ainslie et al., 2023, section 2.2).
 *
 * <p>The arrays are allocated once for {@code maxPositions} and kept across forward calls: a
 * decode step appends one position and attends over everything stored before it, so earlier
 * positions are never recomputed. {@link #clear()} rewinds the cache for a new sequence.
 */
public final class KeyValueCache {
    private final int layers;
    private final int kvHeads;
    private final int headDim;
    private final int maxPositions;
    private final float[][][] keys;
    private final float[][][] values;
    private int length;

    public KeyValueCache(ModelConfig config, int maxPositions) {
        if (maxPositions < 1) {
            throw new IllegalArgumentException("maxPositions must be positive, got " + maxPositions);
        }
        this.layers = config.numHiddenLayers();
        this.kvHeads = config.numKeyValueHeads();
        this.headDim = config.headDim();
        this.maxPositions = maxPositions;
        this.keys = new float[layers][kvHeads][maxPositions * headDim];
        this.values = new float[layers][kvHeads][maxPositions * headDim];
    }

    public int maxPositions() {
        return maxPositions;
    }

    public int headDim() {
        return headDim;
    }

    /** Number of positions stored so far; the next position to append is {@code length()}. */
    public int length() {
        return length;
    }

    /**
     * Stores one head's key and value vectors for {@code position}. Positions are appended in
     * order; a layer may rewrite a position that a previous layer already appended.
     */
    public void store(int layer, int kvHead, int position, float[] key, int keyOffset, float[] value, int valueOffset) {
        if (position < 0 || position >= maxPositions) {
            throw new IndexOutOfBoundsException("position " + position + " is outside the cache of " + maxPositions);
        }
        if (position > length) {
            throw new IllegalStateException("position " + position + " would leave a gap after " + length + " stored positions");
        }
        System.arraycopy(key, keyOffset, keys[layer][kvHead], position * headDim, headDim);
        System.arraycopy(value, valueOffset, values[layer][kvHead], position * headDim, headDim);
        length = Math.max(length, position + 1);
    }

    /** The flat key array of one layer and KV head; position {@code p} starts at {@code p · head_dim}. */
    public float[] keys(int layer, int kvHead) {
        return keys[layer][kvHead];
    }

    /** The flat value array of one layer and KV head. */
    public float[] values(int layer, int kvHead) {
        return values[layer][kvHead];
    }

    /** Forgets every position without releasing the arrays. */
    public void clear() {
        length = 0;
    }

    /** Bytes held by the key and value arrays. */
    public long bytes() {
        return bytesPerPosition(layers, kvHeads, headDim) * maxPositions;
    }

    /** Bytes one position costs for a model: {@code 2 · layers · kv_heads · head_dim · 4}. */
    public static long bytesPerPosition(ModelConfig config) {
        return bytesPerPosition(config.numHiddenLayers(), config.numKeyValueHeads(), config.headDim());
    }

    private static long bytesPerPosition(int layers, int kvHeads, int headDim) {
        return 2L * layers * kvHeads * headDim * Float.BYTES;
    }
}
