package javatinylm.engine.forward;

import javatinylm.engine.model.ModelConfig;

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

    public int length() {
        return length;
    }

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

    public float[] keys(int layer, int kvHead) {
        return keys[layer][kvHead];
    }

    public float[] values(int layer, int kvHead) {
        return values[layer][kvHead];
    }

    public void clear() {
        length = 0;
    }

    void copyPrefix(KeyValueCache source, int positions) {
        int size = positions * headDim;
        for (int layer = 0; layer < layers; layer++) {
            for (int head = 0; head < kvHeads; head++) {
                System.arraycopy(source.keys[layer][head], 0, keys[layer][head], 0, size);
                System.arraycopy(source.values[layer][head], 0, values[layer][head], 0, size);
            }
        }
        length = positions;
    }

    public long bytes() {
        return bytesPerPosition(layers, kvHeads, headDim) * maxPositions;
    }

    public static long bytesPerPosition(ModelConfig config) {
        return bytesPerPosition(config.numHiddenLayers(), config.numKeyValueHeads(), config.headDim());
    }

    private static long bytesPerPosition(int layers, int kvHeads, int headDim) {
        return 2L * layers * kvHeads * headDim * Float.BYTES;
    }
}
