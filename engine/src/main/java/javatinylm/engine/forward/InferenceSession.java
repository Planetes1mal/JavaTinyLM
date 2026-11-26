package javatinylm.engine.forward;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicBoolean;

public final class InferenceSession {
    private final Transformer transformer;
    private final KeyValueCache cache;
    private final int maxContext;
    private final int[] history;
    private final AtomicBoolean busy = new AtomicBoolean();
    private int length;

    /** Opens a session with KV caching enabled. */
    public InferenceSession(Transformer transformer, int maxContext) {
        this(transformer, true, maxContext);
    }

    /**
     * @param maxContext the largest number of positions this session may hold, including the
     *                   prompt; the cache, when enabled, is allocated for exactly this many
     */
    public InferenceSession(Transformer transformer, boolean useKvCache, int maxContext) {
        if (maxContext < 1 || maxContext > transformer.maxPositions()) {
            throw new IllegalArgumentException("maxContext must be in [1, " + transformer.maxPositions() + "], got " + maxContext);
        }
        this.transformer = transformer;
        this.maxContext = maxContext;
        this.cache = useKvCache ? transformer.newCache(maxContext) : null;
        this.history = new int[maxContext];
    }

    public boolean kvCacheEnabled() {
        return cache != null;
    }

    public int maxContext() {
        return maxContext;
    }

    /** Positions consumed so far. */
    public int length() {
        return length;
    }

    /** The tokens consumed so far, in order. */
    public int[] tokens() {
        return Arrays.copyOf(history, length);
    }

    /** The cache, or null when disabled; exposed for size reporting. */
    public KeyValueCache cache() {
        return cache;
    }

    /** Appends {@code tokens} to the sequence and returns the logits that predict the next token. */
    public float[] feed(int[] tokens) {
        return feed(tokens, null);
    }

    /**
     * Appends {@code tokens} and returns the logits that predict the next token; an optional
     * observer sees the forward pass that runs (only the new positions when the cache is on).
     */
    public float[] feed(int[] tokens, ForwardObserver observer) {
        if (tokens.length == 0) {
            throw new IllegalArgumentException("At least one token is required");
        }
        acquire();
        try {
            if (length + tokens.length > maxContext) {
                throw new IllegalStateException("Context of " + maxContext + " is full: " + length + " held, " + tokens.length + " more requested");
            }
            float[][] logits;
            if (cache != null) {
                logits = transformer.forward(tokens, cache, observer);
            } else {
                int[] whole = Arrays.copyOf(history, length + tokens.length);
                System.arraycopy(tokens, 0, whole, length, tokens.length);
                logits = transformer.forward(whole, observer);
            }
            System.arraycopy(tokens, 0, history, length, tokens.length);
            length += tokens.length;
            return logits[logits.length - 1];
        } finally {
            busy.set(false);
        }
    }

    /** Appends one token and returns the logits that predict the one after it. */
    public float[] step(int token) {
        return feed(new int[]{token}, null);
    }

    /** Starts over with an empty sequence; the cache's arrays are reused. */
    public void reset() {
        acquire();
        try {
            length = 0;
            if (cache != null) {
                cache.clear();
            }
        } finally {
            busy.set(false);
        }
    }

    private void acquire() {
        if (!busy.compareAndSet(false, true)) {
            throw new IllegalStateException("InferenceSession is already in use by another thread; one session serves one sequence at a time");
        }
    }
}
