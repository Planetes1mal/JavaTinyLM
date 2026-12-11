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

    public int length() {
        return length;
    }

    public int[] tokens() {
        return Arrays.copyOf(history, length);
    }

    public KeyValueCache cache() {
        return cache;
    }

    public float[] feed(int[] tokens) {
        return feed(tokens, null);
    }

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

    public float[] step(int token) {
        return feed(new int[]{token}, null);
    }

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
