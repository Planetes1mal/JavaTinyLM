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

    public int reusePrefix(InferenceSession previous, int[] prompt) {
        if (previous.transformer != transformer || previous.cache == null || cache == null)
            throw new IllegalArgumentException("Both sessions must cache the same transformer");
        if (prompt.length == 0 || prompt.length > maxContext)
            throw new IllegalArgumentException("Prompt must fit the new session");
        acquire();
        try {
            if (length != 0) throw new IllegalStateException("Prefix reuse requires a fresh session");
            previous.acquire();
            try {
                int limit = Math.min(previous.length, prompt.length - 1);
                int matched = 0;
                while (matched < limit && previous.history[matched] == prompt[matched]) matched++;
                if (matched > 0) {
                    cache.copyPrefix(previous.cache, matched);
                    System.arraycopy(prompt, 0, history, 0, matched);
                    length = matched;
                }
                return matched;
            } finally {
                previous.busy.set(false);
            }
        } finally {
            busy.set(false);
        }
    }

    public float[] feed(int[] tokens) {
        return feed(tokens, null);
    }

    public float[] feed(int[] tokens, ForwardObserver observer) {
        float[][] logits = advance(tokens, observer, true);
        return logits[logits.length - 1];
    }

    public void prefill(int token) {
        advance(new int[]{token}, null, false);
    }

    private float[][] advance(int[] tokens, ForwardObserver observer, boolean predict) {
        if (tokens.length == 0) {
            throw new IllegalArgumentException("At least one token is required");
        }
        acquire();
        try {
            if (length + tokens.length > maxContext) {
                throw new IllegalStateException("Context of " + maxContext + " is full: " + length + " held, " + tokens.length + " more requested");
            }
            int[] input = tokens;
            KeyValueCache target = cache;
            if (target == null) {
                input = Arrays.copyOf(history, length + tokens.length);
                System.arraycopy(tokens, 0, input, length, tokens.length);
                target = transformer.newCache(input.length);
            }
            int outputs = observer != null ? input.length : predict ? 1 : 0;
            float[][] logits = transformer.forward(input, target, observer, outputs);
            System.arraycopy(tokens, 0, history, length, tokens.length);
            length += tokens.length;
            return logits;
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
