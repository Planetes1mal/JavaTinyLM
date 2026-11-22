package javatinylm.engine.forward;

import java.util.Arrays;

/** One conversation, evaluated from its complete token history on each step. */
public final class InferenceSession {
    private final Transformer transformer;
    private final int maxContext;
    private int[] history = new int[0];

    public InferenceSession(Transformer transformer, int maxContext) {
        if (maxContext < 1 || maxContext > transformer.maxPositions()) {
            throw new IllegalArgumentException("Invalid context length: " + maxContext);
        }
        this.transformer = transformer;
        this.maxContext = maxContext;
    }

    public int length() {
        return history.length;
    }

    public int maxContext() {
        return maxContext;
    }

    public int[] tokens() {
        return history.clone();
    }

    /** Appends tokens and returns scores for the next token. */
    public float[] feed(int[] tokens) {
        if (tokens.length == 0) {
            throw new IllegalArgumentException("At least one token is required");
        }
        if (tokens.length > maxContext - history.length) {
            throw new IllegalStateException("Context of " + maxContext + " tokens is full");
        }
        int[] sequence = Arrays.copyOf(history, history.length + tokens.length);
        System.arraycopy(tokens, 0, sequence, history.length, tokens.length);
        float[][] logits = transformer.forward(sequence, null);
        history = sequence;
        return logits[logits.length - 1];
    }

    public float[] step(int token) {
        return feed(new int[]{token});
    }

    public void reset() {
        history = new int[0];
    }
}
