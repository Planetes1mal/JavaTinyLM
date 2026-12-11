package javatinylm.engine.forward;

import java.util.Locale;

public final class ForwardProfile {
    private long matvecNanos;
    private long attentionNanos;
    private long forwardNanos;
    private int positions;

    void addMatvec(long nanos) {
        matvecNanos += nanos;
    }

    void addAttention(long nanos) {
        attentionNanos += nanos;
    }

    void addForward(long nanos, int count) {
        forwardNanos += nanos;
        positions += count;
    }

    public long matvecNanos() {
        return matvecNanos;
    }

    public long attentionNanos() {
        return attentionNanos;
    }

    public long forwardNanos() {
        return forwardNanos;
    }

    public long otherNanos() {
        return forwardNanos - matvecNanos - attentionNanos;
    }

    public int positions() {
        return positions;
    }

    public void reset() {
        matvecNanos = 0;
        attentionNanos = 0;
        forwardNanos = 0;
        positions = 0;
    }

    public String split() {
        if (forwardNanos == 0) {
            return "matvec:-/attention:-/other:-";
        }
        return String.format(Locale.ROOT, "matvec:%.1f%%/attention:%.1f%%/other:%.1f%%",
                100.0 * matvecNanos / forwardNanos, 100.0 * attentionNanos / forwardNanos,
                100.0 * otherNanos() / forwardNanos);
    }
}
