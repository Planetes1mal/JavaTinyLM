package javatinylm.engine.forward;

import java.util.Locale;

/**
 * Wall-clock split of forward passes into matrix-vector products, attention, and everything else
 * (norms, RoPE, SiLU, residual adds, allocation). Attached to a {@link Transformer} for
 * measurements only; the matvec share includes the pool synchronization of each product.
 */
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

    /** Positions processed by the profiled forward calls. */
    public int positions() {
        return positions;
    }

    public void reset() {
        matvecNanos = 0;
        attentionNanos = 0;
        forwardNanos = 0;
        positions = 0;
    }

    /** Percentages of the forward time, e.g. {@code matvec:91.2%/attention:3.1%/other:5.7%}. */
    public String split() {
        if (forwardNanos == 0) {
            return "matvec:-/attention:-/other:-";
        }
        return String.format(Locale.ROOT, "matvec:%.1f%%/attention:%.1f%%/other:%.1f%%",
                100.0 * matvecNanos / forwardNanos, 100.0 * attentionNanos / forwardNanos,
                100.0 * otherNanos() / forwardNanos);
    }
}
