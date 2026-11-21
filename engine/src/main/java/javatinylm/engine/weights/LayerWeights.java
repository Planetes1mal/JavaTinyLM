package javatinylm.engine.weights;

/**
 * The weights of one decoder block, named after the checkpoint tensors.
 *
 * <p>{@code qNorm} and {@code kNorm} are the Qwen3 QK-norm gains of length head_dim; they are null
 * for Llama, whose blocks have no QK-norm.
 */
public record LayerWeights(
        WeightVector inputNorm,
        WeightMatrix q,
        WeightMatrix k,
        WeightMatrix v,
        WeightMatrix o,
        WeightVector qNorm,
        WeightVector kNorm,
        WeightVector postAttentionNorm,
        WeightMatrix gate,
        WeightMatrix up,
        WeightMatrix down) {

    /** True when this block applies QK-norm (Qwen3). */
    public boolean hasQkNorm() {
        return qNorm != null;
    }
}
