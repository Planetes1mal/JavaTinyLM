package javatinylm.engine.weights;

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

    public boolean hasQkNorm() {
        return qNorm != null;
    }
}
