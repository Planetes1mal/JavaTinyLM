package javatinylm.engine.forward;

/**
 * Receives intermediate results of a forward pass under the reference-data names: {@code embed},
 * {@code layer_<i>}, {@code final_norm} and {@code logits}.
 *
 * <p>The arrays are the live buffers of the forward pass, indexed {@code [position][element]};
 * an observer that keeps them must copy them. When no observer is attached nothing is copied or
 * computed for it.
 */
@FunctionalInterface
public interface ForwardObserver {
    void observe(String name, float[][] values);
}
