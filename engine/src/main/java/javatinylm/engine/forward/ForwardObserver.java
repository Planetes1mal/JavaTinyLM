package javatinylm.engine.forward;

@FunctionalInterface
public interface ForwardObserver {
    void observe(String name, float[][] values);
}
