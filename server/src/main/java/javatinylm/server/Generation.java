package javatinylm.server;

/** Scheduler seam: one advance performs at most one forward pass, including prefill. */
interface Generation extends AutoCloseable {
    record Step(Integer tokenId, String text, String reason) { }
    Step advance();
    String finish();
    @Override void close();
}
