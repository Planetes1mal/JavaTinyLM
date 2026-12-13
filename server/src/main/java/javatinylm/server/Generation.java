package javatinylm.server;

import java.util.List;

interface Generation extends AutoCloseable {
    record Candidate(int token_id, String text, double model_probability, double probability) { }
    record Step(Integer tokenId, String text, String reason, List<Candidate> candidates) {
        Step(Integer tokenId, String text, String reason) {
            this(tokenId, text, reason, List.of());
        }
    }
    Step advance();
    default int promptTokens() { return 0; }
    default int reusedTokens() { return 0; }
    default long cacheBytes() { return 0; }
    default void retain() { }
    String finish();
    @Override void close();
}
