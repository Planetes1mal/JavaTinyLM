package javatinylm.engine.tokenizer;

import java.util.Objects;

/** Per-generation UTF-8 decoder; a stream has one owner while its Tokenizer can be shared. */
public final class StreamingDecoder {
    private final Tokenizer tokenizer;
    private final Utf8Decoder utf8 = new Utf8Decoder();
    private boolean finished;

    /** Starts an independent decode stream for the immutable tokenizer. */
    public StreamingDecoder(Tokenizer tokenizer) {
        this.tokenizer = Objects.requireNonNull(tokenizer);
    }

    /** Returns completed characters, retaining at most three bytes of an incomplete UTF-8 prefix. */
    public String push(int tokenId) {
        if (finished) throw new IllegalStateException("Decoder is finished");
        return utf8.push(tokenizer.bytes(tokenId), false);
    }

    /** Flushes any incomplete prefix using replacement characters; repeated finish calls return empty. */
    public String finish() {
        if (finished) return "";
        finished = true;
        return utf8.push(new byte[0], true);
    }
}
