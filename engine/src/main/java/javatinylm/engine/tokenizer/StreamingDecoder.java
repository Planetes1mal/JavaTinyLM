package javatinylm.engine.tokenizer;

import java.util.Objects;

public final class StreamingDecoder {
    private final Tokenizer tokenizer;
    private final Utf8Decoder utf8 = new Utf8Decoder();
    private boolean finished;

    public StreamingDecoder(Tokenizer tokenizer) {
        this.tokenizer = Objects.requireNonNull(tokenizer);
    }

    public String push(int tokenId) {
        if (finished) throw new IllegalStateException("Decoder is finished");
        return utf8.push(tokenizer.bytes(tokenId), false);
    }

    public String finish() {
        if (finished) return "";
        finished = true;
        return utf8.push(new byte[0], true);
    }
}
