package javatinylm.engine.json;

/** A JSON syntax, type, or conversion error at a zero-based UTF-8 byte offset. */
public final class JsonException extends IllegalArgumentException {
    private final long byteOffset;

    /** Creates an error with its location in the original JSON input. */
    public JsonException(String message, long byteOffset) {
        super(message + " at byte offset " + byteOffset);
        this.byteOffset = byteOffset;
    }

    /** Returns the zero-based UTF-8 byte offset of the offending value or token. */
    public long byteOffset() {
        return byteOffset;
    }
}
