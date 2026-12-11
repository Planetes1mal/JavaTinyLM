package javatinylm.engine.json;

public final class JsonException extends IllegalArgumentException {
    private final long byteOffset;

    public JsonException(String message, long byteOffset) {
        super(message + " at byte offset " + byteOffset);
        this.byteOffset = byteOffset;
    }

    public long byteOffset() {
        return byteOffset;
    }
}
