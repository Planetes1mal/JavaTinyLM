package javatinylm.engine.json;

/** A JSON boolean and its location. */
public record JsonBoolean(boolean value, long byteOffset) implements JsonValue { }
