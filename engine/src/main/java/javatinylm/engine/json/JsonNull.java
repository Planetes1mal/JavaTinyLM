package javatinylm.engine.json;

/** JSON null, distinct from a missing Java value. */
public record JsonNull(long byteOffset) implements JsonValue { }
