package javatinylm.engine.json;

/** A parsed JSON value, including its position in the original UTF-8 input. */
public sealed interface JsonValue permits JsonObject, JsonArray, JsonString,
        JsonNumber, JsonBoolean, JsonNull {
    /** Returns the value's zero-based UTF-8 byte offset. */
    long byteOffset();

    /** Returns this object, or throws a located type error. */
    default JsonObject asObject() {
        if (this instanceof JsonObject object) {
            return object;
        }
        throw new JsonException("Expected object", byteOffset());
    }

    /** Returns this array, or throws a located type error. */
    default JsonArray asArray() {
        if (this instanceof JsonArray array) {
            return array;
        }
        throw new JsonException("Expected array", byteOffset());
    }
}
