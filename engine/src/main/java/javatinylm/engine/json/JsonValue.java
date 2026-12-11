package javatinylm.engine.json;

public sealed interface JsonValue permits JsonObject, JsonArray, JsonString,
        JsonNumber, JsonBoolean, JsonNull {
    long byteOffset();

    default JsonObject asObject() {
        if (this instanceof JsonObject object) {
            return object;
        }
        throw new JsonException("Expected object", byteOffset());
    }

    default JsonArray asArray() {
        if (this instanceof JsonArray array) {
            return array;
        }
        throw new JsonException("Expected array", byteOffset());
    }
}
