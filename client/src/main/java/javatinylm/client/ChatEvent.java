package javatinylm.client;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonException;
import javatinylm.engine.json.JsonNumber;
import javatinylm.engine.json.JsonObject;

/** Immutable events of one chat request: the four SSE event types plus client-side outcomes. */
sealed interface ChatEvent {
    /** Response headers arrived; the identifier is used for DELETE on Stop. */
    record Started(String requestId) implements ChatEvent { }

    /** A text piece; a null token ID marks the final UTF-8 flush, which is not a sampled token. */
    record Token(Integer tokenId, int index, String text) implements ChatEvent { }

    /** Server statistics; first-token latency stays null until the first sampled token. */
    record Stats(String requestId, Double firstTokenMs, double tokensPerSecond, int queuePosition,
                 int generatedTokens) implements ChatEvent { }

    /** Normal end of the stream: eos, max_new_tokens, context_full or cancelled. */
    record Done(String reason, int generatedTokens) implements ChatEvent { }

    /** An SSE error event sent by the server. */
    record ServerError(String message) implements ChatEvent { }

    /** A client-side failure: server unavailable, HTTP rejection, or interrupted stream. */
    record Failure(String message) implements ChatEvent { }

    static ChatEvent decode(SseParser.Record record) {
        return switch (record.event()) {
            case "token" -> {
                JsonObject o = object(record.data());
                yield new Token(o.get("token_id") instanceof JsonNumber id ? id.intValueExact() : null,
                        o.getInt("index"), o.getString("text"));
            }
            case "stats" -> {
                JsonObject o = object(record.data());
                yield new Stats(o.getString("request_id"),
                        o.get("first_token_ms") instanceof JsonNumber ms ? ms.doubleValue() : null,
                        o.getNumber("tokens_per_second").doubleValue(), o.getInt("queue_position"),
                        o.getInt("generated_tokens"));
            }
            case "done" -> {
                JsonObject o = object(record.data());
                yield new Done(o.getString("reason"), o.getInt("generated_tokens"));
            }
            case "error" -> new ServerError(object(record.data()).getString("message"));
            default -> null;
        };
    }

    /** Returns true for events after which the request is over. */
    static boolean terminal(ChatEvent event) {
        return event instanceof Done || event instanceof ServerError || event instanceof Failure;
    }

    private static JsonObject object(String data) {
        if (Json.parse(data) instanceof JsonObject object) {
            return object;
        }
        throw new JsonException("Event data must be a JSON object", 0);
    }
}
