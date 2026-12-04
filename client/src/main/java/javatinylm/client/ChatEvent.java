package javatinylm.client;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonException;
import javatinylm.engine.json.JsonObject;

/** Immutable events of one chat request: streamed text, completion and client-side outcomes. */
sealed interface ChatEvent {
    record Started() implements ChatEvent { }
    record Token(String text) implements ChatEvent { }

    /** Normal end of the stream: eos, max_new_tokens, context_full or cancelled. */
    record Done(String reason, int generatedTokens) implements ChatEvent { }

    /** An SSE error event sent by the server. */
    record ServerError(String message) implements ChatEvent { }

    /** A client-side failure: server unavailable, HTTP rejection, or interrupted stream. */
    record Failure(String message) implements ChatEvent { }

    static ChatEvent decode(SseParser.Record record) {
        return switch (record.event()) {
            case "token" -> new Token(object(record.data()).getString("text"));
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
