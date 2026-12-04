package javatinylm.client;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonException;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.json.JsonString;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.ConnectException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpConnectTimeoutException;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.function.Consumer;

/**
 * Sends chat requests with java.net.http and reads each SSE response on its own virtual thread.
 * Events go to a listener on that background thread; this class never touches JavaFX.
 */
final class ChatClient {
    private final HttpClient http = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(3)).build();

    void start(List<Message> messages, int maxNewTokens, Consumer<ChatEvent> listener) {
        var request = HttpRequest.newBuilder(URI.create("http://127.0.0.1:8080/api/chat"))
                .header("Content-Type", "application/json").header("Accept", "text/event-stream")
                .POST(HttpRequest.BodyPublishers.ofString(requestJson(messages, maxNewTokens))).build();
        Thread.ofVirtual().name("sse-reader").start(() -> read(request, listener));
    }

    private void read(HttpRequest request, Consumer<ChatEvent> listener) {
        try {
            var result = http.send(request, HttpResponse.BodyHandlers.ofInputStream());
            try (var in = result.body()) {
                if (result.statusCode() != 200) {
                    listener.accept(new ChatEvent.Failure(rejection(result.statusCode(), in)));
                    return;
                }
                listener.accept(new ChatEvent.Started());
                var reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8));
                var parser = new SseParser();
                for (String line; (line = reader.readLine()) != null; ) {
                    var record = parser.line(line);
                    var event = record == null ? null : ChatEvent.decode(record);
                    if (event != null) {
                        listener.accept(event);
                        if (ChatEvent.terminal(event)) return;
                    }
                }
                listener.accept(new ChatEvent.Failure("Response interrupted before completion"));
            }
        } catch (IOException | JsonException exception) {
            listener.accept(new ChatEvent.Failure(describe(exception)));
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            listener.accept(new ChatEvent.Failure("Request interrupted"));
        }
    }

    /** Writes the request body; temperature 0 selects greedy decoding, so answers are reproducible. */
    static String requestJson(List<Message> messages, int maxNewTokens) {
        var json = new StringBuilder("{\"messages\":[");
        for (int i = 0; i < messages.size(); i++) {
            Message message = messages.get(i);
            json.append(i == 0 ? "" : ",").append("{\"role\":").append(quote(message.role()))
                    .append(",\"content\":").append(quote(message.content())).append('}');
        }
        return json.append("],\"max_new_tokens\":").append(maxNewTokens)
                .append(",\"temperature\":0,\"seed\":0}").toString();
    }

    static String quote(String text) {
        var out = new StringBuilder("\"");
        for (char c : text.toCharArray()) {
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> out.append(c < 0x20 ? "\\u%04x".formatted((int) c) : String.valueOf(c));
            }
        }
        return out.append('"').toString();
    }

    private static String describe(Throwable cause) {
        if (cause instanceof ConnectException || cause instanceof HttpConnectTimeoutException) {
            return "Server unavailable. Start it with scripts/run-server.sh.";
        }
        return "Request failed: " + (cause.getMessage() == null ? cause.getClass().getSimpleName() : cause.getMessage());
    }

    private static String rejection(int status, InputStream in) throws IOException {
        String text = new String(in.readNBytes(4096), StandardCharsets.UTF_8);
        try {
            if (Json.parse(text) instanceof JsonObject o && o.members().get("message") instanceof JsonString message) {
                text = message.value();
            }
        } catch (JsonException ignored) {
            // A non-JSON body is shown as it is.
        }
        return "Server rejected the request (HTTP " + status + "): " + text.strip();
    }
}
