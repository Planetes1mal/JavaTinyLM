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
import java.util.UUID;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

final class ChatClient {
    private final String conversation = UUID.randomUUID().toString();
    private final HttpClient http = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .connectTimeout(Duration.ofSeconds(3)).build();

    private static URI base(String endpoint) {
        URI base = URI.create(endpoint.strip());
        if (!("http".equals(base.getScheme()) || "https".equals(base.getScheme())) || base.getHost() == null) {
            throw new IllegalArgumentException("Endpoint must look like http://127.0.0.1:8080");
        }
        return base;
    }

    CompletableFuture<JsonObject> metrics(String endpoint) {
        var request = HttpRequest.newBuilder(base(endpoint).resolve("/api/metrics"))
                .timeout(Duration.ofSeconds(3)).GET().build();
        return http.sendAsync(request, HttpResponse.BodyHandlers.ofByteArray()).thenApply(result -> {
            if (result.statusCode() != 200) throw new IllegalStateException("HTTP " + result.statusCode());
            return Json.parse(result.body()).asObject();
        });
    }

    Call start(String endpoint, List<Message> messages, SamplingSettings settings, Consumer<ChatEvent> listener) {
        URI base = base(endpoint);
        HttpRequest request = HttpRequest.newBuilder(base.resolve("/api/chat"))
                .header("X-Conversation-Id", conversation)
                .header("Content-Type", "application/json").header("Accept", "text/event-stream")
                .POST(HttpRequest.BodyPublishers.ofString(requestJson(messages, settings))).build();
        var call = new Call(base, http.sendAsync(request, HttpResponse.BodyHandlers.ofInputStream()), listener);
        Thread.ofVirtual().name("sse-reader").start(call::read);
        return call;
    }

    final class Call {
        private final URI base;
        private final CompletableFuture<HttpResponse<InputStream>> response;
        private final Consumer<ChatEvent> listener;
        private final AtomicBoolean stopped = new AtomicBoolean();
        private final AtomicBoolean cancelSent = new AtomicBoolean();
        private volatile String requestId;
        private volatile InputStream body;

        private Call(URI base, CompletableFuture<HttpResponse<InputStream>> response, Consumer<ChatEvent> listener) {
            this.base = base;
            this.response = response;
            this.listener = listener;
        }

        CompletableFuture<Void> stop() {
            if (!stopped.compareAndSet(false, true)) {
                return CompletableFuture.completedFuture(null);
            }
            response.cancel(true);
            return sendCancel().whenComplete((ignored, error) -> close(body));
        }

        private void read() {
            HttpResponse<InputStream> result;
            try {
                result = response.get();
            } catch (CancellationException | InterruptedException exception) {
                return;
            } catch (ExecutionException exception) {
                emit(new ChatEvent.Failure(describe(exception.getCause())));
                return;
            }
            try (InputStream in = result.body()) {
                body = in;
                if (result.statusCode() != 200) {
                    emit(new ChatEvent.Failure(rejection(result.statusCode(), in)));
                    return;
                }
                requestId = result.headers().firstValue("X-Request-Id").orElse(null);
                if (stopped.get()) {
                    sendCancel().join();
                    return;
                }
                emit(new ChatEvent.Started(requestId));
                var reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8));
                var parser = new SseParser();
                for (String line; (line = reader.readLine()) != null; ) {
                    SseParser.Record record = parser.line(line);
                    ChatEvent event = record == null ? null : ChatEvent.decode(record);
                    if (event != null) {
                        emit(event);
                        if (ChatEvent.terminal(event)) {
                            return;
                        }
                    }
                }
                emit(new ChatEvent.Failure("Response interrupted: the server closed the stream before it finished"));
            } catch (IOException exception) {
                emit(new ChatEvent.Failure("Response interrupted: " + exception.getMessage()));
            } catch (JsonException exception) {
                emit(new ChatEvent.Failure("Malformed server event: " + exception.getMessage()));
                sendCancel();
            }
        }

        private void emit(ChatEvent event) {
            if (!stopped.get()) {
                listener.accept(event);
            }
        }

        private CompletableFuture<Void> sendCancel() {
            String id = requestId;
            if (id == null || !cancelSent.compareAndSet(false, true)) {
                return CompletableFuture.completedFuture(null);
            }
            HttpRequest delete = HttpRequest.newBuilder(base.resolve("/api/chat/" + id))
                    .timeout(Duration.ofSeconds(2)).DELETE().build();
            return http.sendAsync(delete, HttpResponse.BodyHandlers.discarding()).handle((ignored, error) -> null);
        }
    }

    static String requestJson(List<Message> messages, SamplingSettings settings) {
        String json = encodeRequest(messages, settings);
        while (messages.size() >= 3 && json.getBytes(StandardCharsets.UTF_8).length > 65_536) {
            messages = messages.subList(2, messages.size());
            json = encodeRequest(messages, settings);
        }
        return json;
    }

    private static String encodeRequest(List<Message> messages, SamplingSettings settings) {
        var json = new StringBuilder("{\"messages\":[");
        for (int i = 0; i < messages.size(); i++) {
            Message message = messages.get(i);
            json.append(i == 0 ? "" : ",").append("{\"role\":").append(quote(message.role()))
                    .append(",\"content\":").append(quote(message.content())).append('}');
        }
        return json.append("],\"max_new_tokens\":").append(settings.maxTokens())
                .append(",\"temperature\":").append(settings.temperature())
                .append(",\"top_k\":").append(settings.topK())
                .append(",\"top_p\":").append(settings.topP())
                .append(",\"seed\":").append(settings.seed())
                .append(",\"include_candidates\":true}").toString();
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
            return "Server unavailable. Start it with scripts/run-server.sh and check the endpoint.";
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
        }
        return "Server rejected the request (HTTP " + status + "): " + text.strip();
    }

    private static void close(InputStream in) {
        if (in != null) {
            try {
                in.close();
            } catch (IOException ignored) {
            }
        }
    }
}
