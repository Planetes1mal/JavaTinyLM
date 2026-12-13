package javatinylm.server;

import javatinylm.engine.tokenizer.ChatTemplate.Message;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.springframework.boot.SpringApplication;
import org.springframework.context.ConfigurableApplicationContext;
import tools.jackson.databind.json.JsonMapper;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse.BodyHandlers;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicLong;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

@Timeout(90)
class ChatApiIntegrationTest {
    private static final Message QUESTION = new Message("user", "What is the capital of France? Answer in one word.");
    private static ConfigurableApplicationContext server;
    private static HttpClient client;
    private static JsonMapper json;
    private static URI chat;

    @BeforeAll
    static void start() {
        Path model = Path.of("..", "models", "Qwen3-0.6B").toAbsolutePath().normalize();
        assumeTrue(Files.exists(model.resolve("model.safetensors")), "Run scripts/download-models.sh first");
        server = SpringApplication.run(ServerApplication.class, "--server.port=0",
                "--javatinylm.model-path=" + model, "--javatinylm.max-context=64",
                "--javatinylm.max-active=2", "--javatinylm.queue-capacity=1");
        chat = URI.create("http://127.0.0.1:" + server.getEnvironment().getRequiredProperty("local.server.port") + "/api/chat");
        client = HttpClient.newHttpClient();
        json = server.getBean(JsonMapper.class);
    }

    @AfterAll
    static void stop() {
        if (client != null) client.shutdownNow();
        if (server != null) server.close();
    }

    private static HttpRequest post(List<Message> messages, int limit) {
        return post(json.writeValueAsString(new ChatRequest(messages, limit, 0.0, 0L)));
    }

    private static HttpRequest post(String body) {
        return HttpRequest.newBuilder(chat).timeout(Duration.ofSeconds(30))
                .header("Content-Type", "application/json").header("Accept", "text/event-stream")
                .POST(HttpRequest.BodyPublishers.ofString(body)).build();
    }

    private record Stream(String id, BufferedReader reader) implements AutoCloseable {
        <T> T next(String event, Class<T> type) throws IOException {
            for (String line; (line = reader.readLine()) != null; ) {
                if (!line.startsWith("event:")) continue;
                String name = line.substring(6).strip();
                if (name.equals("stats") && !event.equals("stats")) continue;
                if (name.equals("token") && event.equals("done")) continue;
                assertEquals(event, name);
                String data = reader.readLine();
                assertTrue(data.startsWith("data:"));
                assertEquals("", reader.readLine());
                return json.readValue(data.substring(5), type);
            }
            return fail("Stream ended before " + event);
        }

        @Override public void close() throws IOException { reader.close(); }
    }

    private static Stream open(HttpRequest request) throws Exception {
        var response = client.send(request, BodyHandlers.ofInputStream());
        assertEquals(200, response.statusCode());
        assertTrue(response.headers().firstValue("Content-Type").orElseThrow().startsWith("text/event-stream"));
        return new Stream(response.headers().firstValue("X-Request-Id").orElseThrow(),
                new BufferedReader(new InputStreamReader(response.body(), StandardCharsets.UTF_8)));
    }

    @Test
    void streamsTheSelectedTokenAndBothProbabilitiesWhenRequested() throws Exception {
        var request = new ChatRequest(List.of(QUESTION), 1, 0.95, 42L, 1, 0.9, true);
        try (var stream = open(post(json.writeValueAsString(request)))) {
            var token = stream.next("token", ChatScheduler.Token.class);
            assertEquals(5, token.candidates().size());
            var first = token.candidates().getFirst();
            assertEquals(token.token_id(), first.token_id());
            assertEquals(token.text(), first.text());
            assertEquals(1.0, first.probability());
            assertTrue(first.model_probability() > 0 && first.model_probability() < 1);
            assertEquals(1.0, token.candidates().stream().mapToDouble(Generation.Candidate::probability).sum());
            assertEquals(1, stream.next("done", ChatScheduler.Done.class).generated_tokens());
        }
    }

    @Test
    void reusesOnlyAnExactConversationPrefixAndLimitsIdleMemory() throws Exception {
        var id = UUID.randomUUID();
        var initial = post(List.of(QUESTION), 2);
        var request = HttpRequest.newBuilder(initial, (name, value) -> true).header("X-Conversation-Id", id.toString()).build();
        try (var first = open(request)) {
            assertEquals(0, first.next("stats", ChatScheduler.Stats.class).reused_tokens());
            first.next("done", ChatScheduler.Done.class);
        }
        var history = List.of(QUESTION, new Message("assistant", "Paris"), new Message("user", "In which country?"));
        var follow = post(history, 1);
        ChatScheduler.Token selected;
        try (var warm = open(HttpRequest.newBuilder(follow, (name, value) -> true)
                .header("X-Conversation-Id", id.toString()).build())) {
            var stats = warm.next("stats", ChatScheduler.Stats.class);
            assertTrue(stats.reused_tokens() > 0 && stats.reused_tokens() < stats.prompt_tokens());
            selected = warm.next("token", ChatScheduler.Token.class);
            warm.next("done", ChatScheduler.Done.class);
        }
        try (var cold = open(HttpRequest.newBuilder(follow, (name, value) -> true)
                .header("X-Conversation-Id", UUID.randomUUID().toString()).build())) {
            assertEquals(0, cold.next("stats", ChatScheduler.Stats.class).reused_tokens());
            assertEquals(selected, cold.next("token", ChatScheduler.Token.class));
            cold.next("done", ChatScheduler.Done.class);
        }
        var response = client.send(HttpRequest.newBuilder(chat.resolve("/api/metrics")).GET().build(), BodyHandlers.ofString());
        var metrics = json.readValue(response.body(), ChatApi.Metrics.class);
        assertTrue(metrics.load().reused_tokens() > 0);
        assertTrue(metrics.cache().bytes() > 0);
        assertFalse(response.body().contains(id.toString()));
        assertFalse(response.body().contains("Paris"));

        var session = server.getBean(TurnCache.class).take(id);
        var clock = new AtomicLong();
        var pool = new TurnCache(session.cache().bytes(), Duration.ofSeconds(2), clock::get);
        pool.save(id, session);
        pool.save(UUID.randomUUID(), session);
        assertNull(pool.take(id));
        assertEquals(1, pool.usage().entries());
        clock.set(Duration.ofSeconds(2).toNanos());
        assertEquals(0, pool.usage().bytes());
    }

    @Test
    void rejectsOutOfRangeFiltersBeforeQueuing() throws Exception {
        for (var filter : List.of("\"top_k\":-1", "\"top_k\":1.75", "\"top_k\":999999",
                "\"seed\":3.5", "\"top_p\":0", "\"top_p\":1.1")) {
            var request = post("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]," + filter + "}");
            assertEquals(400, client.send(request, BodyHandlers.discarding()).statusCode());
        }
    }

    @Test
    void continuesAfterThirtyTwoTurnsAndRejectsAnOversizedQuestion() throws Exception {
        var history = new ArrayList<Message>();
        for (int i = 0; i < 32; i++) {
            history.add(new Message("user", "Hi"));
            history.add(new Message("assistant", "Hello!"));
        }
        history.add(QUESTION);
        try (var stream = open(post(history, 1))) {
            var token = stream.next("token", ChatScheduler.Token.class);
            assertEquals(0, token.index());
            assertTrue(token.candidates().isEmpty());
            assertEquals(new ChatScheduler.Done("max_new_tokens", 1), stream.next("done", ChatScheduler.Done.class));
        }
        var tooLong = post(List.of(new Message("user", " hello".repeat(80))), 1);
        var response = client.send(tooLong, BodyHandlers.ofString());
        assertEquals(400, response.statusCode());
        assertTrue(response.body().contains("64-token context"));
    }

    @Test
    void cancellingOneStreamPromotesTheQueueAndLeavesTheOtherStreamRunning() throws Exception {
        var longReply = post(List.of(new Message("user", "Explain what a hash map is in one paragraph.")), 32);
        var shortReply = post(List.of(QUESTION), 4);
        try (var first = open(longReply); var second = open(shortReply); var queued = open(shortReply)) {
            var waiting = queued.next("stats", ChatScheduler.Stats.class);
            assertEquals(queued.id(), waiting.request_id());
            assertEquals(1, waiting.queue_position());
            assertEquals(429, client.send(shortReply, BodyHandlers.discarding()).statusCode());
            assertEquals(0, first.next("token", ChatScheduler.Token.class).index());
            var cancel = HttpRequest.newBuilder(URI.create(chat + "/" + first.id())).DELETE().build();
            assertEquals(204, client.send(cancel, BodyHandlers.discarding()).statusCode());
            var done = first.next("done", ChatScheduler.Done.class);
            assertEquals("cancelled", done.reason());
            assertTrue(done.generated_tokens() >= 1);
            for (var stream : List.of(second, queued)) {
                assertEquals("Paris", stream.next("token", ChatScheduler.Token.class).text());
                assertEquals(1, stream.next("token", ChatScheduler.Token.class).index());
                assertEquals(new ChatScheduler.Done("eos", 2), stream.next("done", ChatScheduler.Done.class));
            }
        }
        var status = HttpRequest.newBuilder(chat.resolve("/api/status")).GET().build();
        var result = client.send(status, BodyHandlers.ofString());
        assertEquals(new ChatScheduler.Status("Qwen3-0.6B", 0, 0), json.readValue(result.body(), ChatScheduler.Status.class));
    }
}
