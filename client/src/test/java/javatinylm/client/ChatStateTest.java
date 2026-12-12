package javatinylm.client;

import javatinylm.engine.json.Json;
import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.*;

class ChatStateTest {
    private static ChatState turn(ChatState state, String question, String answer) {
        state = state.send(question);
        state = state.apply(state.generation(), new ChatEvent.Token(1, 0, answer + ChatState.END_MARKER));
        return state.apply(state.generation(), new ChatEvent.Done("eos", 1));
    }

    @Test
    void serializesRequestSettingsAndParsesOptionalCandidates() {
        var settings = new SamplingSettings(0.95, 20, 0.9, 42, 32);
        var body = ChatClient.requestJson(ChatState.empty().send("Hi").requestMessages(), settings);
        var request = Json.parse(body).asObject();
        assertEquals(20, request.getInt("top_k"));
        assertEquals(0.9, request.getNumber("top_p").doubleValue());
        assertEquals(0.95, request.getNumber("temperature").doubleValue());
        assertEquals(42, request.getLong("seed"));
        assertEquals(32, request.getInt("max_new_tokens"));
        assertTrue(request.getBoolean("include_candidates"));

        var event = ChatEvent.decode(new SseParser.Record("token", """
                {"token_id":42,"index":3,"text":"K","candidates":[
                    {"token_id":42,"text":"K","model_probability":0.7,"probability":1.0}]}
                """));
        var token = assertInstanceOf(ChatEvent.Token.class, event);
        assertEquals(new ChatEvent.Candidate(42, "K", 0.7, 1.0), token.candidates().getFirst());
        var tail = ChatEvent.decode(new SseParser.Record("token", "{\"token_id\":null,\"index\":4,\"text\":\"\"}"));
        assertTrue(assertInstanceOf(ChatEvent.Token.class, tail).candidates().isEmpty());
    }

    @Test
    void followUpKeepsFullTranscriptButSendsOnlyRecentPairs() {
        ChatState state = ChatState.empty();
        for (int i = 1; i <= 32; i++) state = turn(state, "Q" + i, "A" + i);
        state = state.send("Q33");
        var messages = state.requestMessages();
        assertEquals(63, messages.size());
        assertEquals(new Message("user", "Q2"), messages.getFirst());
        assertEquals(new Message("assistant", "A32"), messages.get(61));
        assertEquals(new Message("user", "Q33"), messages.getLast());
        assertEquals("Q1", state.shown().getFirst().text());
        assertEquals(64, state.history().size());
    }

    @Test
    void limitsEncodedBytesWithoutSplittingTurnsOrLosingTheDraft() {
        var state = turn(ChatState.empty(), "old", "汉".repeat(22_000));
        state = turn(state, "recent", "answer").send("next");
        var body = ChatClient.requestJson(state.requestMessages(), SamplingSettings.greedy(8)).getBytes(StandardCharsets.UTF_8);
        assertTrue(body.length <= 65_536);
        var messages = Json.parse(body).asObject().getArray("messages").values();
        assertEquals(3, messages.size());
        assertEquals("recent", messages.getFirst().asObject().getString("content"));
        assertEquals("next", messages.getLast().asObject().getString("content"));
        var failed = state.apply(state.generation(), new ChatEvent.Failure("Prompt too long"));
        assertEquals("next", failed.unsent());
        assertEquals(state.history(), failed.history());
    }
}
