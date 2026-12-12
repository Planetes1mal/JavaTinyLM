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
        var body = ChatClient.requestJson(state.requestMessages(), 8).getBytes(StandardCharsets.UTF_8);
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
