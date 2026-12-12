package javatinylm.server;

import javatinylm.engine.tokenizer.ChatTemplate;
import javatinylm.engine.tokenizer.ChatTemplate.Message;
import javatinylm.engine.tokenizer.Tokenizer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class ChatRequestTest {
    private static final Message SYSTEM = new Message("system", "Keep it short.");
    private static final Message QUESTION = new Message("user", "What is my name?");
    private static Tokenizer tokenizer;
    private static ChatTemplate template;

    @BeforeAll
    static void load() throws IOException {
        var model = Path.of("..", "models", "Qwen3-0.6B");
        tokenizer = Tokenizer.load(model.resolve("tokenizer.json"));
        template = ChatTemplate.load(model);
    }

    @Test
    void reservesAnswerSpaceAndKeepsTheSystemMessageAndMostRecentCompleteTurn() {
        var name = new Message("user", "My name is Lee.");
        var reply = new Message("assistant", "Hi Lee.");
        var messages = List.of(SYSTEM, new Message("user", "Hi"), new Message("assistant", "Hello"),
                name, reply, QUESTION);
        var request = new ChatRequest(messages, 16, null, null);
        int[] all = template.encode(tokenizer, messages, true);
        int[] recent = template.encode(tokenizer, List.of(SYSTEM, name, reply, QUESTION), true);
        assertArrayEquals(all, request.prompt(template, tokenizer, all.length + 16));
        assertArrayEquals(recent, request.prompt(template, tokenizer, all.length + 15));
        assertArrayEquals(recent, request.prompt(template, tokenizer, recent.length + 16));
        assertEquals(messages, request.messages());
    }

    @Test
    void neverShortensTheCurrentQuestionOrDiscardsTheSystemInstruction() {
        var messages = List.of(SYSTEM, new Message("user", "old"), new Message("assistant", "x".repeat(16_384)), QUESTION);
        var request = new ChatRequest(messages, 16, null, null);
        int[] required = template.encode(tokenizer, List.of(SYSTEM, QUESTION), true);
        assertArrayEquals(required, request.prompt(template, tokenizer, 2048));
        assertArrayEquals(required, request.prompt(template, tokenizer, required.length + 1));
        assertThrows(IllegalArgumentException.class, () -> request.prompt(template, tokenizer, required.length));
    }
}
