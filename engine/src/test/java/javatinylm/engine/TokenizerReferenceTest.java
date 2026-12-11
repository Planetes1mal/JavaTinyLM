package javatinylm.engine;

import javatinylm.engine.json.JsonObject;
import javatinylm.engine.tokenizer.ChatTemplate;
import javatinylm.engine.tokenizer.Tokenizer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class TokenizerReferenceTest {
    private static JsonObject reference;
    private static Tokenizer tokenizer;
    private static ChatTemplate template;

    @BeforeAll
    static void load() throws IOException {
        reference = Reference.load();
        tokenizer = Tokenizer.load(Reference.MODEL.resolve("tokenizer.json"));
        template = ChatTemplate.load(Reference.MODEL);
    }

    @Test
    void encodesTextLikeHuggingFace() {
        for (JsonObject sample : Reference.objects(reference.getArray("tokenizer"))) {
            String text = sample.getString("text");
            assertArrayEquals(Reference.ints(sample.getArray("ids")), tokenizer.encode(text), text);
            assertArrayEquals(Reference.ints(sample.getArray("ordinary_ids")), tokenizer.encodeOrdinary(text), text);
        }
    }

    @Test
    void decodesTokensLikeHuggingFace() {
        for (JsonObject sample : Reference.objects(reference.getArray("tokenizer"))) {
            int[] ids = Reference.ints(sample.getArray("ids"));
            assertEquals(sample.getString("decoded"), tokenizer.decode(ids), sample.getString("text"));
        }
    }

    @Test
    void appliesTheChatTemplateLikeHuggingFace() {
        for (JsonObject sample : Reference.objects(reference.getArray("chat"))) {
            List<ChatTemplate.Message> messages = Reference.messages(sample.getArray("messages"));
            assertEquals(sample.getString("text"), template.render(messages, true));
            assertArrayEquals(Reference.ints(sample.getArray("ids")), template.encode(tokenizer, messages, true));
        }
    }
}
