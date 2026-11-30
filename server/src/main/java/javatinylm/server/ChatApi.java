package javatinylm.server;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RestController;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.json.JsonMapper;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Map;

@RestController
final class ChatApi {
    private static final int MAX_BODY = 65_536;
    private final EngineModel model;
    private final JsonMapper json;

    ChatApi(EngineModel model, JsonMapper json) {
        this.model = model;
        this.json = json;
    }

    record Token(Integer token_id, int index, String text) { }

    @PostMapping(value = "/api/chat", consumes = MediaType.APPLICATION_JSON_VALUE,
            produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    void chat(HttpServletRequest servletRequest, HttpServletResponse response) throws IOException {
        byte[] body = servletRequest.getInputStream().readNBytes(MAX_BODY + 1);
        if (body.length > MAX_BODY) throw new IllegalArgumentException("JSON body exceeds 65536 bytes");
        ChatRequest request = json.readValue(body, ChatRequest.class);
        if (request == null) throw new IllegalArgumentException("JSON object is required");
        int[] prompt = model.encode(request);

        response.setContentType(MediaType.TEXT_EVENT_STREAM_VALUE);
        response.setCharacterEncoding(StandardCharsets.UTF_8.name());
        response.setHeader("Cache-Control", "no-cache");
        var done = model.generate(request, prompt, (id, index, text) ->
                send(response, "token", new Token(id, index, text)));
        send(response, "done", done);
    }

    private void send(HttpServletResponse response, String event, Object data) throws IOException {
        var stream = response.getOutputStream();
        stream.write(("event:" + event + "\ndata:").getBytes(StandardCharsets.UTF_8));
        stream.write(json.writeValueAsBytes(data));
        stream.write('\n');
        stream.write('\n');
        stream.flush();
    }

    @ExceptionHandler({IllegalArgumentException.class, JacksonException.class})
    ResponseEntity<Map<String, String>> invalid(RuntimeException exception) {
        String message = exception instanceof JacksonException ? "Invalid chat JSON or message fields" : exception.getMessage();
        return ResponseEntity.badRequest().contentType(MediaType.APPLICATION_JSON).body(Map.of("message", message));
    }
}
