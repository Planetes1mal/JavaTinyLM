package javatinylm.server;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.AsyncHandlerInterceptor;
import org.springframework.web.servlet.config.annotation.InterceptorRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.DeserializationFeature;
import tools.jackson.databind.ObjectReader;
import tools.jackson.databind.json.JsonMapper;
import java.io.IOException;
import java.util.Map;
import java.util.UUID;

@RestController
final class ChatApi {
    private static final int MAX_BODY = 65_536;
    private static final String REQUEST_ID = ChatApi.class.getName() + ".requestId";
    private final EngineModel model;
    private final ChatScheduler scheduler;
    private final ObjectReader requests;
    private final TurnCache cache;
    private final int threads;

    ChatApi(EngineModel model, ChatScheduler scheduler, JsonMapper json, TurnCache cache, ServerApplication.Settings settings) {
        this.model = model;
        this.scheduler = scheduler;
        this.cache = cache;
        threads = settings.threads();
        requests = json.readerFor(ChatRequest.class).without(DeserializationFeature.ACCEPT_FLOAT_AS_INT);
    }

    @PostMapping(value = "/api/chat", consumes = MediaType.APPLICATION_JSON_VALUE,
            produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    ResponseEntity<SseEmitter> chat(HttpServletRequest servletRequest) throws IOException {
        byte[] body = servletRequest.getInputStream().readNBytes(MAX_BODY + 1);
        if (body.length > MAX_BODY) throw new IllegalArgumentException("JSON body exceeds 65536 bytes");
        ChatRequest request = requests.readValue(body);
        if (request == null) throw new IllegalArgumentException("JSON object is required");
        String conversation = servletRequest.getHeader("X-Conversation-Id");
        var factory = model.prepare(request, conversation == null ? null : UUID.fromString(conversation));
        SseEmitter emitter = new SseEmitter(300_000L);
        var writer = new StreamWriter(new ChatScheduler.Sink() {
            @Override public void send(String event, Object data) throws IOException {
                try { emitter.send(SseEmitter.event().name(event).data(data, MediaType.APPLICATION_JSON)); }
                catch (IllegalStateException exception) { throw new IOException("Stream already closed", exception); }
            }
            @Override public void complete() { emitter.complete(); }
        }, 64);
        String id = scheduler.submit(factory, writer);
        writer.start(() -> scheduler.cancel(id));
        Runnable disconnect = () -> {
            writer.abort();
            scheduler.cancel(id);
        };
        emitter.onCompletion(disconnect);
        emitter.onTimeout(disconnect);
        emitter.onError(error -> disconnect.run());
        servletRequest.setAttribute(REQUEST_ID, id);
        return ResponseEntity.ok().header("X-Request-Id", id).header("Cache-Control", "no-cache")
                .header("X-Accel-Buffering", "no").body(emitter);
    }

    @GetMapping("/api/status") ChatScheduler.Status status() { return scheduler.status(); }

    record Metrics(String model, int threads, TurnCache.Usage cache, ChatScheduler.Metrics load) { }

    @GetMapping("/api/metrics") Metrics metrics() {
        return new Metrics(model.name(), threads, cache.usage(), scheduler.metrics());
    }

    @DeleteMapping("/api/chat/{requestId}") ResponseEntity<Void> cancel(@PathVariable("requestId") String requestId) {
        return ResponseEntity.status(scheduler.cancel(requestId) ? HttpStatus.NO_CONTENT : HttpStatus.NOT_FOUND).build();
    }

    @ExceptionHandler({IllegalArgumentException.class, JacksonException.class})
    ResponseEntity<Map<String, String>> invalid(RuntimeException exception) {
        String message = exception instanceof JacksonException ? "Invalid chat JSON or message fields" : exception.getMessage();
        return ResponseEntity.badRequest().contentType(MediaType.APPLICATION_JSON).body(Map.of("message", message));
    }

    @ExceptionHandler(ChatScheduler.QueueFull.class)
    ResponseEntity<Map<String, String>> full() {
        return ResponseEntity.status(HttpStatus.TOO_MANY_REQUESTS).contentType(MediaType.APPLICATION_JSON)
                .body(Map.of("message", "The generation queue is full; retry after a request finishes"));
    }

    @Configuration
    static class StreamingReady implements WebMvcConfigurer, AsyncHandlerInterceptor {
        private final ChatScheduler scheduler;
        StreamingReady(ChatScheduler scheduler) { this.scheduler = scheduler; }
        @Override public void addInterceptors(InterceptorRegistry registry) {
            registry.addInterceptor(this).addPathPatterns("/api/chat");
        }
        @Override public void afterConcurrentHandlingStarted(HttpServletRequest request,
                HttpServletResponse response, Object handler) {
            Object id = request.getAttribute(REQUEST_ID);
            if (id instanceof String requestId) scheduler.ready(requestId);
        }
    }
}
