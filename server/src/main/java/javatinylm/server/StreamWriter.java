package javatinylm.server;

import java.io.IOException;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.atomic.AtomicBoolean;

final class StreamWriter implements ChatScheduler.Sink {
    private record Event(String name, Object data) { }
    private static final Event END = new Event("", null);
    private final ArrayBlockingQueue<Event> events;
    private final ChatScheduler.Sink output;
    private final AtomicBoolean stopped = new AtomicBoolean();
    private Thread writer;

    StreamWriter(ChatScheduler.Sink output, int capacity) {
        this.output = output;
        events = new ArrayBlockingQueue<>(capacity);
    }

    void start(Runnable disconnected) {
        writer = Thread.ofVirtual().name("javatinylm-sse").start(() -> {
            try {
                while (!stopped.get()) {
                    Event event = events.take();
                    if (event == END) break;
                    output.send(event.name(), event.data());
                }
            } catch (InterruptedException interrupted) {
                Thread.currentThread().interrupt();
            } catch (IOException | IllegalStateException error) {
                disconnected.run();
            } finally {
                stopped.set(true);
                events.clear();
                output.complete();
            }
        });
    }

    @Override public void send(String event, Object data) throws IOException {
        if (stopped.get() || !events.offer(new Event(event, data))) {
            abort();
            throw new IOException("Stream closed or outbound queue full");
        }
    }

    @Override public void complete() {
        if (!events.offer(END)) abort();
    }

    void abort() {
        if (stopped.compareAndSet(false, true)) {
            events.clear();
            writer.interrupt();
        }
    }
}
