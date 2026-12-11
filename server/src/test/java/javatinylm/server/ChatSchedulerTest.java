package javatinylm.server;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;
import java.util.logging.Level;
import java.util.logging.Logger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ChatSchedulerTest {
    record Event(String name, Object data) { }

    static final class RecordingSink implements ChatScheduler.Sink {
        final List<Event> events = new ArrayList<>();
        boolean completed;

        @Override public void send(String event, Object data) { events.add(new Event(event, data)); }
        @Override public void complete() { completed = true; }

        List<String> names() { return events.stream().map(Event::name).toList(); }

        List<String> texts() {
            return events.stream().filter(event -> event.name().equals("token"))
                    .map(event -> ((ChatScheduler.Token) event.data()).text()).toList();
        }

        <T> T last(String name, Class<T> type) {
            return events.reversed().stream().filter(event -> event.name().equals(name))
                    .map(event -> type.cast(event.data())).findFirst().orElseThrow();
        }
    }

    static class FakeGeneration implements Generation {
        private final List<Step> steps;
        private final String tail;
        private int next;
        boolean closed;

        FakeGeneration(String tail, Step... steps) {
            this.steps = List.of(steps);
            this.tail = tail;
        }

        static FakeGeneration endless() {
            return new FakeGeneration("") {
                private int count;
                @Override public Step advance() { return new Step(count, "t" + count++, null); }
            };
        }

        @Override public Step advance() { return steps.get(next++); }
        @Override public String finish() { return tail; }
        @Override public void close() { closed = true; }
    }

    private static Supplier<Generation> supply(FakeGeneration generation) {
        return () -> generation;
    }

    @Test
    void streamsTokensAndStatsThenEndsWithDone() {
        var scheduler = new ChatScheduler("fake", 1, 0, false);
        var sink = new RecordingSink();
        var generation = new FakeGeneration("!",
                new Generation.Step(null, "", null),
                new Generation.Step(9707, "Hello", null),
                new Generation.Step(11, ",", "eos"));
        String id = scheduler.submit(supply(generation), sink);
        scheduler.ready(id);
        for (int i = 0; i < 3; i++) scheduler.tick();

        assertEquals(List.of("stats", "token", "stats", "token", "stats", "token", "done"), sink.names());
        assertEquals(List.of("Hello", ",", "!"), sink.texts());
        var tail = (ChatScheduler.Token) sink.events.get(5).data();
        assertEquals(null, tail.token_id());
        assertEquals(2, tail.index());
        assertEquals(new ChatScheduler.Done("eos", 2), sink.last("done", ChatScheduler.Done.class));
        assertTrue(sink.completed);
        assertTrue(generation.closed);
        assertEquals(new ChatScheduler.Status("fake", 0, 0), scheduler.status());
    }

    @Test
    void waitsForTheResponseToOpenBeforeGenerating() {
        var scheduler = new ChatScheduler("fake", 1, 0, false);
        var sink = new RecordingSink();
        String id = scheduler.submit(supply(FakeGeneration.endless()), sink);
        scheduler.tick();
        assertTrue(sink.events.isEmpty());
        scheduler.ready(id);
        scheduler.tick();
        assertEquals(List.of("t0"), sink.texts());
    }

    @Test
    void givesEveryActiveSessionOneTurnPerRound() {
        var scheduler = new ChatScheduler("fake", 2, 0, false);
        var first = new RecordingSink();
        var second = new RecordingSink();
        scheduler.ready(scheduler.submit(supply(FakeGeneration.endless()), first));
        scheduler.ready(scheduler.submit(supply(FakeGeneration.endless()), second));
        for (int i = 0; i < 3; i++) scheduler.tick();
        assertEquals(List.of("t0", "t1", "t2"), first.texts());
        assertEquals(List.of("t0", "t1", "t2"), second.texts());
    }

    @Test
    void stoppingOneSessionLeavesTheOtherRunning() {
        var scheduler = new ChatScheduler("fake", 2, 0, false);
        var stopped = new RecordingSink();
        var running = new RecordingSink();
        var stoppedGeneration = FakeGeneration.endless();
        String stoppedId = scheduler.submit(supply(stoppedGeneration), stopped);
        scheduler.ready(stoppedId);
        scheduler.ready(scheduler.submit(supply(FakeGeneration.endless()), running));
        scheduler.tick();
        assertTrue(scheduler.cancel(stoppedId));
        scheduler.tick();
        scheduler.tick();

        assertEquals(new ChatScheduler.Done("cancelled", 1), stopped.last("done", ChatScheduler.Done.class));
        assertTrue(stopped.completed);
        assertTrue(stoppedGeneration.closed);
        assertEquals(List.of("t0"), stopped.texts());
        assertEquals(List.of("t0", "t1", "t2"), running.texts());
        assertFalse(running.completed);
        assertFalse(scheduler.cancel(stoppedId));
    }

    @Test
    void queuesExtraRequestsAndStartsThemWhenASlotFrees() {
        var scheduler = new ChatScheduler("fake", 1, 1, false);
        var first = new RecordingSink();
        var queued = new RecordingSink();
        String firstId = scheduler.submit(supply(FakeGeneration.endless()), first);
        scheduler.ready(firstId);
        scheduler.ready(scheduler.submit(supply(FakeGeneration.endless()), queued));
        scheduler.tick();

        assertEquals(List.of("stats"), queued.names());
        assertEquals(1, queued.last("stats", ChatScheduler.Stats.class).queue_position());
        assertEquals(new ChatScheduler.Status("fake", 1, 1), scheduler.status());

        scheduler.cancel(firstId);
        scheduler.tick();
        assertEquals(List.of("t0"), queued.texts());
        assertEquals(0, queued.last("stats", ChatScheduler.Stats.class).queue_position());
        assertEquals(new ChatScheduler.Status("fake", 0, 1), scheduler.status());
    }

    @Test
    void rejectsRequestsWhenTheQueueIsFull() {
        var scheduler = new ChatScheduler("fake", 1, 1, false);
        String firstId = scheduler.submit(supply(FakeGeneration.endless()), new RecordingSink());
        scheduler.submit(supply(FakeGeneration.endless()), new RecordingSink());
        assertThrows(ChatScheduler.QueueFull.class,
                () -> scheduler.submit(supply(FakeGeneration.endless()), new RecordingSink()));

        scheduler.cancel(firstId);
        scheduler.tick();
        scheduler.submit(supply(FakeGeneration.endless()), new RecordingSink());
        assertEquals(new ChatScheduler.Status("fake", 1, 1), scheduler.status());
    }

    @Test
    void reportsAFailedGenerationAsAnErrorEvent() {
        var scheduler = new ChatScheduler("fake", 1, 0, false);
        var sink = new RecordingSink();
        var generation = new FakeGeneration("") {
            @Override public Step advance() { throw new IllegalStateException("broken"); }
        };
        scheduler.ready(scheduler.submit(supply(generation), sink));
        Logger logger = Logger.getLogger(ChatScheduler.class.getName());
        logger.setLevel(Level.OFF);
        try {
            scheduler.tick();
        } finally {
            logger.setLevel(null);
        }
        assertEquals(List.of("error"), sink.names());
        assertInstanceOf(Map.class, sink.events.getFirst().data());
        assertTrue(sink.completed);
        assertTrue(generation.closed);
        assertEquals(new ChatScheduler.Status("fake", 0, 0), scheduler.status());
    }
}
