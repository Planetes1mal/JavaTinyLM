package javatinylm.server;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

import java.io.IOException;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

@Timeout(10)
class StreamWriterTest {
    @Test
    void blockedClientCannotStopAnotherGenerationOrGrowItsQueueForever() throws Exception {
        var blocked = new CountDownLatch(1);
        var unblock = new CountDownLatch(1);
        var closed = new CountDownLatch(1);
        var thread = new AtomicReference<Thread>();
        var slow = new StreamWriter(new ChatScheduler.Sink() {
            public void send(String event, Object data) throws IOException {
                thread.set(Thread.currentThread());
                blocked.countDown();
                try {
                    unblock.await();
                } catch (InterruptedException e) {
                    throw new IOException(e);
                }
            }
            public void complete() { closed.countDown(); }
        }, 2);
        try (var scheduler = new ChatScheduler("test", 2, 0, false)) {
            var id = scheduler.submit(ChatSchedulerTest.FakeGeneration::endless, slow);
            slow.start(() -> scheduler.cancel(id));
            scheduler.ready(id);
            scheduler.tick();
            assertTrue(blocked.await(2, TimeUnit.SECONDS));
            assertTrue(thread.get().isVirtual());
            var other = new ChatSchedulerTest.RecordingSink();
            scheduler.ready(scheduler.submit(ChatSchedulerTest.FakeGeneration::endless, other));
            scheduler.tick();
            scheduler.tick();
            assertEquals(2, other.texts().size());
            assertEquals(1, scheduler.metrics().failed());
            assertEquals(1, scheduler.metrics().active());
            assertTrue(closed.await(2, TimeUnit.SECONDS));
        } finally {
            unblock.countDown();
            slow.abort();
        }
    }
}
