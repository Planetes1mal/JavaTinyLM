package javatinylm.server;

import javatinylm.engine.forward.InferenceSession;
import org.springframework.scheduling.annotation.Scheduled;

import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.UUID;
import java.util.function.LongSupplier;

final class TurnCache {
    record Usage(int entries, long bytes, long capacity_bytes) { }
    private record Entry(InferenceSession session, long saved) { }

    private final LinkedHashMap<UUID, Entry> idle = new LinkedHashMap<>();
    private final long capacity, lifetime;
    private final LongSupplier clock;
    private long bytes;

    TurnCache(long capacity, Duration lifetime, LongSupplier clock) {
        if (capacity < 0 || lifetime.isNegative()) throw new IllegalArgumentException("Negative cache limit");
        this.capacity = capacity;
        this.lifetime = lifetime.toNanos();
        this.clock = clock;
    }

    synchronized InferenceSession take(UUID conversation) {
        expire();
        var entry = idle.remove(conversation);
        if (entry == null) return null;
        bytes -= entry.session.cache().bytes();
        return entry.session;
    }

    synchronized void save(UUID conversation, InferenceSession session) {
        take(conversation);
        long size = session.cache().bytes();
        if (size > capacity || lifetime == 0) return;
        while (bytes + size > capacity) evictFirst();
        idle.put(conversation, new Entry(session, clock.getAsLong()));
        bytes += size;
    }

    private void evictFirst() {
        bytes -= idle.pollFirstEntry().getValue().session.cache().bytes();
    }

    @Scheduled(fixedDelay = 10000)
    synchronized void expire() {
        long now = clock.getAsLong();
        while (!idle.isEmpty() && now - idle.firstEntry().getValue().saved >= lifetime) evictFirst();
    }

    synchronized Usage usage() {
        expire();
        return new Usage(idle.size(), bytes, capacity);
    }
}
