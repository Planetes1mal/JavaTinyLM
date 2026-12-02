package javatinylm.server;

import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.Supplier;

/** One owner advances every session. The admission lock never encloses engine work or I/O. */
final class ChatScheduler implements AutoCloseable {
    interface Sink {
        void send(String event, Object data) throws IOException;
        void complete();
    }
    record Token(Integer token_id, int index, String text) { }
    record Stats(String request_id, Double first_token_ms, double tokens_per_second,
                 int queue_position, int generated_tokens) { }
    record Done(String reason, int generated_tokens) { }
    record Status(String model, int queue_length, int active_sessions) { }
    static final class QueueFull extends RuntimeException { }

    private static final class Job {
        final String id = UUID.randomUUID().toString();
        final Supplier<Generation> factory;
        final Sink sink;
        final long submitted = System.nanoTime();
        volatile boolean ready, cancelled;
        Generation generation;
        int count, lastPosition = -1;
        long firstToken, lastStats;
        Job(Supplier<Generation> factory, Sink sink) { this.factory = factory; this.sink = sink; }
    }
    private final Object lock = new Object();
    private final Map<String, Job> jobs = new LinkedHashMap<>();
    private final ArrayDeque<Job> active = new ArrayDeque<>(), waiting = new ArrayDeque<>();
    private final String model;
    private final int activeLimit, queueLimit;
    private final Thread worker;
    private volatile boolean closing;

    ChatScheduler(String model, int activeLimit, int queueLimit, boolean startWorker) {
        this.model = model;
        this.activeLimit = activeLimit;
        this.queueLimit = queueLimit;
        worker = startWorker ? Thread.ofPlatform().name("javatinylm-scheduler").start(this::run) : null;
    }

    String submit(Supplier<Generation> factory, Sink sink) {
        synchronized (lock) {
            if (closing || jobs.size() >= activeLimit + queueLimit) throw new QueueFull();
            Job job = new Job(factory, sink);
            jobs.put(job.id, job);
            (active.size() < activeLimit ? active : waiting).addLast(job);
            return job.id;
        }
    }

    void ready(String id) {
        synchronized (lock) {
            Job job = jobs.get(id);
            if (job != null) job.ready = true;
            lock.notifyAll();
        }
    }

    boolean cancel(String id) {
        synchronized (lock) {
            Job job = jobs.get(id);
            if (job == null) return false;
            job.cancelled = true;
            lock.notifyAll();
            return true;
        }
    }

    Status status() {
        synchronized (lock) { return new Status(model, waiting.size(), active.size()); }
    }

    private void run() {
        while (!closing) {
            tick();
            synchronized (lock) {
                if (active.stream().noneMatch(job -> job.ready) && !closing) {
                    try { lock.wait(50); }
                    catch (InterruptedException exception) { Thread.currentThread().interrupt(); closing = true; }
                }
            }
        }
        reapCancelled();
    }

    /** Package-visible for deterministic tests; production calls this only on the owner thread. */
    void tick() {
        reapCancelled();
        List<Job> round;
        List<Job> queued;
        synchronized (lock) { round = List.copyOf(active); queued = List.copyOf(waiting); }
        for (Job job : queued) {
            if (!job.ready || job.cancelled) continue;
            int position;
            synchronized (lock) { position = new ArrayList<>(waiting).indexOf(job) + 1; }
            if (position > 0 && (position != job.lastPosition || System.nanoTime() - job.lastStats >= 1_000_000_000L))
                try { sendStats(job, position); }
                catch (IOException exception) { release(job); }
        }
        for (Job job : round) {
            // A cancellation received during another session's forward is reaped before the next forward.
            reapCancelled();
            synchronized (lock) { if (!active.contains(job) || !job.ready) continue; }
            if (closing) break;
            try {
                if (job.generation == null) job.generation = job.factory.get();
                if (job.cancelled) { finish(job, "cancelled"); continue; }
                var step = job.generation.advance();
                if (job.cancelled) { finish(job, "cancelled"); continue; }
                if (step.tokenId() != null) {
                    if (job.count == 0) job.firstToken = System.nanoTime();
                    job.sink.send("token", new Token(step.tokenId(), job.count++, step.text()));
                }
                // Also flush during prefill, so a transport failure can make cancellation observable.
                sendStats(job, 0);
                if (job.cancelled) finish(job, "cancelled");
                else if (step.reason() != null) finish(job, step.reason());
            } catch (IOException exception) {
                // The servlet container owns transport-error completion after a failed write.
                release(job);
            } catch (RuntimeException exception) {
                System.getLogger(getClass().getName()).log(System.Logger.Level.WARNING, "Generation failed", exception);
                release(job);
                try { job.sink.send("error", Map.of("message", "Generation failed")); job.sink.complete(); }
                catch (IOException ignored) { /* The container completes failed transports. */ }
            }
        }
        reapCancelled();
    }

    private void sendStats(Job job, int position) throws IOException {
        long now = System.nanoTime();
        double rate = job.count < 2 ? 0 : (job.count - 1) * 1e9 / Math.max(1, now - job.firstToken);
        job.sink.send("stats", new Stats(job.id, job.firstToken == 0 ? null
                : (job.firstToken - job.submitted) / 1e6, rate, position, job.count));
        job.lastPosition = position;
        job.lastStats = now;
    }

    private void reapCancelled() {
        List<Job> cancelled;
        synchronized (lock) { cancelled = jobs.values().stream().filter(job -> job.cancelled).toList(); }
        for (Job job : cancelled) finish(job, "cancelled");
    }

    private void finish(Job job, String reason) {
        String tail = job.generation == null ? "" : job.generation.finish();
        // Release the cache and admit the next request before potentially blocking terminal writes.
        release(job);
        try {
            if (job.ready) {
                if (!tail.isEmpty()) job.sink.send("token", new Token(null, job.count, tail));
                job.sink.send("done", new Done(reason, job.count));
            }
            job.sink.complete();
        } catch (IOException ignored) { /* The container completes failed transports. */ }
    }

    private void release(Job job) {
        if (job.generation != null) { job.generation.close(); job.generation = null; }
        synchronized (lock) {
            jobs.remove(job.id);
            active.remove(job);
            waiting.remove(job);
            while (active.size() < activeLimit && !waiting.isEmpty()) active.addLast(waiting.removeFirst());
            lock.notifyAll();
        }
    }

    @Override public void close() {
        synchronized (lock) {
            closing = true;
            jobs.values().forEach(job -> job.cancelled = true);
            lock.notifyAll();
        }
        if (worker == null) { reapCancelled(); return; }
        // Do not close shared weights until the currently running forward and cache release finish.
        boolean interrupted = false;
        while (worker.isAlive()) {
            try { worker.join(); }
            catch (InterruptedException exception) { interrupted = true; }
        }
        if (interrupted) Thread.currentThread().interrupt();
    }
}
