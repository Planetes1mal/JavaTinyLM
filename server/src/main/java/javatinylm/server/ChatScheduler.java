package javatinylm.server;

import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.Supplier;

final class ChatScheduler implements AutoCloseable {
    interface Sink {
        void send(String event, Object data) throws IOException;
        void complete();
    }
    record Token(Integer token_id, int index, String text, List<Generation.Candidate> candidates) { }
    record Stats(String request_id, Double first_token_ms, double tokens_per_second,
                 int queue_position, int generated_tokens, int prompt_tokens, int reused_tokens) { }
    record Done(String reason, int generated_tokens) { }
    record Status(String model, int queue_length, int active_sessions) { }
    record Request(long number, String phase, long queue_ms, long prefill_ms, int prompt_tokens,
                   int reused_tokens, int generated_tokens, long elapsed_ms) { }
    record Metrics(int active, int slots, int waiting, int queue_capacity, long completed, long cancelled,
                   long rejected, long failed, long generated_tokens, long prompt_tokens, long reused_tokens,
                   long active_cache_bytes, List<Request> requests) { }
    static final class QueueFull extends RuntimeException { }

    private static final class Job {
        final String id = UUID.randomUUID().toString();
        final Supplier<Generation> factory;
        final Sink sink;
        final long submitted = System.nanoTime();
        final long number;
        volatile boolean ready, cancelled;
        Generation generation;
        int count, lastPosition = -1;
        int prompt, reused;
        long started, firstToken, lastStats, cacheBytes;
        Job(long number, Supplier<Generation> factory, Sink sink) {
            this.number = number;
            this.factory = factory;
            this.sink = sink;
        }

        Request snapshot(String phase, long now) {
            long start = started == 0 ? now : started;
            long end = firstToken == 0 ? now : firstToken;
            return new Request(number, phase, (start - submitted) / 1_000_000, (end - start) / 1_000_000,
                    prompt, reused, count, (now - submitted) / 1_000_000);
        }
    }
    private final Object lock = new Object();
    private final Map<String, Job> jobs = new LinkedHashMap<>();
    private final ArrayDeque<Job> active = new ArrayDeque<>(), waiting = new ArrayDeque<>();
    private final ArrayDeque<Request> recent = new ArrayDeque<>();
    private long submitted, completed, cancelled, rejected, failed, generated, promptTokens, reusedTokens;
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
            if (closing || jobs.size() >= activeLimit + queueLimit) {
                rejected++;
                throw new QueueFull();
            }
            Job job = new Job(++submitted, factory, sink);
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

    Metrics metrics() {
        synchronized (lock) {
            long now = System.nanoTime(), bytes = 0;
            var rows = new ArrayList<Request>();
            for (Job job : active) {
                bytes += job.cacheBytes;
                rows.add(job.snapshot(job.firstToken == 0 ? "Prefill" : "Generating", now));
            }
            for (Job job : waiting) rows.add(job.snapshot("Queued", now));
            rows.addAll(recent);
            return new Metrics(active.size(), activeLimit, waiting.size(), queueLimit, completed, cancelled,
                    rejected, failed, generated, promptTokens, reusedTokens, bytes, List.copyOf(rows));
        }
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
                catch (IOException exception) { release(job, "Failed"); }
        }
        for (Job job : round) {
            reapCancelled();
            synchronized (lock) { if (!active.contains(job) || !job.ready) continue; }
            if (closing) break;
            try {
                if (job.generation == null) {
                    long started = System.nanoTime();
                    job.generation = job.factory.get();
                    synchronized (lock) {
                        job.started = started;
                        job.cacheBytes = job.generation.cacheBytes();
                        job.prompt = job.generation.promptTokens();
                        job.reused = job.generation.reusedTokens();
                        promptTokens += job.prompt;
                        reusedTokens += job.reused;
                    }
                }
                if (job.cancelled) { finish(job, "cancelled"); continue; }
                var step = job.generation.advance();
                if (job.cancelled) { finish(job, "cancelled"); continue; }
                if (step.tokenId() != null) {
                    synchronized (lock) {
                        if (job.count == 0) job.firstToken = System.nanoTime();
                        job.count++;
                        generated++;
                    }
                    job.sink.send("token", new Token(step.tokenId(), job.count - 1, step.text(), step.candidates()));
                }
                sendStats(job, 0);
                if (job.cancelled) finish(job, "cancelled");
                else if (step.reason() != null) finish(job, step.reason());
            } catch (IOException exception) {
                release(job, "Failed");
            } catch (RuntimeException exception) {
                System.getLogger(getClass().getName()).log(System.Logger.Level.WARNING, "Generation failed", exception);
                release(job, "Failed");
                try { job.sink.send("error", Map.of("message", "Generation failed")); job.sink.complete(); }
                catch (IOException ignored) {}
            }
        }
        reapCancelled();
    }

    private void sendStats(Job job, int position) throws IOException {
        long now = System.nanoTime();
        double rate = job.count < 2 ? 0 : (job.count - 1) * 1e9 / Math.max(1, now - job.firstToken);
        job.sink.send("stats", new Stats(job.id, job.firstToken == 0 ? null
                : (job.firstToken - job.submitted) / 1e6, rate, position, job.count, job.prompt, job.reused));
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
        if (!reason.equals("cancelled")) job.generation.retain();
        release(job, reason.equals("cancelled") ? "Stopped" : "Done");
        try {
            if (job.ready) {
                if (!tail.isEmpty()) job.sink.send("token", new Token(null, job.count, tail, List.of()));
                job.sink.send("done", new Done(reason, job.count));
            }
            job.sink.complete();
        } catch (IOException ignored) {}
    }

    private void release(Job job, String phase) {
        if (job.generation != null) { job.generation.close(); job.generation = null; }
        synchronized (lock) {
            switch (phase) {
                case "Stopped" -> cancelled++;
                case "Failed" -> failed++;
                default -> completed++;
            }
            recent.addFirst(job.snapshot(phase, System.nanoTime()));
            if (recent.size() > 8) recent.removeLast();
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
        boolean interrupted = false;
        while (worker.isAlive()) {
            try { worker.join(); }
            catch (InterruptedException exception) { interrupted = true; }
        }
        if (interrupted) Thread.currentThread().interrupt();
    }
}
