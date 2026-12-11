package javatinylm.engine.concurrent;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadFactory;
import java.util.concurrent.TimeUnit;
import java.util.function.IntConsumer;

public final class WorkerPool implements AutoCloseable {
    private final int threads;
    private final ExecutorService executor;
    private final Set<Thread> workers = ConcurrentHashMap.newKeySet();
    private volatile boolean closed;

    public WorkerPool(int threads) {
        if (threads < 1) {
            throw new IllegalArgumentException("threads must be positive, got " + threads);
        }
        this.threads = threads;
        if (threads == 1) {
            this.executor = null;
        } else {
            ThreadFactory platform = Thread.ofPlatform().daemon(true).name("javatinylm-worker-", 0).factory();
            this.executor = Executors.newFixedThreadPool(threads, runnable -> {
                Thread worker = platform.newThread(runnable);
                workers.add(worker);
                return worker;
            });
        }
    }

    public int threads() {
        return threads;
    }

    public void run(int tasks, IntConsumer body) {
        if (tasks < 0) {
            throw new IllegalArgumentException("tasks must not be negative, got " + tasks);
        }
        if (workers.contains(Thread.currentThread())) {
            throw new IllegalStateException(
                    "WorkerPool.run called from worker thread " + Thread.currentThread().getName()
                            + ": batches must not nest, every worker could block waiting for the inner batch");
        }
        if (closed) {
            throw new IllegalStateException("WorkerPool is closed");
        }
        if (executor == null || tasks <= 1) {
            for (int i = 0; i < tasks; i++) {
                body.accept(i);
            }
            return;
        }
        var jobs = new ArrayList<Callable<Void>>(tasks);
        for (int i = 0; i < tasks; i++) {
            int task = i;
            jobs.add(() -> {
                body.accept(task);
                return null;
            });
        }
        List<Future<Void>> results;
        try {
            results = executor.invokeAll(jobs);
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for worker tasks", exception);
        } catch (RejectedExecutionException exception) {
            throw new IllegalStateException("WorkerPool was closed while submitting tasks", exception);
        }
        for (Future<Void> result : results) {
            try {
                result.get();
            } catch (CancellationException exception) {
                throw new IllegalStateException("WorkerPool was closed while tasks were still pending", exception);
            } catch (InterruptedException exception) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("Interrupted while waiting for worker tasks", exception);
            } catch (ExecutionException exception) {
                Throwable cause = exception.getCause();
                if (cause instanceof RuntimeException runtime) {
                    throw runtime;
                }
                if (cause instanceof Error error) {
                    throw error;
                }
                throw new IllegalStateException("Worker task failed", cause);
            }
        }
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        if (executor == null) {
            return;
        }
        for (Runnable queued : executor.shutdownNow()) {
            if (queued instanceof Future<?> future) {
                future.cancel(false);
            }
        }
        try {
            if (!executor.awaitTermination(1, TimeUnit.MINUTES)) {
                throw new IllegalStateException("Worker tasks did not finish within one minute of close()");
            }
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
        }
    }
}
