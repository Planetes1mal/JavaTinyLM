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

/**
 * A fixed pool of platform threads that runs a batch of independent tasks and waits for all of
 * them.
 *
 * <p>The threads are created once, when the pool is built, and reused for every call: a matvec or
 * an attention step submits its tasks, blocks until they finish, and returns. That is one
 * synchronization per call and no thread creation inside the forward pass. A pool of one thread
 * runs every task inline on the caller.
 *
 * <p>Batches never nest: a task must not call {@link #run} on the pool that is running it, because
 * every worker could then be blocked waiting for tasks that no worker is free to run. Such a call
 * fails immediately with {@link IllegalStateException} instead of hanging.
 *
 * <p>Correctness does not depend on which thread runs which task: each task computes whole output
 * rows (matvec) or whole heads (attention) in a fixed order, so the results are bitwise identical
 * for every thread count.
 */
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

    /**
     * Runs {@code body.accept(i)} for every task index {@code 0 <= i < tasks} and returns once all
     * have completed. Each task runs entirely on one thread. An exception in any task is rethrown
     * to the caller after the batch finishes.
     *
     * @throws IllegalStateException when called from one of this pool's own worker threads, after
     *                               {@link #close()}, or when {@code close()} cancels the batch
     */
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

    /**
     * Stops the pool: queued tasks are cancelled so that a caller blocked in {@link #run} fails
     * promptly, running tasks are interrupted and awaited, and later calls to {@code run} fail.
     * Closing twice is harmless.
     */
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
