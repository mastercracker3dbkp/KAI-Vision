package cl.mc3d.kai.vision.learning;

import java.io.IOException;
import java.time.Duration;
import java.time.Instant;
import java.util.Objects;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;

/**
 * Optional periodic ingestion service for KAI's backend/agents. Never starts
 * automatically when a class is loaded or a Swing "Imagen..." dialog opens.
 * One daemon worker, fixed-delay scheduling, exception-isolated cycles, clean
 * close(). Does not invoke YOLOX, create automatic boxes or alter Marqo.
 */
public final class KAIVisualLearningMarqoSyncService implements AutoCloseable {
    public record Outcome(Instant completedAt,
                          KAIVisualLearningMarqoSynchronizer.SyncReport report,
                          String error) {
        public Outcome {
            Objects.requireNonNull(completedAt, "completedAt");
            if ((report == null) == (error == null))
                throw new IllegalArgumentException("Exactly one of report or error required");
        }
        public boolean succeeded() { return report != null; }
    }

    private final ScheduledExecutorService executor;
    private final AtomicReference<Outcome> last = new AtomicReference<>();

    public KAIVisualLearningMarqoSyncService(KAIVisualLearningMarqoSynchronizer synchronizer,
                                             Duration period, Consumer<Outcome> observer) {
        Objects.requireNonNull(synchronizer, "synchronizer");
        Objects.requireNonNull(period, "period");
        Objects.requireNonNull(observer, "observer");
        if (period.isNegative() || period.isZero() || period.toMillis() < 1000)
            throw new IllegalArgumentException("MARQO_SYNC_INTERVAL_TOO_SHORT");
        executor = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread worker = new Thread(r, "KAI-Marqo-Learning-Sync");
            worker.setDaemon(true);
            return worker;
        });
        executor.scheduleWithFixedDelay(() -> {
            Outcome outcome;
            try {
                outcome = new Outcome(Instant.now(), synchronizer.synchronize(), null);
            } catch (IOException | RuntimeException exception) {
                outcome = new Outcome(Instant.now(), null,
                        exception.getClass().getSimpleName() + ": " + exception.getMessage());
            }
            last.set(outcome);
            try { observer.accept(outcome); }
            catch (RuntimeException ignored) { /* observer must not kill future synchronization */ }
        }, 0, period.toMillis(), TimeUnit.MILLISECONDS);
    }

    public Outcome lastOutcome() { return last.get(); }
    @Override public void close() { executor.shutdownNow(); }
}
