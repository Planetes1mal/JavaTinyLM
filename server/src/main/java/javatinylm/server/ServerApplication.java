package javatinylm.server;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.context.annotation.Bean;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.scheduling.annotation.EnableScheduling;
import java.io.IOException;
import java.nio.file.Path;
import java.time.Duration;

@SpringBootApplication
@EnableScheduling
@EnableConfigurationProperties(ServerApplication.Settings.class)
public class ServerApplication {
    public static void main(String[] args) { SpringApplication.run(ServerApplication.class, args); }

    @ConfigurationProperties("javatinylm")
    public record Settings(Path modelPath, int threads, int maxContext, int maxActive, int queueCapacity) {
        public Settings {
            if (modelPath == null || threads < 1 || maxContext < 2 || maxActive < 1 || queueCapacity < 0)
                throw new IllegalArgumentException("Invalid JavaTinyLM model, thread, context or queue settings");
        }
    }

    @Bean TurnCache turnCache(@Value("${javatinylm.cache-mib}") long mib,
                              @Value("${javatinylm.cache-ttl}") Duration lifetime) {
        return new TurnCache(Math.multiplyExact(mib, 1L << 20), lifetime, System::nanoTime);
    }
    @Bean EngineModel engineModel(Settings settings, TurnCache cache) throws IOException {
        return new EngineModel(settings, cache);
    }
    @Bean ChatScheduler chatScheduler(EngineModel model, Settings settings) {
        return new ChatScheduler(model.name(), settings.maxActive(), settings.queueCapacity(), true);
    }
}
