package javatinylm.engine.weights;

import javatinylm.engine.model.ModelConfig;
import javatinylm.engine.safetensors.SafetensorsFile;

import java.io.IOException;
import java.nio.file.Path;

public final class ModelWeights implements AutoCloseable {
    private final ModelConfig config;
    private final SafetensorsFile file;
    private final WeightMatrix embedding;

    private ModelWeights(ModelConfig config, SafetensorsFile file) {
        this.config = config;
        this.file = file;
        embedding = new WeightMatrix(file.tensor("model.embed_tokens.weight"), config.vocabSize(), config.hiddenSize());
    }

    /** Loads {@code config.json} and {@code model.safetensors} from one model directory. */
    public static ModelWeights load(Path modelDirectory) throws IOException {
        ModelConfig config = ModelConfig.load(modelDirectory.resolve("config.json"));
        return open(config, modelDirectory.resolve("model.safetensors"));
    }

    /** Maps a safetensors file and opens its token embeddings using the configured dimensions. */
    public static ModelWeights open(ModelConfig config, Path safetensors) throws IOException {
        SafetensorsFile file = SafetensorsFile.open(safetensors);
        try {
            return new ModelWeights(config, file);
        } catch (RuntimeException exception) {
            file.close();
            throw exception;
        }
    }

    public ModelConfig config() {
        return config;
    }

    /** The token embedding matrix [vocab_size, hidden_size]; also the tied output projection. */
    public WeightMatrix embedding() {
        return embedding;
    }

    /** Releases the mapping; weight views must not be used afterwards. */
    @Override
    public void close() {
        file.close();
    }
}
