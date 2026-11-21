package javatinylm.engine.weights;

import javatinylm.engine.model.ModelConfig;
import javatinylm.engine.safetensors.DType;
import javatinylm.engine.safetensors.SafetensorsFile;
import javatinylm.engine.safetensors.Tensor;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

public final class ModelWeights implements AutoCloseable {
    private final ModelConfig config;
    private final SafetensorsFile file;
    private final WeightMatrix embedding;
    private final WeightVector finalNorm;
    private final List<LayerWeights> layers;

    private ModelWeights(ModelConfig config, SafetensorsFile file, Path path) throws IOException {
        this.config = config;
        this.file = file;
        int hidden = config.hiddenSize();
        int headDim = config.headDim();
        int qRows = config.numAttentionHeads() * headDim;
        int kvRows = config.numKeyValueHeads() * headDim;
        var expected = new TreeSet<String>();
        embedding = matrix(expected, "model.embed_tokens.weight", config.vocabSize(), hidden);
        finalNorm = vector(expected, "model.norm.weight", hidden);
        var blocks = new ArrayList<LayerWeights>();
        for (int i = 0; i < config.numHiddenLayers(); i++) {
            String prefix = "model.layers." + i + ".";
            boolean qkNorm = config.family() == ModelConfig.Family.QWEN3;
            blocks.add(new LayerWeights(
                    vector(expected, prefix + "input_layernorm.weight", hidden),
                    matrix(expected, prefix + "self_attn.q_proj.weight", qRows, hidden),
                    matrix(expected, prefix + "self_attn.k_proj.weight", kvRows, hidden),
                    matrix(expected, prefix + "self_attn.v_proj.weight", kvRows, hidden),
                    matrix(expected, prefix + "self_attn.o_proj.weight", hidden, qRows),
                    qkNorm ? vector(expected, prefix + "self_attn.q_norm.weight", headDim) : null,
                    qkNorm ? vector(expected, prefix + "self_attn.k_norm.weight", headDim) : null,
                    vector(expected, prefix + "post_attention_layernorm.weight", hidden),
                    matrix(expected, prefix + "mlp.gate_proj.weight", config.intermediateSize(), hidden),
                    matrix(expected, prefix + "mlp.up_proj.weight", config.intermediateSize(), hidden),
                    matrix(expected, prefix + "mlp.down_proj.weight", hidden, config.intermediateSize())));
        }
        layers = List.copyOf(blocks);
        var extra = new ArrayList<String>();
        Tensor storedHead = null;
        for (Tensor tensor : file.tensors()) {
            if (expected.contains(tensor.name())) {
                continue;
            }
            if (isStoredTiedHead(tensor)) {
                storedHead = tensor;
            } else {
                extra.add(tensor.name());
            }
        }
        if (!extra.isEmpty()) {
            throw new IllegalArgumentException("Unexpected tensors for " + config.family() + ": " + extra);
        }
        if (storedHead != null) {
            requireTiedHeadEqualsEmbedding(path, storedHead);
        }
    }

    private boolean isStoredTiedHead(Tensor tensor) {
        return config.tieWordEmbeddings() && tensor.name().equals("lm_head.weight")
                && tensor.shape().equals(List.of((long) config.vocabSize(), (long) config.hiddenSize()));
    }

    /**
     * Requires the stored head to be BF16, then compares it with the embedding in 1 MiB steps. The
     * head is read from the file through one small buffer instead of through the mapping, so its pages
     * never become resident memory of this process and the peak RSS stays that of a checkpoint without
     * the copy; the embedding side is the mapping, which the forward pass makes resident anyway.
     * Memory use is constant and nothing is widened to FP32.
     */
    private void requireTiedHeadEqualsEmbedding(Path path, Tensor head) throws IOException {
        // Equal bytes are equal values only within one dtype, so the head must be BF16 like the embedding.
        Shapes.require(head, DType.BF16, List.of((long) embedding.rows(), (long) embedding.cols()));
        MemorySegment embeddingBytes = file.tensor("model.embed_tokens.weight").data();
        long position = 0;
        // Tensors are stored back to back in file.tensors() order, so the head starts after the ones before it.
        for (Tensor tensor : file.tensors()) {
            if (tensor.name().equals(head.name())) {
                break;
            }
            position += tensor.data().byteSize();
        }
        ByteBuffer buffer = ByteBuffer.allocateDirect(1 << 20);
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer length = ByteBuffer.allocate(Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
            while (length.hasRemaining() && channel.read(length, length.position()) >= 0) {
                // The 8-byte header length is the first thing in a safetensors file.
            }
            position += Long.BYTES + length.flip().getLong();
            long size = head.data().byteSize();
            for (long done = 0; done < size;) {
                int step = (int) Math.min(buffer.capacity(), size - done);
                buffer.clear().limit(step);
                while (buffer.hasRemaining()) {
                    if (channel.read(buffer, position + done + buffer.position()) < 0) {
                        throw new IOException("Unexpected end of " + path + " while reading lm_head.weight");
                    }
                }
                long mismatch = MemorySegment.ofBuffer(buffer.flip()).mismatch(embeddingBytes.asSlice(done, step));
                if (mismatch >= 0) {
                    throw new IllegalArgumentException("lm_head.weight differs from model.embed_tokens.weight at byte "
                            + (done + mismatch) + " although tie_word_embeddings is true; this engine computes logits from the embedding");
                }
                done += step;
            }
        }
    }

    /** Loads {@code config.json} and {@code model.safetensors} from one model directory. */
    public static ModelWeights load(Path modelDirectory) throws IOException {
        ModelConfig config = ModelConfig.load(modelDirectory.resolve("config.json"));
        return open(config, modelDirectory.resolve("model.safetensors"));
    }

    /** Maps a safetensors file and validates it against an already parsed config. */
    public static ModelWeights open(ModelConfig config, Path safetensors) throws IOException {
        SafetensorsFile file = SafetensorsFile.open(safetensors);
        try {
            return new ModelWeights(config, file, safetensors);
        } catch (IOException | RuntimeException exception) {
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

    /** The final RMSNorm gain applied after the last decoder block. */
    public WeightVector finalNorm() {
        return finalNorm;
    }

    public LayerWeights layer(int index) {
        return layers.get(index);
    }

    /** The validated tensor names and shapes of the mapped file, in storage order; for diagnostics. */
    public Map<String, List<Long>> tensorShapes() {
        var shapes = new LinkedHashMap<String, List<Long>>();
        for (Tensor tensor : file.tensors()) {
            shapes.put(tensor.name(), tensor.shape());
        }
        return shapes;
    }

    private WeightMatrix matrix(TreeSet<String> expected, String name, int rows, int cols) {
        expected.add(name);
        return new WeightMatrix(tensor(name), rows, cols);
    }

    private WeightVector vector(TreeSet<String> expected, String name, int length) {
        expected.add(name);
        return new WeightVector(tensor(name), length);
    }

    private Tensor tensor(String name) {
        try {
            return file.tensor(name);
        } catch (RuntimeException exception) {
            throw new IllegalArgumentException("Missing tensor " + name + " in " + file, exception);
        }
    }

    /** Releases the mapping; weight views must not be used afterwards. */
    @Override
    public void close() {
        file.close();
    }
}
