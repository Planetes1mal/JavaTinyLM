package javatinylm.engine.model;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonException;
import javatinylm.engine.json.JsonNull;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.json.JsonString;
import javatinylm.engine.json.JsonValue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

public record ModelConfig(
        Family family,
        int hiddenSize,
        int intermediateSize,
        int numHiddenLayers,
        int numAttentionHeads,
        int numKeyValueHeads,
        int headDim,
        int vocabSize,
        double rmsNormEps,
        double ropeTheta,
        int maxPositionEmbeddings,
        boolean tieWordEmbeddings,
        String hiddenAct) {

    /** Supported dense decoder families. */
    public enum Family {
        /** Plain Llama attention and normalization. */
        LLAMA,
        /** Qwen3 attention, including QK normalization and an independent head dimension. */
        QWEN3
    }

    /** Reads a local config.json with the project's strict UTF-8 JSON parser. */
    public static ModelConfig load(Path path) throws IOException {
        return fromJson(Json.parse(Files.readAllBytes(path)).asObject());
    }

    public static ModelConfig fromJson(JsonObject config) {
        Family family = switch (config.getString("model_type")) {
            case "llama" -> Family.LLAMA;
            case "qwen3" -> Family.QWEN3;
            default -> throw invalid(config, "model_type", "must be llama or qwen3");
        };
        if (present(config, "rope_scaling")) {
            throw invalid(config, "rope_scaling", "is not supported");
        }
        for (String field : new String[]{"attention_bias", "mlp_bias", "use_sliding_window"}) {
            if (config.members().containsKey(field) && config.getBoolean(field)) {
                throw invalid(config, field, "is not supported");
            }
        }
        if (!config.members().containsKey("use_sliding_window") && present(config, "sliding_window")) {
            throw invalid(config, "sliding_window", "is not supported");
        }
        String activation = config.getString("hidden_act");
        if (!activation.equals("silu")) {
            throw invalid(config, "hidden_act", "must be silu");
        }
        if (!present(config, "tie_word_embeddings") || !config.getBoolean("tie_word_embeddings")) {
            throw invalid(config, "tie_word_embeddings", "must be true; only a tied lm_head is supported");
        }
        int hidden = positiveInt(config, "hidden_size");
        int heads = positiveInt(config, "num_attention_heads");
        int kvHeads = present(config, "num_key_value_heads")
                ? positiveInt(config, "num_key_value_heads") : heads;
        if (heads % kvHeads != 0) {
            throw invalid(config, "num_key_value_heads", "must divide num_attention_heads");
        }
        int headDimension;
        if (present(config, "head_dim")) {
            headDimension = positiveInt(config, "head_dim");
        } else {
            if (hidden % heads != 0) {
                throw invalid(config, "hidden_size", "must divide evenly by num_attention_heads when head_dim is absent");
            }
            headDimension = hidden / heads;
        }
        if (headDimension % 2 != 0) {
            throw invalid(config, "head_dim", "must be even for paired RoPE rotation");
        }
        return new ModelConfig(family, hidden, positiveInt(config, "intermediate_size"),
                positiveInt(config, "num_hidden_layers"), heads, kvHeads, headDimension,
                positiveInt(config, "vocab_size"), positiveDouble(config, "rms_norm_eps"),
                ropeTheta(config), positiveInt(config, "max_position_embeddings"),
                config.getBoolean("tie_word_embeddings"), activation);
    }

    private static double ropeTheta(JsonObject config) {
        boolean topPresent = config.members().containsKey("rope_theta");
        JsonObject parameters = present(config, "rope_parameters") ? config.getObject("rope_parameters") : null;
        if (parameters != null) {
            JsonValue type = parameters.members().get("rope_type");
            boolean defaultType = type == null || type instanceof JsonString text && text.value().equals("default");
            boolean knownKeys = parameters.members().keySet().stream()
                    .allMatch(key -> key.equals("rope_theta") || key.equals("rope_type"));
            if (!defaultType || !knownKeys) {
                throw invalid(config, "rope_parameters", "rope_parameters.rope_type must be default or absent; only rope_theta and rope_type are supported");
            }
        }
        boolean nestedPresent = parameters != null && parameters.members().containsKey("rope_theta");
        if (!topPresent && !nestedPresent) {
            throw invalid(config, "rope_theta", "is required at the top level or in rope_parameters");
        }
        double top = topPresent ? positiveDouble(config, "rope_theta") : 0;
        double nested = nestedPresent ? positiveDouble(parameters, "rope_theta") : 0;
        if (topPresent && nestedPresent && Double.compare(top, nested) != 0) {
            throw invalid(config, "rope_theta", "conflicts with rope_parameters.rope_theta");
        }
        return topPresent ? top : nested;
    }

    private static int positiveInt(JsonObject config, String field) {
        int value = config.getInt(field);
        if (value <= 0) {
            throw invalid(config, field, "must be positive");
        }
        return value;
    }

    private static double positiveDouble(JsonObject config, String field) {
        double value = config.getNumber(field).doubleValue();
        if (!Double.isFinite(value) || value <= 0) {
            throw invalid(config, field, "must be positive and finite");
        }
        return value;
    }

    private static boolean present(JsonObject config, String field) {
        JsonValue value = config.members().get(field);
        return value != null && !(value instanceof JsonNull);
    }

    private static JsonException invalid(JsonObject config, String field, String reason) {
        JsonValue value = config.members().get(field);
        return new JsonException("Field '" + field + "' " + reason,
                value == null ? config.byteOffset() : value.byteOffset());
    }
}
