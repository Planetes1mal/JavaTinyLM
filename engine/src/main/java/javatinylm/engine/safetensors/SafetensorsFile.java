package javatinylm.engine.safetensors;

import javatinylm.engine.json.Json;
import javatinylm.engine.json.JsonNumber;
import javatinylm.engine.json.JsonNull;
import javatinylm.engine.json.JsonObject;
import javatinylm.engine.json.JsonValue;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.regex.Pattern;

/** Owns a validated safetensors mapping and its shared, explicitly closed lifetime. */
public final class SafetensorsFile implements AutoCloseable {
    private static final long MAX_HEADER_BYTES = 100_000_000;
    private static final Pattern INTEGER_LITERAL = Pattern.compile("0|[1-9][0-9]*");
    private static final ValueLayout.OfLong LENGTH_LAYOUT =
            ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);

    private final Path path;
    private final Arena arena;
    private final List<Tensor> tensors;
    private final Map<String, Tensor> byName;
    private final Map<String, String> metadata;

    private SafetensorsFile(Path path, Arena arena, List<Tensor> tensors, Map<String, String> metadata) {
        this.path = path;
        this.arena = arena;
        this.tensors = List.copyOf(tensors);
        var names = new LinkedHashMap<String, Tensor>();
        for (Tensor tensor : tensors) {
            names.put(tensor.name(), tensor);
        }
        byName = Collections.unmodifiableMap(names);
        this.metadata = Collections.unmodifiableMap(new LinkedHashMap<>(metadata));
    }

    /** Maps and validates a local file; on failure the temporary mapping is released. */
    public static SafetensorsFile open(Path path) throws IOException {
        Arena arena = Arena.ofShared();
        boolean opened = false;
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = channel.size();
            if (size < Long.BYTES) {
                throw invalid(path, "<header>", "File is shorter than the 8-byte length prefix");
            }
            MemorySegment mapped = channel.map(FileChannel.MapMode.READ_ONLY, 0, size, arena);
            long headerLength = mapped.get(LENGTH_LAYOUT, 0);
            if (headerLength < 0 || headerLength > MAX_HEADER_BYTES) {
                throw invalid(path, "<header>", "Unsigned header length exceeds 100 MB");
            }
            if (headerLength > size - Long.BYTES) {
                throw invalid(path, "<header>", "Header extends beyond the file");
            }
            byte[] header = mapped.asSlice(Long.BYTES, headerLength).toArray(ValueLayout.JAVA_BYTE);
            if (header.length == 0 || header[0] != '{') {
                throw invalid(path, "<header>", "Header must start with '{'");
            }
            JsonObject object;
            try {
                object = Json.parse(header).asObject();
            } catch (IllegalArgumentException exception) {
                throw new SafetensorsException(path, "<header>", exception.getMessage(), exception);
            }
            long dataStart = Long.BYTES + headerLength;
            long dataLength = size - dataStart;
            var spans = new ArrayList<Span>();
            var metadata = new LinkedHashMap<String, String>();
            for (var member : object.members().entrySet()) {
                String name = member.getKey();
                try {
                    if (name.equals("__metadata__") && member.getValue() instanceof JsonNull) {
                        continue;
                    }
                    JsonObject descriptor = member.getValue().asObject();
                    if (name.equals("__metadata__")) {
                        for (String key : descriptor.members().keySet()) {
                            metadata.put(key, descriptor.getString(key));
                        }
                        continue;
                    }
                    String dtypeName = descriptor.getString("dtype");
                    DType dtype;
                    try {
                        dtype = DType.valueOf(dtypeName);
                    } catch (IllegalArgumentException exception) {
                        throw invalid(path, name, "Unknown dtype " + dtypeName);
                    }
                    List<Long> shape = integers(descriptor, "shape");
                    List<Long> offsets = integers(descriptor, "data_offsets");
                    if (offsets.size() != 2) {
                        throw invalid(path, name, "data_offsets must contain exactly two integers");
                    }
                    long begin = offsets.get(0);
                    long end = offsets.get(1);
                    if (begin < 0 || end < begin || end > dataLength) {
                        throw invalid(path, name, "Invalid data_offsets [" + begin + ", " + end + "]");
                    }
                    Tensor tensor = new Tensor(name, dtype, shape, mapped.asSlice(dataStart + begin, end - begin));
                    spans.add(new Span(begin, end, tensor));
                } catch (IllegalArgumentException | ArithmeticException exception) {
                    throw new SafetensorsException(path, name, exception.getMessage(), exception);
                }
            }
            spans.sort(Comparator.comparingLong(Span::begin).thenComparingLong(Span::end));
            long cursor = 0;
            for (Span span : spans) {
                if (span.begin() != cursor) {
                    throw invalid(path, span.tensor().name(), "Gap or overlap at data offset " + cursor);
                }
                cursor = span.end();
            }
            if (cursor != dataLength) {
                throw invalid(path, "<data>", "Unindexed trailing data: " + (dataLength - cursor) + " bytes");
            }
            SafetensorsFile file = new SafetensorsFile(path, arena,
                    spans.stream().map(Span::tensor).toList(), metadata);
            opened = true;
            return file;
        } finally {
            if (!opened) {
                arena.close();
            }
        }
    }

    /** Returns a named tensor or throws NoSuchElementException identifying the file and name. */
    public Tensor tensor(String name) {
        Tensor tensor = byName.get(name);
        if (tensor == null) {
            throw new NoSuchElementException(path + ": missing tensor '" + name + "'");
        }
        return tensor;
    }

    /** Returns immutable tensor views sorted by data offset; empty slices precede nonempty ties. */
    public List<Tensor> tensors() {
        return tensors;
    }

    /** Returns the immutable string metadata, or an empty map if none was present. */
    public Map<String, String> metadata() {
        return metadata;
    }

    /** Releases the mapping once; repeated calls are harmless and retained data views become invalid. */
    @Override
    public synchronized void close() {
        if (arena.scope().isAlive()) {
            arena.close();
        }
    }

    private static List<Long> integers(JsonObject object, String key) {
        var values = new ArrayList<Long>();
        for (JsonValue value : object.getArray(key).values()) {
            if (!(value instanceof JsonNumber number) || !INTEGER_LITERAL.matcher(number.literal()).matches()) {
                throw new IllegalArgumentException("Key '" + key + "' must contain integer literals at byte offset " + value.byteOffset());
            }
            values.add(number.longValueExact());
        }
        return values;
    }

    private static SafetensorsException invalid(Path path, String name, String message) {
        return new SafetensorsException(path, name, message);
    }

    private record Span(long begin, long end, Tensor tensor) { }
}
