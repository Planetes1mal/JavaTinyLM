package javatinylm.engine.safetensors;

import java.io.IOException;
import java.nio.file.Path;

public final class SafetensorsException extends IOException {
    public SafetensorsException(Path file, String tensorName, String message) {
        super(file + ": tensor '" + tensorName + "': " + message);
    }

    public SafetensorsException(Path file, String tensorName, String message, Throwable cause) {
        super(file + ": tensor '" + tensorName + "': " + message, cause);
    }
}
