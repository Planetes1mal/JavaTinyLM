package javatinylm.engine.safetensors;

import java.io.IOException;
import java.nio.file.Path;

/** A format error identifying the file and tensor, or a named header/data section. */
public final class SafetensorsException extends IOException {
    /** Creates a format error; tensorName may be a section such as &lt;header&gt;. */
    public SafetensorsException(Path file, String tensorName, String message) {
        super(file + ": tensor '" + tensorName + "': " + message);
    }

    /** Creates a format error retaining the underlying parse or arithmetic failure. */
    public SafetensorsException(Path file, String tensorName, String message, Throwable cause) {
        super(file + ": tensor '" + tensorName + "': " + message, cause);
    }
}
