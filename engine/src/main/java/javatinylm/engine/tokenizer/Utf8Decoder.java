package javatinylm.engine.tokenizer;

final class Utf8Decoder {
    /** Decodes a complete byte sequence. */
    static String decode(byte[] bytes) {
        var output = new StringBuilder();
        int remaining = 0, codePoint = 0, lower = 0x80, upper = 0xBF;
        for (byte raw : bytes) {
            int b = raw & 255;
            if (remaining > 0) {
                if (b >= lower && b <= upper) {
                    codePoint = (codePoint << 6) | (b & 63);
                    if (--remaining == 0) output.appendCodePoint(codePoint);
                    lower = 0x80;
                    upper = 0xBF;
                    continue;
                }
                output.append('\uFFFD');
                remaining = 0;
                // The invalid continuation may itself start the next character.
            }
            lower = 0x80;
            upper = 0xBF;
            if (b < 0x80) {
                output.append((char) b);
            } else if (b >= 0xC2 && b <= 0xDF) {
                codePoint = b & 0x1F;
                remaining = 1;
            } else if (b >= 0xE0 && b <= 0xEF) {
                codePoint = b & 0x0F;
                remaining = 2;
                if (b == 0xE0) lower = 0xA0;
                if (b == 0xED) upper = 0x9F;
            } else if (b >= 0xF0 && b <= 0xF4) {
                codePoint = b & 7;
                remaining = 3;
                if (b == 0xF0) lower = 0x90;
                if (b == 0xF4) upper = 0x8F;
            } else {
                output.append('\uFFFD');
            }
        }
        if (remaining > 0) output.append('\uFFFD');
        return output.toString();
    }
}
