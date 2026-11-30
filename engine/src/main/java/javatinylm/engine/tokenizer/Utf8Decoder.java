package javatinylm.engine.tokenizer;

import java.util.Arrays;

final class Utf8Decoder {
    private byte[] pending = new byte[0];

    /** Decodes a complete byte sequence without using the incremental decoder or its pending state. */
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

    String push(byte[] bytes, boolean finish) {
        byte[] input = Arrays.copyOf(pending, pending.length + bytes.length);
        System.arraycopy(bytes, 0, input, pending.length, bytes.length);
        var output = new StringBuilder();
        int at = 0;
        while (at < input.length) {
            int lead = input[at] & 255;
            if (lead < 128) {
                output.append((char) lead);
                at++;
                continue;
            }
            int needed = lead >= 0xC2 && lead <= 0xDF ? 2
                    : lead >= 0xE0 && lead <= 0xEF ? 3 : lead >= 0xF0 && lead <= 0xF4 ? 4 : 0;
            if (needed == 0) {
                output.append('\uFFFD');
                at++;
                continue;
            }
            int valid = 1;
            int codePoint = lead & (0x7F >> needed);
            while (valid < needed && at + valid < input.length) {
                int b = input[at + valid] & 255;
                boolean continuation = b >= 0x80 && b <= 0xBF;
                if (valid == 1) {
                    continuation &= !(lead == 0xE0 && b < 0xA0 || lead == 0xED && b >= 0xA0
                            || lead == 0xF0 && b < 0x90 || lead == 0xF4 && b >= 0x90);
                }
                if (!continuation) break;
                codePoint = (codePoint << 6) | (b & 63);
                valid++;
            }
            if (valid == needed) {
                output.appendCodePoint(codePoint);
                at += needed;
            } else if (at + valid == input.length && !finish) {
                break;
            } else {
                output.append('\uFFFD');
                at += valid;
            }
        }
        pending = Arrays.copyOfRange(input, at, input.length);
        return output.toString();
    }
}
