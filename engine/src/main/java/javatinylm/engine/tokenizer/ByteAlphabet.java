package javatinylm.engine.tokenizer;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;

final class ByteAlphabet {
    private static final char[] ENCODE = new char[256];
    private static final int[] DECODE = new int[512];

    static {
        Arrays.fill(DECODE, -1);
        int extra = 256;
        for (int b = 0; b < 256; b++) {
            boolean direct = b >= 33 && b <= 126 || b >= 161 && b <= 172 || b >= 174;
            char c = (char) (direct ? b : extra++);
            ENCODE[b] = c;
            DECODE[c] = b;
        }
    }

    private ByteAlphabet() { }

    static char character(int b) {
        return ENCODE[b];
    }

    static int byteValue(char c) {
        return c < DECODE.length ? DECODE[c] : -1;
    }

    static String encode(String text) {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        char[] result = new char[bytes.length];
        for (int i = 0; i < bytes.length; i++) result[i] = ENCODE[bytes[i] & 255];
        return new String(result);
    }

    static byte[] decode(String token) {
        byte[] result = new byte[token.length()];
        for (int i = 0; i < token.length(); i++) {
            int value = byteValue(token.charAt(i));
            if (value < 0) throw new IllegalArgumentException("Token contains a character outside the ByteLevel alphabet");
            result[i] = (byte) value;
        }
        return result;
    }

    static byte[] decodeAdded(String token) {
        byte[] result = new byte[token.length()];
        for (int i = 0; i < token.length(); i++) {
            int value = byteValue(token.charAt(i));
            // ByteLevel falls back for the entire token if any character is outside its alphabet.
            if (value < 0) return token.getBytes(StandardCharsets.UTF_8);
            result[i] = (byte) value;
        }
        return result;
    }
}
