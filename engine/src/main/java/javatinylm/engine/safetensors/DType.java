package javatinylm.engine.safetensors;

/** Storage types published by safetensors 0.8; recognition does not imply element conversion support. */
public enum DType {
    /** One byte per boolean. */
    BOOL(8),
    /** Packed four-bit float. */
    F4(4),
    /** Packed six-bit float with two exponent bits. */
    F6_E2M3(6),
    /** Packed six-bit float with three exponent bits. */
    F6_E3M2(6),
    /** Unsigned eight-bit integer. */
    U8(8),
    /** Signed eight-bit integer. */
    I8(8),
    /** Eight-bit float with five exponent bits. */
    F8_E5M2(8),
    /** Eight-bit float with four exponent bits. */
    F8_E4M3(8),
    /** Eight-bit exponent-only float. */
    F8_E8M0(8),
    /** Eight-bit E4M3 finite-only, unsigned-zero float. */
    F8_E4M3FNUZ(8),
    /** Eight-bit E5M2 finite-only, unsigned-zero float. */
    F8_E5M2FNUZ(8),
    /** Signed sixteen-bit integer. */
    I16(16),
    /** Unsigned sixteen-bit integer. */
    U16(16),
    /** IEEE binary16 float. */
    F16(16),
    /** Bfloat16, exactly widenable to float32. */
    BF16(16),
    /** Signed thirty-two-bit integer. */
    I32(32),
    /** Unsigned thirty-two-bit integer. */
    U32(32),
    /** IEEE binary32 float. */
    F32(32),
    /** Complex value with two binary32 components. */
    C64(64),
    /** IEEE binary64 float. */
    F64(64),
    /** Signed sixty-four-bit integer. */
    I64(64),
    /** Unsigned sixty-four-bit integer. */
    U64(64);

    private final int bits;

    DType(int bits) {
        this.bits = bits;
    }

    /** Returns the storage bits per element, including packed types. */
    public int bits() {
        return bits;
    }

    /** Computes the payload size exactly, rejecting overflow and partial final bytes. */
    public long byteSize(long elements) {
        if (elements < 0) {
            throw new IllegalArgumentException("Negative element count");
        }
        if (bits % 8 == 0) {
            return Math.multiplyExact(elements, bits / 8);
        }
        long totalBits = Math.multiplyExact(elements, bits);
        if (totalBits % 8 != 0) {
            throw new IllegalArgumentException("Dtype " + this + " payload is not byte-aligned");
        }
        return totalBits / 8;
    }
}
