"""Compare Lean's stored-value decoder to Python's IEEE struct reader."""

from fractions import Fraction
import math
import random
import struct
import subprocess


def decoded(raw):
    fmt = {2: "<e", 4: "<f", 8: "<d"}[len(raw)]
    x, = struct.unpack(fmt, raw)
    return str(Fraction(x)) if math.isfinite(x) else "nonfinite"


def wide_words():
    rng = random.Random(2761)
    for bits, exponent in ((32, 8), (64, 11)):
        fraction = bits - exponent - 1
        # Zeros, subnormals, the normal transition, 1, infinities and NaNs.
        for sign in (0, 1):
            for e in (0, 1, 2**(exponent-1)-1, 2**exponent-2, 2**exponent-1):
                for mantissa in (0, 1, 2**fraction-1):
                    word = (sign << (bits - 1)) | (e << fraction) | mantissa
                    yield word.to_bytes(bits // 8, "little")
        for _ in range(512):
            yield rng.randbytes(bits // 8)


def main():
    words = list(wide_words())
    data = "".join(" ".join(map(str, w)) + "\n" for w in words)
    result = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", "--run", "tests/Decode.lean"],
                            input=data, text=True, stdout=subprocess.PIPE, check=True, timeout=90)
    lines = result.stdout.splitlines()
    if len(lines) != 65536 + len(words):
        raise ValueError("unexpected decoder output length")
    for n in range(65536):
        bs = n.to_bytes(2, "little")
        expected = decoded(bs) + " " + decoded(b"\0\0" + bs)
        if lines[n] != expected:
            raise ValueError(f"wrong F16 or BF16 decoding for {bs.hex()}")
    for actual, raw in zip(lines[65536:], words, strict=True):
        if actual != decoded(raw):
            raise ValueError(f"wrong decoding for {raw.hex()}")
    print(f"Compared all F16 and BF16 words and {len(words)} F32/F64 words against struct.")


if __name__ == "__main__":
    main()
