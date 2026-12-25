#!/usr/bin/env python3
"""Independent pure-Python M3 oracle for field-iop (`bits.rs`, `nonlin.rs`, `argmax.rs`).

Re-implements every Goldilocks field, cubic extension Fp3, BLAKE3 Fiat-Shamir transcript,
multilinear extension, public indicator (`Prefix_{< Y}~`, `I_causal~`, `ArgmaxBelow~`),
`ZeroCheck`, `LogUp`, `RowSumCheck`, `DualDomain`, and `Argmax` verifier from scratch in
pure Python alongside independent pure-integer reference evaluators for `round_rne`,
`bf16_add`, `bf16_mul`, `row_alignment`, `rsqrt`, `recip`, `exp_nonpos`, `gelu_new`,
`v_q20`, `LayerNorm`, `CausalSoftmax`, and strict lowest-index `argmax`.

Always rebuilds `prover-cli` (`cargo build --offline --release -p prover-cli`), verifies
every proof and post-challenge transcript state emitted by `prover-cli m3-oracle-dump`,
and confirms rejection of adversarial cheating-prover mutations across all M3 primitives.
"""

from __future__ import annotations

import copy
import json
import pathlib
import struct
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
P = (1 << 64) - (1 << 32) + 1
INV_TWO = (P + 1) // 2
MAX_SUMCHECK_DEGREE = 16

LN2_Q24 = 11_629_080
BF16_LN_EPS = 0x3728
BF16_ONE = 0x3F80

RSQRT_EVEN_COEFFS = [
    [268_435_456, -1_048_431, 6_086, -33],
    [253_083_322, -878_648, 4_538, -22],
    [240_095_937, -750_228, 3_493, -16],
    [228_922_504, -650_301, 2_755, -11],
    [219_176_617, -570_740, 2_219, -8],
    [210_578_086, -506_174, 1_818, -6],
    [202_918_124, -452_926, 1_511, -5],
    [196_037_534, -408_399, 1_272, -4],
]

RSQRT_ODD_COEFFS = [
    [189_812_469, -741_322, 4_299, -23],
    [178_956_933, -621_298, 3_209, -16],
    [169_773_465, -530_491, 2_470, -11],
    [161_872_655, -459_832, 1_948, -8],
    [154_981_272, -403_574, 1_569, -6],
    [148_901_193, -357_919, 1_285, -5],
    [143_484_781, -320_267, 1_068, -4],
    [138_619_469, -288_782, 900, -3],
]

RECIP_COEFFS = [
    [268_435_456, -2_096_632, 16_176, -103],
    [238_609_115, -1_656_625, 11_377, -65],
    [214_748_257, -1_341_946, 8_310, -44],
    [195_225_718, -1_109_092, 6_253, -30],
    [178_956_926, -931_972, 4_822, -22],
    [165_191_020, -794_123, 3_796, -16],
    [153_391_668, -684_739, 3_042, -12],
    [143_165_561, -596_491, 2_475, -9],
]

EXP_NEG_COEFFS = [
    [70_368_663_463_571, -17_177_340_396, 2_084_686, -151],
    [54_803_170_209_118, -13_377_726_152, 1_623_555, -117],
    [42_680_751_873_656, -10_418_583_603, 1_264_426, -91],
]

GELU_G_COEFFS = [
    [304_180_661, 1_810_555, 701, 12],
    [3_080_354_595, 13_805_290, 14_126, 56],
    [21_291_938_720, 75_649_549, 89_973, 168],
    [106_096_059_808, 305_398_069, 343_215, 349],
    [399_351_686_152, 935_319_325, 900_167, 474],
    [1_177_937_027_508, 2_223_310_830, 1_680_307, 277],
    [2_793_973_001_216, 4_141_544_769, 2_142_240, -353],
    [5_428_574_826_575, 6_037_794_756, 1_557_601, -984],
    [8_796_093_022_208, 6_858_871_584, -45_724, -985],
    [12_163_536_018_459, 6_057_476_527, -1_599_160, -354],
    [14_798_280_357_351, 4_161_527_793, -2_104_894, 276],
    [16_414_342_858_897, 2_229_950_304, -1_628_419, 474],
    [17_192_870_992_061, 931_599_846, -880_001, 350],
    [17_486_082_150_898, 299_614_958, -347_595, 168],
    [17_570_876_753_626, 71_983_469, -99_566, 56],
    [17_589_095_202_851, 12_352_749, -19_907, 13],
]


def require(cond: bool, msg: str) -> None:
    """Unconditional check that survives `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# 1. Pure-Python BLAKE3 (standard + XOF)
# ---------------------------------------------------------------------------

_B3_IV = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]
_B3_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
_CHUNK_START = 1 << 0
_CHUNK_END = 1 << 1
_PARENT = 1 << 2
_ROOT = 1 << 3


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _b3_g(s: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    s[a] = (s[a] + s[b] + mx) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + my) & 0xFFFFFFFF
    s[d] = _rotr32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & 0xFFFFFFFF
    s[b] = _rotr32(s[b] ^ s[c], 7)


def _b3_round(s: list[int], m: list[int]) -> None:
    _b3_g(s, 0, 4, 8, 12, m[0], m[1])
    _b3_g(s, 1, 5, 9, 13, m[2], m[3])
    _b3_g(s, 2, 6, 10, 14, m[4], m[5])
    _b3_g(s, 3, 7, 11, 15, m[6], m[7])
    _b3_g(s, 0, 5, 10, 15, m[8], m[9])
    _b3_g(s, 1, 6, 11, 12, m[10], m[11])
    _b3_g(s, 2, 7, 8, 13, m[12], m[13])
    _b3_g(s, 3, 4, 9, 14, m[14], m[15])


def _b3_compress(cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int) -> list[int]:
    s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        _B3_IV[0], _B3_IV[1], _B3_IV[2], _B3_IV[3],
        counter & 0xFFFFFFFF, (counter >> 32) & 0xFFFFFFFF, block_len, flags,
    ]
    m = list(block_words)
    for r in range(7):
        _b3_round(s, m)
        if r < 6:
            m = [m[i] for i in _B3_PERM]
    for i in range(8):
        s[i] ^= s[i + 8]
        s[i + 8] ^= cv[i]
    return s


def _words_from_bytes(b: bytes) -> list[int]:
    padded = b + b"\x00" * (64 - len(b))
    return list(struct.unpack("<16I", padded))


class Blake3Hasher:
    """Incremental streaming pure-Python BLAKE3 hasher (exact match with blake3 crate)."""

    def __init__(self) -> None:
        self.stack: list[list[int]] = []
        self.chunk_counter: int = 0
        self.chunk_cv: list[int] = _B3_IV[:]
        self.chunk_blocks: int = 0
        self.block_buf: bytearray = bytearray()

    def _push_chunk_cv(self, cv: list[int]) -> None:
        self.chunk_counter += 1
        total = self.chunk_counter
        cur = cv
        while (total & 1) == 0:
            left = self.stack.pop()
            cur = _b3_compress(_B3_IV, left + cur, 0, 64, _PARENT)[:8]
            total >>= 1
        self.stack.append(cur)

    def update(self, data: bytes) -> None:
        pos = 0
        n = len(data)
        while pos < n:
            if self.chunk_blocks == 16 and len(self.block_buf) == 64:
                # Current chunk is full (1024 bytes) and more data is arriving: finalize chunk!
                flags = _CHUNK_END | (_CHUNK_START if self.chunk_blocks == 1 else 0)
                # Note: chunk_blocks == 16 means 15 prior blocks already compressed, 16th is in block_buf
                flags = _CHUNK_END
                words = _words_from_bytes(bytes(self.block_buf))
                out_cv = _b3_compress(self.chunk_cv, words, self.chunk_counter, 64, flags)[:8]
                self._push_chunk_cv(out_cv)
                self.chunk_cv = _B3_IV[:]
                self.chunk_blocks = 0
                self.block_buf.clear()
            elif len(self.block_buf) == 64:
                # Full 64-byte block within chunk and more bytes arriving in this chunk.
                flags = _CHUNK_START if self.chunk_blocks == 1 else 0
                words = _words_from_bytes(bytes(self.block_buf))
                self.chunk_cv = _b3_compress(self.chunk_cv, words, self.chunk_counter, 64, flags)[:8]
                self.block_buf.clear()

            take = min(64 - len(self.block_buf), n - pos)
            if len(self.block_buf) == 0:
                self.chunk_blocks += 1
            self.block_buf.extend(data[pos : pos + take])
            pos += take

    def _root_params(self) -> tuple[list[int], list[int], int, int]:
        if self.chunk_blocks == 0:
            return (_B3_IV[:], [0] * 16, 0, _CHUNK_START | _CHUNK_END)
        flags = _CHUNK_END | (_CHUNK_START if self.chunk_blocks == 1 else 0)
        words = _words_from_bytes(bytes(self.block_buf))
        blen = len(self.block_buf)
        if not self.stack:
            return (self.chunk_cv, words, blen, flags)
        cur = _b3_compress(self.chunk_cv, words, self.chunk_counter, blen, flags)[:8]
        st = self.stack[:]
        while len(st) > 1:
            left = st.pop()
            cur = _b3_compress(_B3_IV, left + cur, 0, 64, _PARENT)[:8]
        left = st.pop()
        return (_B3_IV[:], left + cur, 64, _PARENT)

    def finalize_bytes(self, out_len: int = 32) -> bytes:
        cv, words, blen, flags = self._root_params()
        buf = bytearray()
        counter = 0
        while len(buf) < out_len:
            block = _b3_compress(cv, words, counter, blen, flags | _ROOT)
            buf.extend(struct.pack("<16I", *block))
            counter += 1
        return bytes(buf[:out_len])


def blake3_hash(data: bytes) -> bytes:
    h = Blake3Hasher()
    h.update(data)
    return h.finalize_bytes(32)


def blake3_xof(data: bytes, out_len: int) -> bytes:
    h = Blake3Hasher()
    h.update(data)
    return h.finalize_bytes(out_len)


# ---------------------------------------------------------------------------
# 2. Goldilocks Fp, cubic Fp3 = Fp[u]/(u^3 - u - 1), Transcript, MLEs
# ---------------------------------------------------------------------------

Fp3 = tuple[int, int, int]
FP3_ZERO: Fp3 = (0, 0, 0)
FP3_ONE: Fp3 = (1, 0, 0)
FP3_U: Fp3 = (0, 1, 0)
FP3_U2: Fp3 = (0, 0, 1)


def fp3_from_base(x: int) -> Fp3:
    return (x % P, 0, 0)


def fp3_add(a: Fp3, b: Fp3) -> Fp3:
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def fp3_sub(a: Fp3, b: Fp3) -> Fp3:
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def fp3_mul_base(a: Fp3, s: int) -> Fp3:
    s %= P
    return ((a[0] * s) % P, (a[1] * s) % P, (a[2] * s) % P)


def fp3_mul(a: Fp3, b: Fp3) -> Fp3:
    a0, a1, a2 = a
    b0, b1, b2 = b
    d0 = (a0 * b0) % P
    d1 = (a0 * b1 + a1 * b0) % P
    d2 = (a0 * b2 + a1 * b1 + a2 * b0) % P
    d3 = (a1 * b2 + a2 * b1) % P
    d4 = (a2 * b2) % P
    return ((d0 + d3) % P, (d1 + d3 + d4) % P, (d2 + d4) % P)


def fp3_inv(a: Fp3) -> Fp3:
    a0, a1, a2 = a
    require(a != FP3_ZERO, "fp3_inv division by zero")
    a02 = (a0 + a2) % P
    c0 = (a02 * a02 - a1 * ((a1 + a2) % P)) % P
    c1 = (a2 * a2 - a0 * a1) % P
    c2 = (a1 * a1 - a2 * a02) % P
    norm = (a0 * c0 + a1 * c2 + a2 * c1) % P
    require(norm != 0, "fp3_inv zero norm")
    inv_n = pow(norm, P - 2, P)
    return ((c0 * inv_n) % P, (c1 * inv_n) % P, (c2 * inv_n) % P)


def fp3_to_le_bytes(a: Fp3) -> bytes:
    return struct.pack("<3Q", a[0], a[1], a[2])


def fp3_combine_limbs(limbs: list[Fp3]) -> Fp3:
    return fp3_add(limbs[0], fp3_add(fp3_mul(FP3_U, limbs[1]), fp3_mul(FP3_U2, limbs[2])))


def parse_fp3(v: list[int]) -> Fp3:
    require(len(v) == 3, "fp3 must have 3 limbs")
    for x in v:
        require(0 <= x < P, f"non-canonical limb {x}")
    return (v[0], v[1], v[2])


class Blake3Transcript:
    def __init__(self, tag: bytes) -> None:
        self.hasher = Blake3Hasher()
        self.hasher.update(b"gpt2-zk-transcript-v1")
        self.hasher.update(struct.pack("<Q", len(tag)))
        self.hasher.update(tag)

    def absorb_bytes(self, label: bytes, data: bytes) -> None:
        self.hasher.update(b"\x01")
        self.hasher.update(struct.pack("<Q", len(label)))
        self.hasher.update(label)
        self.hasher.update(struct.pack("<Q", len(data)))
        self.hasher.update(data)

    def absorb_u64(self, label: bytes, val: int) -> None:
        self.absorb_bytes(label, struct.pack("<Q", val))

    def absorb_fp3(self, label: bytes, val: Fp3) -> None:
        self.absorb_bytes(label, fp3_to_le_bytes(val))

    def absorb_u32_slice(self, label: bytes, vals: list[int]) -> None:
        self.absorb_bytes(label, b"".join(struct.pack("<I", v) for v in vals))

    def squeeze_fp3(self, label: bytes) -> Fp3:
        self.hasher.update(b"\x02")
        self.hasher.update(struct.pack("<Q", len(label)))
        self.hasher.update(label)
        xof_len = 128
        xof = self.hasher.finalize_bytes(xof_len)
        coords: list[int] = []
        off = 0
        while len(coords) < 3:
            if off + 8 > len(xof):
                xof_len *= 2
                xof = self.hasher.finalize_bytes(xof_len)
            v = struct.unpack_from("<Q", xof, off)[0]
            off += 8
            if v < P:
                coords.append(v)
        out: Fp3 = (coords[0], coords[1], coords[2])
        self.hasher.update(b"\x03")
        self.hasher.update(fp3_to_le_bytes(out))
        return out


def mle_digest(evals: list[int]) -> bytes:
    n = len(evals)
    require(n > 0 and (n & (n - 1)) == 0, "MLE len must be power of 2")
    num_vars = n.bit_length() - 1
    buf = bytearray(b"gpt2-zk-mle-fp-v1")
    buf.extend(struct.pack("<Q", num_vars))
    for v in evals:
        require(0 <= v < P, "non-canonical MLE entry")
        buf.extend(struct.pack("<Q", v))
    return blake3_hash(bytes(buf))


def logup_table_digest(tbl: dict) -> bytes:
    buf = bytearray(b"gpt2-zk-logup-table-v1")
    name = tbl["name"].encode("utf-8")
    buf.extend(struct.pack("<Q", len(name)))
    buf.extend(name)
    buf.extend(struct.pack("<Q", tbl["table_vars"]))
    buf.extend(struct.pack("<Q", tbl["width"]))
    for col in tbl["cols"]:
        buf.extend(mle_digest(col))
    return blake3_hash(bytes(buf))


def logup_spec_digest(
    q_low_vars: int,
    q_high_vars: int,
    table: dict,
    active_masks: list[dict | None],
) -> bytes:
    h = Blake3Hasher()
    h.update(b"gpt2-zk-logup-spec-v1")
    h.update(struct.pack("<2Q", q_low_vars, q_high_vars))
    h.update(logup_table_digest(table))
    h.update(struct.pack("<Q", len(active_masks)))
    for mask in active_masks:
        if mask is not None:
            h.update(b"\x01")
            pub_col_update_hasher(h, mask)
        else:
            h.update(b"\x00")
    return h.finalize_bytes(32)


_SCOPE_BYTE = {"full": 0, "high": 1, "low": 2}
_VAR_BYTE = {"fp": 0, "fp3": 1, "pub": 2}


def pub_col_update_hasher(h: Blake3Hasher, p: dict) -> None:
    k = p["kind"]
    if k == "one":
        h.update(b"\x00")
    elif k == "row_range":
        h.update(b"\x01" + struct.pack("<2Q", p["lo"], p["hi"]))
    elif k == "col_range":
        h.update(b"\x02" + struct.pack("<2Q", p["lo"], p["hi"]))
    elif k == "active_rect":
        h.update(b"\x03" + struct.pack("<4Q", p["row_lo"], p["row_hi"], p["col_lo"], p["col_hi"]))
    elif k == "causal_triangle":
        h.update(b"\x04" + struct.pack("<Q", p["active_len"]))
    elif k == "argmax_below":
        h.update(b"\x05" + struct.pack("<2Q", p["row_offset"], len(p["y_star"])))
        for y in p["y_star"]:
            h.update(struct.pack("<I", y))
    elif k == "explicit":
        h.update(b"\x06" + mle_digest(p["evals"]))
    else:
        raise RuntimeError(f"unknown pub_col kind for digest: {k}")


def zc_spec_digest(
    low_vars: int,
    high_vars: int,
    fp_scopes: list[str],
    fp3_scopes: list[str],
    pub_cols: list[dict],
    constraints: list[list[dict]],
) -> bytes:
    h = Blake3Hasher()
    h.update(b"gpt2-zk-zc-spec-v1")
    h.update(struct.pack("<2Q", low_vars, high_vars))
    h.update(struct.pack("<Q", len(fp_scopes)))
    for sc in fp_scopes:
        h.update(bytes([_SCOPE_BYTE[sc]]))
    h.update(struct.pack("<Q", len(fp3_scopes)))
    for sc in fp3_scopes:
        h.update(bytes([_SCOPE_BYTE[sc]]))
    h.update(struct.pack("<Q", len(pub_cols)))
    for p in pub_cols:
        pub_col_update_hasher(h, p)
    h.update(struct.pack("<Q", len(constraints)))
    for c in constraints:
        h.update(struct.pack("<Q", len(c)))
        for m in c:
            h.update(fp3_to_le_bytes(parse_fp3(m["c"])))
            h.update(struct.pack("<Q", len(m["v"])))
            for kind, idx in m["v"]:
                h.update(bytes([_VAR_BYTE[kind]]) + struct.pack("<Q", idx))
    return h.finalize_bytes(32)


def circ_spec_digest(spec: dict) -> bytes:
    h = Blake3Hasher()
    h.update(b"gpt2-zk-circ-spec-v1")
    h.update(
        zc_spec_digest(
            spec["low_vars"],
            spec["high_vars"],
            spec["col_scopes"],
            [],
            spec["pub_cols"],
            spec["constraints"],
        )
    )
    h.update(struct.pack("<Q", len(spec["tables"])))
    for t in spec["tables"]:
        h.update(logup_table_digest(t))
    h.update(struct.pack("<Q", len(spec["lookups"])))
    for q in spec["lookups"]:
        h.update(struct.pack("<2Q", q["table"], len(q["cols"])))
        for cid in q["cols"]:
            h.update(struct.pack("<Q", cid))
        if q["mask"] is not None:
            h.update(b"\x01")
            pub_col_update_hasher(h, q["mask"])
        else:
            h.update(b"\x00")
    return h.finalize_bytes(32)


def dd_spec_digest(spec: dict) -> bytes:
    h = Blake3Hasher()
    h.update(b"gpt2-zk-dd-spec-v1")
    h.update(circ_spec_digest(spec["row_circuit"]))
    if spec["col_circuit"] is not None:
        h.update(b"\x01")
        h.update(circ_spec_digest(spec["col_circuit"]))
    else:
        h.update(b"\x00")
    h.update(circ_spec_digest(spec["cell_circuit"]))
    h.update(struct.pack("<Q", len(spec["high_wires"])))
    for cc, sc in spec["high_wires"]:
        h.update(struct.pack("<2Q", cc, sc))
    h.update(struct.pack("<Q", len(spec["low_wires"])))
    for cc, sc in spec["low_wires"]:
        h.update(struct.pack("<2Q", cc, sc))
    h.update(struct.pack("<Q", len(spec["row_sums"])))
    for rs in spec["row_sums"]:
        h.update(struct.pack("<2Q", rs["cell_col"], len(rs["rhs_row_cols"])))
        for rc, coeff in rs["rhs_row_cols"]:
            h.update(struct.pack("<2Q", rc, coeff))
        h.update(struct.pack("<Q", len(rs["rhs_row_pubs"])))
        for p, coeff in rs["rhs_row_pubs"]:
            pub_col_update_hasher(h, p)
            h.update(struct.pack("<Q", coeff))
    return h.finalize_bytes(32)


def eq_eval(a: list[Fp3], b: list[Fp3]) -> Fp3:
    require(len(a) == len(b), "eq_eval length mismatch")
    acc = FP3_ONE
    for ai, bi in zip(a, b):
        term = fp3_add(fp3_mul(ai, bi), fp3_mul(fp3_sub(FP3_ONE, ai), fp3_sub(FP3_ONE, bi)))
        acc = fp3_mul(acc, term)
    return acc


def eq_eval_point_index(r: list[Fp3], idx: int) -> Fp3:
    acc = FP3_ONE
    for k, rk in enumerate(r):
        acc = fp3_mul(acc, rk if ((idx >> k) & 1) else fp3_sub(FP3_ONE, rk))
    return acc


def eq_table(r: list[Fp3]) -> list[Fp3]:
    tbl = [FP3_ONE]
    for rk in r:
        om = fp3_sub(FP3_ONE, rk)
        nxt = [FP3_ZERO] * (len(tbl) * 2)
        for i, v in enumerate(tbl):
            nxt[i] = fp3_mul(v, om)
            nxt[i + len(tbl)] = fp3_mul(v, rk)
        tbl = nxt
    return tbl


def mle_eval_fp(evals: list[int], pt: list[Fp3]) -> Fp3:
    require(len(evals) == (1 << len(pt)), "mle_eval_fp len mismatch")
    eq = eq_table(pt)
    acc = FP3_ZERO
    for v, w in zip(evals, eq):
        if v:
            acc = fp3_add(acc, fp3_mul_base(w, v))
    return acc


def prefix_lt_eval(r: list[Fp3], bound: int) -> Fp3:
    m = len(r)
    limit = 1 << m
    require(0 <= bound <= limit, "prefix_lt_eval bound out of range")
    if bound == 0:
        return FP3_ZERO
    if bound == limit:
        return FP3_ONE
    acc = FP3_ZERO
    eq_p = FP3_ONE
    for k in range(m - 1, -1, -1):
        rk = r[k]
        if (bound >> k) & 1:
            acc = fp3_add(acc, fp3_mul(eq_p, fp3_sub(FP3_ONE, rk)))
            eq_p = fp3_mul(eq_p, rk)
        else:
            eq_p = fp3_mul(eq_p, fp3_sub(FP3_ONE, rk))
    return acc


def range_ind_eval(r: list[Fp3], lo: int, hi: int) -> Fp3:
    return fp3_sub(prefix_lt_eval(r, hi), prefix_lt_eval(r, lo))


def causal_indicator_eval(r_row: list[Fp3], r_col: list[Fp3], active_len: int) -> Fp3:
    m = len(r_row)
    require(len(r_col) == m, "causal var mismatch")
    limit = 1 << m
    if active_len == 0:
        return FP3_ZERO
    dp = [[FP3_ZERO, FP3_ZERO], [FP3_ZERO, FP3_ZERO]]
    if active_len == limit:
        dp[1][0] = FP3_ONE
    else:
        dp[0][0] = FP3_ONE
    for k in range(m - 1, -1, -1):
        lb = (active_len >> k) & 1
        wt = [fp3_sub(FP3_ONE, r_row[k]), r_row[k]]
        ws = [fp3_sub(FP3_ONE, r_col[k]), r_col[k]]
        nxt = [[FP3_ZERO, FP3_ZERO], [FP3_ZERO, FP3_ZERO]]
        for tb in range(2):
            for sb in range(2):
                w = fp3_mul(wt[tb], ws[sb])
                for st in range(2):
                    if st == 0 and tb > lb:
                        continue
                    nst = 1 if (st == 1 or tb < lb) else 0
                    for ss in range(2):
                        if ss == 0 and sb > tb:
                            continue
                        nss = 1 if (ss == 1 or sb < tb) else 0
                        nxt[nst][nss] = fp3_add(nxt[nst][nss], fp3_mul(dp[st][ss], w))
        dp = nxt
    return fp3_add(dp[1][0], dp[1][1])


def argmax_below_eval(r_row: list[Fp3], r_col: list[Fp3], row_offset: int, y_star: list[int]) -> Fp3:
    acc = FP3_ZERO
    for i, y in enumerate(y_star):
        acc = fp3_add(acc, fp3_mul(eq_eval_point_index(r_row, row_offset + i), prefix_lt_eval(r_col, y)))
    return acc


def eval_pub_col(spec: dict, r_low: list[Fp3], r_high: list[Fp3]) -> Fp3:
    k = spec["kind"]
    if k == "one":
        return FP3_ONE
    if k == "row_range":
        return range_ind_eval(r_high, spec["lo"], spec["hi"])
    if k == "col_range":
        return range_ind_eval(r_low, spec["lo"], spec["hi"])
    if k == "active_rect":
        return fp3_mul(
            range_ind_eval(r_high, spec["row_lo"], spec["row_hi"]),
            range_ind_eval(r_low, spec["col_lo"], spec["col_hi"]),
        )
    if k == "causal_triangle":
        return causal_indicator_eval(r_high, r_low, spec["active_len"])
    if k == "argmax_below":
        return argmax_below_eval(r_high, r_low, spec["row_offset"], spec["y_star"])
    if k == "explicit":
        return mle_eval_fp(spec["evals"], r_low + r_high)
    raise RuntimeError(f"unknown pub_col kind: {k}")


# ---------------------------------------------------------------------------
# 3. Independent Sumcheck, ZeroCheck, LogUp, Circuit, DualDomain, Argmax verifiers
# ---------------------------------------------------------------------------

def poly_eval(coeffs: list[Fp3], x: Fp3) -> Fp3:
    acc = FP3_ZERO
    for c in reversed(coeffs):
        acc = fp3_add(fp3_mul(acc, x), c)
    return acc


def verify_sumcheck(
    claimed_sum: Fp3,
    num_vars: int,
    max_deg: int,
    round_polys_raw: list[list[list[int]]],
    tr: Blake3Transcript,
) -> tuple[list[Fp3], Fp3]:
    require(0 <= max_deg <= MAX_SUMCHECK_DEGREE, f"bad max_deg {max_deg}")
    require(len(round_polys_raw) == num_vars, f"round count {len(round_polys_raw)} != {num_vars}")
    tr.absorb_u64(b"sc_num_vars", num_vars)
    tr.absorb_u64(b"sc_max_deg", max_deg)
    tr.absorb_fp3(b"sc_claim", claimed_sum)
    cur = claimed_sum
    rs: list[Fp3] = []
    for rnd, poly_raw in enumerate(round_polys_raw):
        coeffs = [parse_fp3(c) for c in poly_raw]
        require(len(coeffs) == max_deg + 1, f"round {rnd} degree mismatch")
        s01 = fp3_add(poly_eval(coeffs, FP3_ZERO), poly_eval(coeffs, FP3_ONE))
        require(s01 == cur, f"sumcheck round {rnd} g(0)+g(1) != claim")
        tr.absorb_u64(b"sc_poly_len", len(coeffs))
        for c in coeffs:
            tr.absorb_fp3(b"sc_c", c)
        r = tr.squeeze_fp3(b"sc_r")
        cur = poly_eval(coeffs, r)
        rs.append(r)
    return rs, cur


def eval_poly_expr(terms: list[dict], fp_vals: list[Fp3], fp3_vals: list[Fp3], pub_vals: list[Fp3]) -> Fp3:
    acc = FP3_ZERO
    for m in terms:
        prod = parse_fp3(m["c"])
        for kind, idx in m["v"]:
            if kind == "fp":
                prod = fp3_mul(prod, fp_vals[idx])
            elif kind == "fp3":
                prod = fp3_mul(prod, fp3_vals[idx])
            elif kind == "pub":
                prod = fp3_mul(prod, pub_vals[idx])
            else:
                raise RuntimeError(f"bad var kind {kind}")
        acc = fp3_add(acc, prod)
    return acc


def verify_zerocheck(
    low_vars: int,
    high_vars: int,
    fp_scopes: list[str],
    fp3_scopes: list[str],
    pub_cols: list[dict],
    constraints: list[list[dict]],
    fp_coms: list[bytes],
    fp3_coms: list[list[bytes]],
    proof: dict,
    binding: bytes,
    tr: Blake3Transcript,
) -> tuple[list[Fp3], list[Fp3], list[Fp3], list[list[Fp3]]]:
    num_vars = low_vars + high_vars
    max_deg = 1 + max((max((len(m["v"]) for m in c), default=0) for c in constraints), default=0)
    require(max_deg <= MAX_SUMCHECK_DEGREE, f"ZeroCheck degree {max_deg} > {MAX_SUMCHECK_DEGREE}")
    require(len(fp_coms) == len(fp_scopes) and len(fp3_coms) == len(fp3_scopes), "ZC com len")

    tr.absorb_bytes(b"zc_domain", b"multilinear-zerocheck-v1")
    tr.absorb_bytes(
        b"zc_spec_digest",
        zc_spec_digest(low_vars, high_vars, fp_scopes, fp3_scopes, pub_cols, constraints),
    )
    tr.absorb_u64(b"zc_low_vars", low_vars)
    tr.absorb_u64(b"zc_high_vars", high_vars)
    tr.absorb_u64(b"zc_max_deg", max_deg)
    tr.absorb_u64(b"zc_n_constraints", len(constraints))
    tr.absorb_u64(b"zc_n_fp", len(fp_scopes))
    tr.absorb_u64(b"zc_n_fp3", len(fp3_scopes))
    tr.absorb_u64(b"zc_n_pub", len(pub_cols))
    tr.absorb_bytes(b"zc_binding", binding)
    for c in fp_coms:
        tr.absorb_bytes(b"zc_com_fp", c)
    for limbs in fp3_coms:
        for l in limbs:
            tr.absorb_bytes(b"zc_com_fp3_limb", l)

    gamma = tr.squeeze_fp3(b"zc_gamma")
    r_eq_low = [tr.squeeze_fp3(b"zc_r_eq_low") for _ in range(low_vars)]
    r_eq_high = [tr.squeeze_fp3(b"zc_r_eq_high") for _ in range(high_vars)]

    rs, final_claim = verify_sumcheck(FP3_ZERO, num_vars, max_deg, proof["round_polys"], tr)
    r_low = rs[:low_vars]
    r_high = rs[low_vars:]

    fp_evals = [parse_fp3(e) for e in proof["fp_evals"]]
    fp3_limb_evals = [[parse_fp3(x) for x in l] for l in proof["fp3_limb_evals"]]
    require(len(fp_evals) == len(fp_scopes), "ZeroCheck fp_evals length mismatch")
    require(len(fp3_limb_evals) == len(fp3_scopes), "ZeroCheck fp3_limb_evals length mismatch")
    for limbs in fp3_limb_evals:
        require(len(limbs) == 3, "ZeroCheck fp3 limb tuple length != 3")
    fp3_recon = [fp3_combine_limbs(l) for l in fp3_limb_evals]
    pub_evals = [eval_pub_col(p, r_low, r_high) for p in pub_cols]

    comb = FP3_ZERO
    gp = FP3_ONE
    for c in constraints:
        comb = fp3_add(comb, fp3_mul(gp, eval_poly_expr(c, fp_evals, fp3_recon, pub_evals)))
        gp = fp3_mul(gp, gamma)
    eq_at_r = fp3_mul(eq_eval(r_eq_low, r_low), eq_eval(r_eq_high, r_high))
    require(fp3_mul(eq_at_r, comb) == final_claim, "ZeroCheck final_claim mismatch")

    for e in fp_evals:
        tr.absorb_fp3(b"zc_eval_fp", e)
    for limbs in fp3_limb_evals:
        for e in limbs:
            tr.absorb_fp3(b"zc_eval_fp3_limb", e)
    return r_low, r_high, fp_evals, fp3_limb_evals


def verify_logup_against_oracles(
    q_low_vars: int,
    q_high_vars: int,
    table: dict,
    active_masks: list[dict | None],
    q_mles: list[list[list[int]]],
    proof: dict,
    wit: dict,
    binding: bytes,
    tr: Blake3Transcript,
) -> None:
    q_vars = q_low_vars + q_high_vars
    t_vars = table["table_vars"]
    w = table["width"]
    n_q = len(active_masks)
    require(len(q_mles) == n_q and len(wit["h_q"]) == n_q, "LogUp query count mismatch")

    q_coms = [[mle_digest(c) for c in grp] for grp in q_mles]
    m_com = mle_digest(wit["m"])
    hq_coms = [[mle_digest(l) for l in limbs] for limbs in wit["h_q"]]
    ht_com = [mle_digest(l) for l in wit["h_t"]]
    require(
        [[bytes.fromhex(x) for x in g] for g in proof["h_q_coms"]] == hq_coms
        and [bytes.fromhex(x) for x in proof["h_t_com"]] == ht_com,
        "LogUp helper commitment mismatch",
    )

    tr.absorb_bytes(b"lu_domain", b"multilinear-logup-v1")
    tr.absorb_bytes(b"lu_spec_digest", logup_spec_digest(q_low_vars, q_high_vars, table, active_masks))
    tr.absorb_u64(b"lu_q_vars", q_vars)
    tr.absorb_u64(b"lu_t_vars", t_vars)
    tr.absorb_u64(b"lu_width", w)
    tr.absorb_u64(b"lu_n_queries", n_q)
    tr.absorb_bytes(b"lu_table_digest", logup_table_digest(table))
    tr.absorb_bytes(b"lu_binding", binding)
    for grp in q_coms:
        for c in grp:
            tr.absorb_bytes(b"lu_com_q", c)
    tr.absorb_bytes(b"lu_com_m", m_com)

    gamma = tr.squeeze_fp3(b"lu_gamma")
    alpha = tr.squeeze_fp3(b"lu_alpha")
    for limbs in hq_coms:
        for c in limbs:
            tr.absorb_bytes(b"lu_com_hq_limb", c)
    for c in ht_com:
        tr.absorb_bytes(b"lu_com_ht_limb", c)

    # Build query ZeroCheck constraints: h_q[l] * (alpha - sum_j gamma^j * q[l, j]) - mask[l] == 0
    # Drop zero-coefficient monomials identically to Rust PolyExpr::const_fp3 / scale_fp3 / mul!
    g_pows = [FP3_ONE]
    for _ in range(1, w):
        g_pows.append(fp3_mul(g_pows[-1], gamma))
    q_pubs: list[dict] = []
    q_cons: list[list[dict]] = []
    for l, mask in enumerate(active_masks):
        terms: list[dict] = []
        if alpha != FP3_ZERO:
            terms.append({"c": list(alpha), "v": [["fp3", l]]})
        for j, gp in enumerate(g_pows):
            if gp != FP3_ZERO:
                neg_gp = ((P - gp[0]) % P, (P - gp[1]) % P, (P - gp[2]) % P)
                terms.append({"c": list(neg_gp), "v": [["fp3", l], ["fp", l * w + j]]})
        if mask is None:
            terms.append({"c": [P - 1, 0, 0], "v": []})
        else:
            p_idx = len(q_pubs)
            q_pubs.append(mask)
            terms.append({"c": [P - 1, 0, 0], "v": [["pub", p_idx]]})
        q_cons.append(terms)

    flat_q_coms = [c for grp in q_coms for c in grp]
    flat_q_mles = [m for grp in q_mles for m in grp]
    rq_l, rq_h, q_fp_ev, q_fp3_ev = verify_zerocheck(
        q_low_vars, q_high_vars, ["full"] * (n_q * w), ["full"] * n_q,
        q_pubs, q_cons, flat_q_coms, hq_coms, proof["query_zc"], b"logup-q-zc", tr,
    )
    rq = rq_l + rq_h
    for mle, ev in zip(flat_q_mles, q_fp_ev, strict=True):
        require(mle_eval_fp(mle, rq) == ev, "LogUp query MLE opening mismatch")
    for limbs, evs in zip(wit["h_q"], q_fp3_ev, strict=True):
        for lm, ev in zip(limbs, evs, strict=True):
            require(mle_eval_fp(lm, rq) == ev, "LogUp h_q limb opening mismatch")

    # Build table ZeroCheck constraint: h_t * (alpha - sum_j gamma^j * T_j) - m == 0
    t_pubs = [{"kind": "explicit", "evals": col} for col in table["cols"]]
    t_terms: list[dict] = []
    if alpha != FP3_ZERO:
        t_terms.append({"c": list(alpha), "v": [["fp3", 0]]})
    for j, gp in enumerate(g_pows):
        if gp != FP3_ZERO:
            neg_gp = ((P - gp[0]) % P, (P - gp[1]) % P, (P - gp[2]) % P)
            t_terms.append({"c": list(neg_gp), "v": [["fp3", 0], ["pub", j]]})
    t_terms.append({"c": [P - 1, 0, 0], "v": [["fp", 0]]})
    rt_l, _, t_fp_ev, t_fp3_ev = verify_zerocheck(
        t_vars, 0, ["full"], ["full"], t_pubs, [t_terms],
        [m_com], [ht_com], proof["table_zc"], b"logup-t-zc", tr,
    )
    require(mle_eval_fp(wit["m"], rt_l) == t_fp_ev[0], "LogUp m opening mismatch")
    for lm, ev in zip(wit["h_t"], t_fp3_ev[0], strict=True):
        require(mle_eval_fp(lm, rt_l) == ev, "LogUp h_t limb opening mismatch")

    # Zero-round sum equality at (1/2, ..., 1/2)
    half_q = [fp3_from_base(INV_TWO)] * q_vars
    half_t = [fp3_from_base(INV_TWO)] * t_vars
    sum_q = FP3_ZERO
    hq_half = [[parse_fp3(x) for x in l] for l in proof["h_q_half"]]
    ht_half = [parse_fp3(x) for x in proof["h_t_half"]]
    require(len(hq_half) == n_q, "LogUp h_q_half length mismatch")
    for limbs in hq_half:
        require(len(limbs) == 3, "LogUp h_q_half limb tuple length != 3")
    require(len(ht_half) == 3, "LogUp h_t_half limb tuple length != 3")
    for limbs, evs in zip(wit["h_q"], hq_half, strict=True):
        for lm, ev in zip(limbs, evs, strict=True):
            require(mle_eval_fp(lm, half_q) == ev, "LogUp h_q_half opening mismatch")
        sum_q = fp3_add(sum_q, fp3_combine_limbs(evs))
    for lm, ev in zip(wit["h_t"], ht_half, strict=True):
        require(mle_eval_fp(lm, half_t) == ev, "LogUp h_t_half opening mismatch")
    sum_t = fp3_combine_limbs(ht_half)
    require(
        fp3_mul_base(sum_q, 1 << q_vars) == fp3_mul_base(sum_t, 1 << t_vars),
        "LogUp 2^q * sum(h_q) != 2^t * sum(h_t)",
    )
    for limbs in hq_half:
        for e in limbs:
            tr.absorb_fp3(b"lu_hq_half", e)
    for e in ht_half:
        tr.absorb_fp3(b"lu_ht_half", e)


def verify_circuit_against_witnesses(
    spec: dict,
    cols: list[list[int]],
    proof: dict,
    aux: dict,
    binding: bytes,
    tr: Blake3Transcript,
) -> None:
    low_vars = spec["low_vars"]
    high_vars = spec["high_vars"]
    scopes = spec["col_scopes"]
    require(len(cols) == len(scopes), "circuit col count mismatch")
    col_coms = [mle_digest(c) for c in cols]

    # Group lookups by table id exactly as Rust does
    groups = []
    for tid, tbl in enumerate(spec["tables"]):
        masks = []
        q_ids = []
        for q in spec["lookups"]:
            if q["table"] == tid:
                masks.append(q["mask"])
                q_ids.append(q["cols"])
        if q_ids:
            groups.append((tbl, masks, q_ids))
    require(
        len(proof["logups"]) == len(groups)
        and len(aux["logups"]) == len(groups)
        and len(proof["mult_coms"]) == len(groups),
        "LogUp group or mult_coms count mismatch",
    )
    mult_coms = [bytes.fromhex(x) for x in proof["mult_coms"]]
    for lw, mc in zip(aux["logups"], mult_coms, strict=True):
        require(mle_digest(lw["m"]) == mc, "LogUp mult com mismatch")

    tr.absorb_bytes(b"circ_domain", b"circuit-iop-v1")
    tr.absorb_bytes(b"circ_spec_digest", circ_spec_digest(spec))
    tr.absorb_u64(b"circ_low_vars", low_vars)
    tr.absorb_u64(b"circ_high_vars", high_vars)
    tr.absorb_u64(b"circ_n_cols", len(cols))
    tr.absorb_u64(b"circ_n_logups", len(groups))
    tr.absorb_bytes(b"circ_binding", binding)
    for c in col_coms:
        tr.absorb_bytes(b"circ_com_col", c)
    for mc in mult_coms:
        tr.absorb_bytes(b"circ_com_mult", mc)

    # Check degree <= 4 on all M3 circuit constraints!
    max_poly_deg = max((max((len(m["v"]) for m in c), default=0) for c in spec["constraints"]), default=0)
    require(max_poly_deg <= 3, f"M3 monomial degree {max_poly_deg} exceeds 3 (max_deg <= 4)")

    r_low, r_high, fp_evals, _ = verify_zerocheck(
        low_vars, high_vars, scopes, [], spec["pub_cols"], spec["constraints"],
        col_coms, [], proof["zerocheck"], b"circ-zc", tr,
    )
    full_pt = r_low + r_high
    for mle, sc, ev in zip(cols, scopes, fp_evals, strict=True):
        pt = full_pt if sc == "full" else (r_high if sc == "high" else r_low)
        require(mle_eval_fp(mle, pt) == ev, "circuit ZeroCheck opening mismatch")

    for (tbl, masks, q_ids), lp, lw in zip(groups, proof["logups"], aux["logups"], strict=True):
        q_mles = [[cols[cid] for cid in ids] for ids in q_ids]
        verify_logup_against_oracles(
            low_vars, high_vars, tbl, masks, q_mles, lp, lw, tbl["name"].encode("utf-8"), tr
        )


def verify_dual_domain_against_witnesses(
    spec: dict,
    row_cols: list[list[int]],
    col_cols: list[list[int]] | None,
    cell_cols: list[list[int]],
    proof: dict,
    aux: dict,
    binding: bytes,
    tr: Blake3Transcript,
) -> None:
    row_coms = [mle_digest(c) for c in row_cols]
    col_coms = [mle_digest(c) for c in col_cols] if col_cols is not None else None
    cell_coms = [mle_digest(c) for c in cell_cols]
    for cc, sc in spec["high_wires"]:
        require(cell_coms[cc] == row_coms[sc], "high_wire commitment mismatch")
    if col_coms is not None:
        for cc, sc in spec["low_wires"]:
            require(cell_coms[cc] == col_coms[sc], "low_wire commitment mismatch")

    tr.absorb_bytes(b"dd_domain", b"dual-domain-iop-v1")
    tr.absorb_bytes(b"dd_spec_digest", dd_spec_digest(spec))
    tr.absorb_u64(b"dd_row_vars", spec["row_circuit"]["low_vars"])
    tr.absorb_u64(b"dd_col_vars", spec["cell_circuit"]["low_vars"])
    tr.absorb_u64(b"dd_n_row_sums", len(spec["row_sums"]))
    tr.absorb_bytes(b"dd_binding", binding)
    for c in row_coms:
        tr.absorb_bytes(b"dd_com_row", c)
    if col_coms is not None:
        for c in col_coms:
            tr.absorb_bytes(b"dd_com_col", c)
    for c in cell_coms:
        tr.absorb_bytes(b"dd_com_cell", c)

    verify_circuit_against_witnesses(spec["row_circuit"], row_cols, proof["row_proof"], aux["row_aux"], b"dd-row", tr)
    if spec["col_circuit"] is not None:
        require(
            col_cols is not None and proof["col_proof"] is not None and aux["col_aux"] is not None,
            "missing col_cols, col_proof, or col_aux",
        )
        verify_circuit_against_witnesses(spec["col_circuit"], col_cols, proof["col_proof"], aux["col_aux"], b"dd-col", tr)
    else:
        require(
            col_cols is None and proof["col_proof"] is None and aux["col_aux"] is None,
            "unexpected col_cols, col_proof, or col_aux",
        )
    verify_circuit_against_witnesses(spec["cell_circuit"], cell_cols, proof["cell_proof"], aux["cell_aux"], b"dd-cell", tr)

    require(
        len(proof["rs_cell_half"]) == len(spec["row_sums"])
        and len(proof["rs_rhs"]) == len(spec["row_sums"]),
        "RowSum proof vector length mismatch",
    )
    if spec["row_sums"]:
        row_vars = spec["cell_circuit"]["high_vars"]
        col_vars = spec["cell_circuit"]["low_vars"]
        r_row = [tr.squeeze_fp3(b"dd_r_row_sum") for _ in range(row_vars)]
        half_col = [fp3_from_base(INV_TWO)] * col_vars
        cell_pt = half_col + r_row
        col_scale = 1 << col_vars
        for idx, rs in enumerate(spec["row_sums"]):
            cell_half = parse_fp3(proof["rs_cell_half"][idx])
            require(mle_eval_fp(cell_cols[rs["cell_col"]], cell_pt) == cell_half, "RowSum cell opening mismatch")
            rhs_evals = [parse_fp3(x) for x in proof["rs_rhs"][idx]]
            require(len(rhs_evals) == len(rs["rhs_row_cols"]), "RowSum rhs_evals length mismatch")
            rhs_tot = FP3_ZERO
            for (rc, coeff), ev in zip(rs["rhs_row_cols"], rhs_evals, strict=True):
                require(mle_eval_fp(row_cols[rc], r_row) == ev, "RowSum rhs opening mismatch")
                rhs_tot = fp3_add(rhs_tot, fp3_mul_base(ev, coeff))
            for pub_spec, coeff in rs["rhs_row_pubs"]:
                pev = eval_pub_col(pub_spec, r_row, [])
                rhs_tot = fp3_add(rhs_tot, fp3_mul_base(pev, coeff))
            require(fp3_mul_base(cell_half, col_scale) == rhs_tot, "RowSum 2^col * cell_half != rhs")
            tr.absorb_fp3(b"dd_rs_cell", cell_half)
            for ev in rhs_evals:
                tr.absorb_fp3(b"dd_rs_rhs", ev)


def verify_argmax_bundle(data: dict) -> None:
    am = data["am_spec"]
    y_star = data["y_star"]
    row_cols = data["row_cols"]
    cell_cols = data["cell_cols"]
    require(len(y_star) == am["real_rows"], "argmax y_star length != real_rows")
    for i, tok in enumerate(y_star):
        require(0 <= tok < am["vocab_size"], f"argmax y_star[{i}]={tok} >= vocab_size")

    tr = Blake3Transcript(data["tag"].encode("utf-8"))
    tr.absorb_bytes(b"am_domain", b"strict-lowest-argmax-v1")
    tr.absorb_u64(b"am_row_offset", am["row_offset"])
    tr.absorb_u64(b"am_real_rows", am["real_rows"])
    tr.absorb_u64(b"am_p_vars", am["p_vars"])
    tr.absorb_u64(b"am_vocab_size", am["vocab_size"])
    tr.absorb_u64(b"am_v_vars", am["v_vars"])
    tr.absorb_u32_slice(b"am_y_star", y_star)
    tr.absorb_bytes(b"am_binding", data["binding"].encode("utf-8"))
    for c in row_cols:
        tr.absorb_bytes(b"am_com_row", mle_digest(c))
    for c in cell_cols:
        tr.absorb_bytes(b"am_com_cell", mle_digest(c))

    r_p = [tr.squeeze_fp3(b"am_r_p") for _ in range(am["p_vars"])]
    claimed_win = parse_fp3(data["claimed_win"])
    tr.absorb_fp3(b"am_claimed_win", claimed_win)
    rs, final_claim = verify_sumcheck(claimed_win, am["p_vars"] + am["v_vars"], 2, data["lookup_sc"], tr)
    r_v_sc = rs[:am["v_vars"]]
    r_t_sc = rs[am["v_vars"]:]
    sel_eval = FP3_ZERO
    for i, y in enumerate(y_star):
        t = am["row_offset"] + i
        sel_eval = fp3_add(
            sel_eval,
            fp3_mul(
                fp3_mul(eq_eval_point_index(r_p, t), eq_eval_point_index(r_t_sc, t)),
                eq_eval_point_index(r_v_sc, y),
            ),
        )
    eval_logits = parse_fp3(data["eval_logits"])
    require(fp3_mul(sel_eval, eval_logits) == final_claim, "argmax lookup final_claim mismatch")
    tr.absorb_fp3(b"am_eval_logits", eval_logits)

    require(mle_eval_fp(row_cols[data["win_col"]], r_p) == claimed_win, "argmax win_bits opening mismatch")
    require(mle_eval_fp(cell_cols[data["logits_col"]], rs) == eval_logits, "argmax logits opening mismatch")

    verify_dual_domain_against_witnesses(
        data["dual_spec"], row_cols, None, cell_cols, data["dual_proof"], data["aux"], b"am-dual", tr
    )
    require(tr.squeeze_fp3(b"oracle_post") == parse_fp3(data["post"]), "argmax post challenge mismatch")


# ---------------------------------------------------------------------------
# 4. Independent pure-Python BF16 / Chebyshev / LayerNorm / Softmax / Argmax evaluators
# ---------------------------------------------------------------------------

def py_is_canonical(bits: int) -> bool:
    if not (0 <= bits <= 0xFFFF):
        return False
    if bits == 0:
        return True
    exp = (bits >> 7) & 0xFF
    return 1 <= exp <= 254


def py_require_canonical(bits: int, ctx: str = "bf16") -> None:
    require(py_is_canonical(bits), f"non-canonical {ctx} bits: 0x{bits:04X}")


def py_ord_key(bits: int) -> int:
    py_require_canonical(bits, "ord_key")
    return (bits ^ 0x8000) if (bits & 0x8000) == 0 else ((~bits) & 0xFFFF)


def py_round_rne(val: int, exp2: int) -> int:
    if val == 0:
        return 0
    neg = val < 0
    mag = abs(val)
    msb = mag.bit_length() - 1
    biased_e = msb + exp2 + 127
    if biased_e <= 0:
        return 0
    require(biased_e < 255, "BF16 overflow")
    shift = msb - 7
    if shift <= 0:
        q = mag << (-shift)
    else:
        base = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        q = base + 1 if (rem > half or (rem == half and (base & 1) == 1)) else base
    if q == 256:
        q = 128
        biased_e += 1
        require(biased_e < 255, "BF16 carry overflow")
    return ((0x8000 if neg else 0) | (biased_e << 7) | (q - 128))


def py_align(bits: int, mu: int) -> int:
    py_require_canonical(bits, "align")
    require(0 <= mu <= 254, f"align mu out of range: {mu}")
    if bits == 0:
        return 0
    exp = (bits >> 7) & 0xFF
    require(mu >= exp, f"align mu={mu} < exp={exp}")
    delta = mu - exp
    if delta >= 24:
        return 0
    sig = 128 + (bits & 0x7F)
    mag = (sig << (16 - delta)) if delta <= 16 else (sig >> (delta - 16))
    return -mag if (bits & 0x8000) else mag


def py_bf16_add(a: int, b: int) -> int:
    py_require_canonical(a, "bf16_add.a")
    py_require_canonical(b, "bf16_add.b")
    if a == 0:
        return b
    if b == 0:
        return a
    e_max = max((a >> 7) & 0xFF, (b >> 7) & 0xFF)
    return py_round_rne(py_align(a, e_max) + py_align(b, e_max), e_max - 150)


def py_bf16_sub(a: int, b: int) -> int:
    py_require_canonical(a, "bf16_sub.a")
    py_require_canonical(b, "bf16_sub.b")
    return py_bf16_add(a, 0 if b == 0 else (b ^ 0x8000))


def py_bf16_mul(a: int, b: int) -> int:
    py_require_canonical(a, "bf16_mul.a")
    py_require_canonical(b, "bf16_mul.b")
    if a == 0 or b == 0:
        return 0
    sa, sb = (a >> 15) & 1, (b >> 15) & 1
    ea, eb = (a >> 7) & 0xFF, (b >> 7) & 0xFF
    prod = (128 + (a & 0x7F)) * (128 + (b & 0x7F))
    return py_round_rne(-prod if (sa ^ sb) else prod, ea + eb - 268)


def py_deg3(c: list[int], u: int) -> int:
    return c[0] + c[1] * u + c[2] * u * u + c[3] * u * u * u


def py_rsqrt(bits: int) -> int:
    py_require_canonical(bits, "rsqrt")
    require(bits != 0 and (bits & 0x8000) == 0, f"rsqrt domain error: 0x{bits:04X}")
    e = ((bits >> 7) & 0xFF) - 127
    k, odd = divmod(e, 2)
    f = bits & 0x7F
    c = RSQRT_ODD_COEFFS[f >> 4] if odd else RSQRT_EVEN_COEFFS[f >> 4]
    return py_round_rne(py_deg3(c, f & 0xF), -28 - k)


def py_recip(bits: int) -> int:
    py_require_canonical(bits, "recip")
    require(bits != 0 and (bits & 0x8000) == 0, f"recip domain error: 0x{bits:04X}")
    e = ((bits >> 7) & 0xFF) - 127
    f = bits & 0x7F
    return py_round_rne(py_deg3(RECIP_COEFFS[f >> 4], f & 0xF), -28 - e)


def py_exp_nonpos(bits: int) -> int:
    py_require_canonical(bits, "exp_nonpos")
    if bits == 0:
        return BF16_ONE
    require((bits & 0x8000) != 0, f"exp_nonpos positive input: 0x{bits:04X}")
    e, f = (bits >> 7) & 0xFF, bits & 0x7F
    if e < 110:
        return BF16_ONE
    if e > 133 or (e == 133 and f >= 48):
        return 0
    mag_q24 = (128 + f) << (e - 110)
    q, rem = divmod(mag_q24, LN2_Q24)
    u12 = rem >> 12
    return py_round_rne(py_deg3(EXP_NEG_COEFFS[u12 >> 10], u12 & 0x3FF), -46 - q)


def py_gelu_new(bits: int) -> int:
    py_require_canonical(bits, "gelu_new")
    if bits == 0:
        return 0
    s, e, f = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
    if e >= 129:
        return 0 if s else bits
    sig = 128 + f
    sh = e - 124
    mag_q10 = (sig << sh) if sh >= 0 else (0 if -sh >= 8 else (sig >> (-sh)))
    x_sh = (-mag_q10 if s else mag_q10) + 4096
    p = py_deg3(GELU_G_COEFFS[x_sh >> 9], x_sh & 0x1FF)
    return py_round_rne((-sig if s else sig) * p, e - 178)


def py_v_q20(bits: int) -> int:
    py_require_canonical(bits, "v_q20")
    if bits == 0:
        return 0
    s, e, f = (bits >> 15) & 1, (bits >> 7) & 0xFF, bits & 0x7F
    require(e <= 141, "v_q20 e > 141")
    sig = 128 + f
    sh = e - 114
    mag = (sig << sh) if sh >= 0 else (0 if -sh >= 8 else (sig >> (-sh)))
    return -mag if s else mag


def py_layernorm_row(x: list[int], gamma: list[int], beta: list[int]) -> list[int]:
    d = len(x)
    require(1 <= d <= 8191 and len(gamma) == d and len(beta) == d, "layernorm length mismatch")
    for b in x:
        py_require_canonical(b, "layernorm.x")
    for g in gamma:
        py_require_canonical(g, "layernorm.gamma")
    for b in beta:
        py_require_canonical(b, "layernorm.beta")
    mu = max((b >> 7) & 0xFF for b in x)
    m = [py_align(b, mu) for b in x]
    q = sum(m) // d
    z = [mj - q for mj in m]
    v_int = sum(zj * zj for zj in z) // d
    var_bf = 0 if v_int == 0 else py_round_rne(v_int, 2 * (mu - 150))
    inv_std = py_rsqrt(py_bf16_add(var_bf, BF16_LN_EPS))
    out = []
    for zj, g, b in zip(z, gamma, beta):
        z_bf = 0 if zj == 0 else py_round_rne(zj, mu - 150)
        x_hat = py_bf16_mul(z_bf, inv_std)
        scaled = py_bf16_mul(x_hat, g)
        out.append(py_bf16_add(scaled, b))
    return out


def py_causal_softmax(scores: list[int], n: int) -> tuple[list[int], list[int]]:
    require(1 <= n <= 1024 and len(scores) == n * n, "softmax dims mismatch")
    probs = [0] * (n * n)
    pq16 = [0] * (n * n)
    for t in range(n):
        for s in range(t + 1):
            py_require_canonical(scores[t * n + s], "softmax.score")
        row_max = max(scores[t * n : t * n + t + 1], key=py_ord_key)
        exps = [py_exp_nonpos(py_bf16_sub(scores[t * n + s], row_max)) for s in range(t + 1)]
        denom_int = sum(py_align(eb, 127) for eb in exps)
        inv_d = py_recip(py_round_rne(denom_int, -23))
        for s, eb in enumerate(exps):
            pb = py_bf16_mul(eb, inv_d)
            probs[t * n + s] = pb
            pq16[t * n + s] = py_align(pb, 127) >> 7
    return probs, pq16


def py_strict_argmax(row: list[int]) -> int:
    require(len(row) > 0, "argmax empty row")
    for b in row:
        py_require_canonical(b, "argmax.logit")
    best_i, best_o = 0, py_ord_key(row[0])
    for i in range(1, len(row)):
        o = py_ord_key(row[i])
        if o > best_o:
            best_i, best_o = i, o
    return best_i


# ---------------------------------------------------------------------------
# 5. Independent Python lookup-table & structural spec audit + honest-commitment forgers
# ---------------------------------------------------------------------------

def _fp_signed(v: int) -> int:
    return v % P


def py_expected_tables() -> dict[str, list[list[int]]]:
    """Independently builds all 12 M3 public LogUp tables from spec equations alone."""
    tables: dict[str, list[list[int]]] = {}
    tables["byte_u8"] = [list(range(256))]

    # MSB_TABLE (64 rows, 0..=60 valid, 61..64 duplicate row 0)
    c_m, c_p2, c_hi, c_sh, c_hf, c_lf = [], [], [], [], [], []
    for raw in range(64):
        m = raw if raw <= 60 else 0
        c_m.append(m)
        c_p2.append(1 << m)
        if m >= 8:
            c_hi.append(1)
            c_sh.append(1 << (m - 7))
            c_hf.append(1 << (m - 8))
            c_lf.append(0)
        else:
            c_hi.append(0)
            c_sh.append(0)
            c_hf.append(0)
            c_lf.append(1 << (7 - m))
    tables["round_rne_msb_0_60"] = [c_m, c_p2, c_hi, c_sh, c_hf, c_lf]

    # ALIGN_DELTA_TABLE (256 rows, 0..=254 valid, 255 duplicates row 0)
    c_d, c_l, c_r, c_pl, c_pr = [], [], [], [], []
    for raw in range(256):
        d = raw if raw <= 254 else 0
        c_d.append(d)
        if d <= 16:
            c_l.append(1); c_r.append(0); c_pl.append(1 << (16 - d)); c_pr.append(0)
        elif d <= 23:
            c_l.append(0); c_r.append(1); c_pl.append(0); c_pr.append(1 << (d - 16))
        else:
            c_l.append(0); c_r.append(0); c_pl.append(0); c_pr.append(0)
    tables["align_delta_0_254"] = [c_d, c_l, c_r, c_pl, c_pr]

    # rsqrt_exp_0_254
    re_e, re_kb, re_odd = [], [], []
    for raw in range(256):
        e = raw if raw <= 254 else 0
        k, odd = divmod(e - 127, 2)
        re_e.append(e); re_kb.append(k + 64); re_odd.append(odd)
    tables["rsqrt_exp_0_254"] = [re_e, re_kb, re_odd]

    # rsqrt_coeffs_16
    rs_all = RSQRT_EVEN_COEFFS + RSQRT_ODD_COEFFS
    tables["rsqrt_coeffs_16"] = [
        list(range(16)),
        [_fp_signed(r[0]) for r in rs_all],
        [_fp_signed(r[1]) for r in rs_all],
        [_fp_signed(r[2]) for r in rs_all],
        [_fp_signed(r[3]) for r in rs_all],
    ]

    # recip_coeffs_8
    tables["recip_coeffs_8"] = [
        list(range(8)),
        [_fp_signed(r[0]) for r in RECIP_COEFFS],
        [_fp_signed(r[1]) for r in RECIP_COEFFS],
        [_fp_signed(r[2]) for r in RECIP_COEFFS],
        [_fp_signed(r[3]) for r in RECIP_COEFFS],
    ]

    # exp_nonpos_exp_0_254
    ee_e, ee_lt, ee_eq, ee_gt, ee_sh = [], [], [], [], []
    for raw in range(256):
        e = raw if raw <= 254 else 0
        ee_e.append(e)
        ee_lt.append(1 if e < 110 else 0)
        ee_eq.append(1 if e == 133 else 0)
        ee_gt.append(1 if e > 133 else 0)
        ee_sh.append((1 << (e - 110)) if 110 <= e <= 133 else 0)
    tables["exp_nonpos_exp_0_254"] = [ee_e, ee_lt, ee_eq, ee_gt, ee_sh]

    # exp_nonpos_frac_0_127
    tables["exp_nonpos_frac_0_127"] = [list(range(128)), [1 if f >= 48 else 0 for f in range(128)]]

    # exp_nonpos_coeffs_3 (4 rows, row 3 duplicates row 0)
    ec_rows = [EXP_NEG_COEFFS[i if i < 3 else 0] for i in range(4)]
    tables["exp_nonpos_coeffs_3"] = [
        [0, 1, 2, 0],
        [_fp_signed(r[0]) for r in ec_rows],
        [_fp_signed(r[1]) for r in ec_rows],
        [_fp_signed(r[2]) for r in ec_rows],
        [_fp_signed(r[3]) for r in ec_rows],
    ]

    # gelu_exp_0_254
    ge_e, ge_ge, ge_l, ge_r, ge_pl, ge_pr = [], [], [], [], [], []
    for raw in range(256):
        e = raw if raw <= 254 else 0
        isl = 1 if 124 <= e <= 128 else 0
        isr = 1 if 117 <= e <= 123 else 0
        ge_e.append(e)
        ge_ge.append(1 if e >= 129 else 0)
        ge_l.append(isl)
        ge_r.append(isr)
        ge_pl.append((1 << (e - 124)) if isl else 0)
        ge_pr.append((1 << (124 - e)) if isr else 0)
    tables["gelu_exp_0_254"] = [ge_e, ge_ge, ge_l, ge_r, ge_pl, ge_pr]

    # gelu_coeffs_16
    tables["gelu_coeffs_16"] = [
        list(range(16)),
        [_fp_signed(r[0]) for r in GELU_G_COEFFS],
        [_fp_signed(r[1]) for r in GELU_G_COEFFS],
        [_fp_signed(r[2]) for r in GELU_G_COEFFS],
        [_fp_signed(r[3]) for r in GELU_G_COEFFS],
    ]

    # vq20_exp_0_141 (256 rows, ONLY 0..=141 admitted; 142..256 duplicate row 0!)
    ve_e, ve_r, ve_pl, ve_pr = [], [], [], []
    for raw in range(256):
        e = raw if raw <= 141 else 0
        isr = 1 if 107 <= e <= 113 else 0
        ve_e.append(e)
        ve_r.append(isr)
        ve_pl.append((1 << (e - 114)) if 114 <= e <= 141 else 0)
        ve_pr.append((1 << (114 - e)) if isr else 0)
    tables["vq20_exp_0_141"] = [ve_e, ve_r, ve_pl, ve_pr]

    return tables


EXPECTED_TABLES = py_expected_tables()


def audit_circuit_tables_and_degrees(spec: dict, label: str) -> None:
    """Independently audits EVERY lookup table and polynomial degree inside a CircuitSpec."""
    max_poly_deg = max((max((len(m["v"]) for m in c), default=0) for c in spec["constraints"]), default=0)
    require(max_poly_deg <= 3, f"{label}: monomial degree {max_poly_deg} > 3")
    for tbl in spec["tables"]:
        name = tbl["name"]
        require(name in EXPECTED_TABLES, f"{label}: unexpected table {name}")
        require(tbl["cols"] == EXPECTED_TABLES[name], f"{label}: table {name} drifted from Python spec!")


def audit_dual_domain_wiring(spec: dict, label: str) -> None:
    """Audits every circuit table/degree AND enforces 1-to-1 wiring of ALL High/Low columns."""
    audit_circuit_tables_and_degrees(spec["row_circuit"], f"{label}.row")
    if spec["col_circuit"] is not None:
        audit_circuit_tables_and_degrees(spec["col_circuit"], f"{label}.col")
    audit_circuit_tables_and_degrees(spec["cell_circuit"], f"{label}.cell")
    scopes = spec["cell_circuit"]["col_scopes"]
    high_targets = [cc for cc, _ in spec["high_wires"]]
    low_targets = [cc for cc, _ in spec["low_wires"]]
    expected_high = [i for i, sc in enumerate(scopes) if sc == "high"]
    expected_low = [i for i, sc in enumerate(scopes) if sc == "low"]
    require(sorted(high_targets) == expected_high and len(high_targets) == len(set(high_targets)),
            f"{label}: unwired or duplicate High column in DualDomainSpec")
    require(sorted(low_targets) == expected_low and len(low_targets) == len(set(low_targets)),
            f"{label}: unwired or duplicate Low column in DualDomainSpec")


def has_off_mask_zero_constraint(constraints: list[list[dict]], pub_idx: int, col_idx: int) -> bool:
    """Checks whether `constraints` explicitly contains `(1 - pub[pub_idx]) * fp[col_idx] == 0`."""
    for c in constraints:
        # Canonical expanded form of (1 - pub) * fp = 1*fp + (-1)*pub*fp (or reversed order).
        norm = []
        for m in c:
            coeff = parse_fp3(m["c"])
            vs = tuple(sorted((k, idx) for k, idx in m["v"]))
            norm.append((coeff, vs))
        norm.sort()
        want = sorted([
            (FP3_ONE, (("fp", col_idx),)),
            ((P - 1, 0, 0), (("fp", col_idx), ("pub", pub_idx))),
        ])
        if norm == want:
            return True
    return False


def pub_col_scope(p: dict) -> str:
    k = p["kind"]
    if k in ("one", "col_range"):
        return "low"
    if k == "row_range":
        return "high"
    return "full"


def materialize_pub_col(p: dict, low_vars: int, high_vars: int) -> list[int]:
    k = p["kind"]
    low_len = 1 << low_vars
    high_len = 1 << high_vars
    if k == "one":
        return [1] * low_len
    if k == "row_range":
        return [1 if p["lo"] <= r < p["hi"] else 0 for r in range(high_len)]
    if k == "col_range":
        return [1 if p["lo"] <= c < p["hi"] else 0 for c in range(low_len)]
    if k == "active_rect":
        out = [0] * (high_len * low_len)
        for r in range(p["row_lo"], p["row_hi"]):
            for c in range(p["col_lo"], p["col_hi"]):
                out[(r << low_vars) | c] = 1
        return out
    if k == "causal_triangle":
        out = [0] * (high_len * low_len)
        for r in range(p["active_len"]):
            for c in range(r + 1):
                out[(r << low_vars) | c] = 1
        return out
    if k == "argmax_below":
        out = [0] * (high_len * low_len)
        for i, y in enumerate(p["y_star"]):
            r = p["row_offset"] + i
            for c in range(y):
                out[(r << low_vars) | c] = 1
        return out
    if k == "explicit":
        return list(p["evals"])
    raise RuntimeError(f"cannot materialize pub_col kind {k}")


def py_interp_consecutive(ys: list[Fp3]) -> list[Fp3]:
    """Lagrange interpolation through (0, ys[0]), (1, ys[1]), ..., (d, ys[d]) over Fp3."""
    d = len(ys) - 1
    # Build polynomial in monomial basis via standard Lagrange basis summation.
    res = [FP3_ZERO] * (d + 1)
    for i in range(d + 1):
        basis = [FP3_ONE]
        denom = 1
        for j in range(d + 1):
            if j == i:
                continue
            denom = (denom * ((i - j) % P)) % P
            # Multiply basis by (x - j)
            nxt = [FP3_ZERO] * (len(basis) + 1)
            neg_j = (P - j) % P
            for k, b in enumerate(basis):
                nxt[k] = fp3_add(nxt[k], fp3_mul_base(b, neg_j))
                nxt[k + 1] = fp3_add(nxt[k + 1], b)
            basis = nxt
        scale = fp3_mul_base(ys[i], pow(denom, P - 2, P))
        for k in range(d + 1):
            res[k] = fp3_add(res[k], fp3_mul(basis[k], scale))
    return res


def _bind_lsb(vec: list[Fp3], r: Fp3) -> list[Fp3]:
    half = len(vec) // 2
    out = [FP3_ZERO] * half
    for i in range(half):
        v0 = vec[2 * i]
        v1 = vec[2 * i + 1]
        out[i] = fp3_add(v0, fp3_mul(r, fp3_sub(v1, v0)))
    return out


def py_forge_zerocheck(
    low_vars: int,
    high_vars: int,
    fp_scopes: list[str],
    fp3_scopes: list[str],
    pub_cols: list[dict],
    constraints: list[list[dict]],
    fp_mles: list[list[int]],
    fp3_limb_mles: list[list[list[int]]],
    binding: bytes,
    tr: Blake3Transcript,
) -> dict:
    """Honest-commitment propagating-lie ZeroCheck forger in pure Python.

    Commits HONESTLY to the provided (possibly cheated!) witnesses, runs every sumcheck round
    with `ys[0] = current_claim - ys[1]` so EVERY round sum `g(0) + g(1) == claim` passes, and
    returns honest openings at the verifier's final random point. If all constraints vanish on
    {0,1}^n, the resulting proof is 100% valid; if any constraint fails, verification passes
    every sumcheck round and rejects specifically at `ZeroCheck final_claim mismatch`.
    """
    num_vars = low_vars + high_vars
    max_deg = 1 + max((max((len(m["v"]) for m in c), default=0) for c in constraints), default=0)
    fp_coms = [mle_digest(c) for c in fp_mles]
    fp3_coms = [[mle_digest(l) for l in limbs] for limbs in fp3_limb_mles]

    tr.absorb_bytes(b"zc_domain", b"multilinear-zerocheck-v1")
    tr.absorb_bytes(
        b"zc_spec_digest",
        zc_spec_digest(low_vars, high_vars, fp_scopes, fp3_scopes, pub_cols, constraints),
    )
    tr.absorb_u64(b"zc_low_vars", low_vars)
    tr.absorb_u64(b"zc_high_vars", high_vars)
    tr.absorb_u64(b"zc_max_deg", max_deg)
    tr.absorb_u64(b"zc_n_constraints", len(constraints))
    tr.absorb_u64(b"zc_n_fp", len(fp_scopes))
    tr.absorb_u64(b"zc_n_fp3", len(fp3_scopes))
    tr.absorb_u64(b"zc_n_pub", len(pub_cols))
    tr.absorb_bytes(b"zc_binding", binding)
    for c in fp_coms:
        tr.absorb_bytes(b"zc_com_fp", c)
    for limbs in fp3_coms:
        for l in limbs:
            tr.absorb_bytes(b"zc_com_fp3_limb", l)

    gamma = tr.squeeze_fp3(b"zc_gamma")
    r_eq_low = [tr.squeeze_fp3(b"zc_r_eq_low") for _ in range(low_vars)]
    r_eq_high = [tr.squeeze_fp3(b"zc_r_eq_high") for _ in range(high_vars)]

    g_pows = [FP3_ONE]
    for _ in range(1, len(constraints)):
        g_pows.append(fp3_mul(g_pows[-1], gamma))

    eq_low = eq_table(r_eq_low)
    eq_high = eq_table(r_eq_high)
    w_fp = [[fp3_from_base(v) for v in col] for col in fp_mles]
    w_fp3 = [
        [(l0, l1, l2) for l0, l1, l2 in zip(limbs[0], limbs[1], limbs[2])]
        for limbs in fp3_limb_mles
    ]
    pub_scopes = [pub_col_scope(p) for p in pub_cols]
    w_pub = [[fp3_from_base(v) for v in materialize_pub_col(p, low_vars, high_vars)] for p in pub_cols]

    tr.absorb_u64(b"sc_num_vars", num_vars)
    tr.absorb_u64(b"sc_max_deg", max_deg)
    tr.absorb_fp3(b"sc_claim", FP3_ZERO)

    cur_low = 1 << low_vars
    cur_high = 1 << high_vars
    current_claim = FP3_ZERO
    round_polys: list[list[list[int]]] = []
    challenges: list[Fp3] = []

    def eval_batched(fv: list[Fp3], f3v: list[Fp3], pv: list[Fp3]) -> Fp3:
        acc = FP3_ZERO
        for gp, c in zip(g_pows, constraints):
            acc = fp3_add(acc, fp3_mul(gp, eval_poly_expr(c, fv, f3v, pv)))
        return acc

    for rnd in range(num_vars):
        binding_low = rnd < low_vars
        ys = [FP3_ZERO] * (max_deg + 1)
        if binding_low:
            half_low = cur_low // 2
            for r_idx in range(cur_high):
                eq_h = eq_high[r_idx]
                row_off = r_idx * cur_low
                for m_idx in range(half_low):
                    e0 = fp3_mul(eq_h, eq_low[2 * m_idx])
                    e1 = fp3_mul(eq_h, eq_low[2 * m_idx + 1])
                    e_step = fp3_sub(e1, e0)
                    f_cur, f_st = [], []
                    for w, sc in zip(w_fp, fp_scopes):
                        if sc == "full":
                            v0, v1 = w[row_off + 2 * m_idx], w[row_off + 2 * m_idx + 1]
                        elif sc == "high":
                            v0 = v1 = w[r_idx]
                        else:
                            v0, v1 = w[2 * m_idx], w[2 * m_idx + 1]
                        f_cur.append(v0); f_st.append(fp3_sub(v1, v0))
                    f3_cur, f3_st = [], []
                    for w, sc in zip(w_fp3, fp3_scopes):
                        if sc == "full":
                            v0, v1 = w[row_off + 2 * m_idx], w[row_off + 2 * m_idx + 1]
                        elif sc == "high":
                            v0 = v1 = w[r_idx]
                        else:
                            v0, v1 = w[2 * m_idx], w[2 * m_idx + 1]
                        f3_cur.append(v0); f3_st.append(fp3_sub(v1, v0))
                    p_cur, p_st = [], []
                    for w, sc in zip(w_pub, pub_scopes):
                        if sc == "full":
                            v0, v1 = w[row_off + 2 * m_idx], w[row_off + 2 * m_idx + 1]
                        elif sc == "high":
                            v0 = v1 = w[r_idx]
                        else:
                            v0, v1 = w[2 * m_idx], w[2 * m_idx + 1]
                        p_cur.append(v0); p_st.append(fp3_sub(v1, v0))
                    e_cur = e0
                    for k in range(max_deg + 1):
                        ys[k] = fp3_add(ys[k], fp3_mul(e_cur, eval_batched(f_cur, f3_cur, p_cur)))
                        e_cur = fp3_add(e_cur, e_step)
                        f_cur = [fp3_add(a, b) for a, b in zip(f_cur, f_st)]
                        f3_cur = [fp3_add(a, b) for a, b in zip(f3_cur, f3_st)]
                        p_cur = [fp3_add(a, b) for a, b in zip(p_cur, p_st)]
        else:
            half_high = cur_high // 2
            eq_l = eq_low[0]
            for m_idx in range(half_high):
                e0 = fp3_mul(eq_l, eq_high[2 * m_idx])
                e1 = fp3_mul(eq_l, eq_high[2 * m_idx + 1])
                e_step = fp3_sub(e1, e0)
                f_cur, f_st = [], []
                for w, sc in zip(w_fp, fp_scopes):
                    if sc in ("full", "high"):
                        v0, v1 = w[2 * m_idx], w[2 * m_idx + 1]
                    else:
                        v0 = v1 = w[0]
                    f_cur.append(v0); f_st.append(fp3_sub(v1, v0))
                f3_cur, f3_st = [], []
                for w, sc in zip(w_fp3, fp3_scopes):
                    if sc in ("full", "high"):
                        v0, v1 = w[2 * m_idx], w[2 * m_idx + 1]
                    else:
                        v0 = v1 = w[0]
                    f3_cur.append(v0); f3_st.append(fp3_sub(v1, v0))
                p_cur, p_st = [], []
                for w, sc in zip(w_pub, pub_scopes):
                    if sc in ("full", "high"):
                        v0, v1 = w[2 * m_idx], w[2 * m_idx + 1]
                    else:
                        v0 = v1 = w[0]
                    p_cur.append(v0); p_st.append(fp3_sub(v1, v0))
                e_cur = e0
                for k in range(max_deg + 1):
                    ys[k] = fp3_add(ys[k], fp3_mul(e_cur, eval_batched(f_cur, f3_cur, p_cur)))
                    e_cur = fp3_add(e_cur, e_step)
                    f_cur = [fp3_add(a, b) for a, b in zip(f_cur, f_st)]
                    f3_cur = [fp3_add(a, b) for a, b in zip(f3_cur, f3_st)]
                    p_cur = [fp3_add(a, b) for a, b in zip(p_cur, p_st)]

        # Propagate lie so EVERY round g(0) + g(1) == current_claim passes!
        ys[0] = fp3_sub(current_claim, ys[1])
        coeffs = py_interp_consecutive(ys)
        tr.absorb_u64(b"sc_poly_len", len(coeffs))
        for c in coeffs:
            tr.absorb_fp3(b"sc_c", c)
        r = tr.squeeze_fp3(b"sc_r")
        current_claim = poly_eval(coeffs, r)
        if binding_low:
            eq_low = _bind_lsb(eq_low, r)
            w_fp = [_bind_lsb(w, r) if sc in ("full", "low") else w for w, sc in zip(w_fp, fp_scopes)]
            w_fp3 = [_bind_lsb(w, r) if sc in ("full", "low") else w for w, sc in zip(w_fp3, fp3_scopes)]
            w_pub = [_bind_lsb(w, r) if sc in ("full", "low") else w for w, sc in zip(w_pub, pub_scopes)]
            cur_low //= 2
        else:
            eq_high = _bind_lsb(eq_high, r)
            w_fp = [_bind_lsb(w, r) if sc in ("full", "high") else w for w, sc in zip(w_fp, fp_scopes)]
            w_fp3 = [_bind_lsb(w, r) if sc in ("full", "high") else w for w, sc in zip(w_fp3, fp3_scopes)]
            w_pub = [_bind_lsb(w, r) if sc in ("full", "high") else w for w, sc in zip(w_pub, pub_scopes)]
            cur_high //= 2
        round_polys.append([list(c) for c in coeffs])
        challenges.append(r)

    r_low = challenges[:low_vars]
    r_high = challenges[low_vars:]
    fp_evals = [w[0] for w in w_fp]
    fp3_limb_evals = []
    for limbs, sc in zip(fp3_limb_mles, fp3_scopes):
        pt = challenges if sc == "full" else (r_high if sc == "high" else r_low)
        fp3_limb_evals.append([mle_eval_fp(l, pt) for l in limbs])
    for e in fp_evals:
        tr.absorb_fp3(b"zc_eval_fp", e)
    for limbs in fp3_limb_evals:
        for e in limbs:
            tr.absorb_fp3(b"zc_eval_fp3_limb", e)
    return {
        "round_polys": round_polys,
        "fp_evals": [list(e) for e in fp_evals],
        "fp3_limb_evals": [[list(e) for e in limbs] for limbs in fp3_limb_evals],
    }


def py_forge_logup(
    q_low_vars: int,
    q_high_vars: int,
    table: dict,
    active_masks: list[dict | None],
    q_mles: list[list[list[int]]],
    fake_m: list[int],
    binding: bytes,
    tr: Blake3Transcript,
) -> tuple[dict, dict]:
    """Honest-commitment LogUp forger in pure Python.

    Commits honestly to mutated queries + fake multiplicity, computes exact rational helpers
    h_q and h_t after (gamma, alpha) are squeezed, proves BOTH query_zc and table_zc honestly
    (both pass!), and lets verify_logup_against_oracles catch the broken sum equality!
    """
    q_vars = q_low_vars + q_high_vars
    t_vars = table["table_vars"]
    w = table["width"]
    n_q = len(active_masks)
    q_coms = [[mle_digest(c) for c in grp] for grp in q_mles]
    m_com = mle_digest(fake_m)

    tr.absorb_bytes(b"lu_domain", b"multilinear-logup-v1")
    tr.absorb_bytes(b"lu_spec_digest", logup_spec_digest(q_low_vars, q_high_vars, table, active_masks))
    tr.absorb_u64(b"lu_q_vars", q_vars)
    tr.absorb_u64(b"lu_t_vars", t_vars)
    tr.absorb_u64(b"lu_width", w)
    tr.absorb_u64(b"lu_n_queries", n_q)
    tr.absorb_bytes(b"lu_table_digest", logup_table_digest(table))
    tr.absorb_bytes(b"lu_binding", binding)
    for grp in q_coms:
        for c in grp:
            tr.absorb_bytes(b"lu_com_q", c)
    tr.absorb_bytes(b"lu_com_m", m_com)

    gamma = tr.squeeze_fp3(b"lu_gamma")
    alpha = tr.squeeze_fp3(b"lu_alpha")
    g_pows = [FP3_ONE]
    for _ in range(1, w):
        g_pows.append(fp3_mul(g_pows[-1], gamma))

    q_len = 1 << q_vars
    h_q_limbs: list[list[list[int]]] = []
    for l, grp in enumerate(q_mles):
        mask = active_masks[l]
        mask_vals = materialize_pub_col(mask, q_low_vars, q_high_vars) if mask is not None else None
        l0, l1, l2 = [], [], []
        for idx in range(q_len):
            pack = FP3_ZERO
            for j, gp in enumerate(g_pows):
                pack = fp3_add(pack, fp3_mul_base(gp, grp[j][idx]))
            inv = fp3_inv(fp3_sub(alpha, pack))
            val = fp3_mul_base(inv, mask_vals[idx]) if mask_vals is not None else inv
            l0.append(val[0]); l1.append(val[1]); l2.append(val[2])
        h_q_limbs.append([l0, l1, l2])

    t_len = 1 << t_vars
    ht0, ht1, ht2 = [], [], []
    for y in range(t_len):
        pack = FP3_ZERO
        for j, gp in enumerate(g_pows):
            pack = fp3_add(pack, fp3_mul_base(gp, table["cols"][j][y]))
        val = fp3_mul_base(fp3_inv(fp3_sub(alpha, pack)), fake_m[y])
        ht0.append(val[0]); ht1.append(val[1]); ht2.append(val[2])
    h_t_limbs = [ht0, ht1, ht2]

    hq_coms = [[mle_digest(lm) for lm in limbs] for limbs in h_q_limbs]
    ht_com = [mle_digest(lm) for lm in h_t_limbs]
    for limbs in hq_coms:
        for c in limbs:
            tr.absorb_bytes(b"lu_com_hq_limb", c)
    for c in ht_com:
        tr.absorb_bytes(b"lu_com_ht_limb", c)

    q_pubs: list[dict] = []
    q_cons: list[list[dict]] = []
    for l, mask in enumerate(active_masks):
        terms: list[dict] = []
        if alpha != FP3_ZERO:
            terms.append({"c": list(alpha), "v": [["fp3", l]]})
        for j, gp in enumerate(g_pows):
            if gp != FP3_ZERO:
                neg_gp = ((P - gp[0]) % P, (P - gp[1]) % P, (P - gp[2]) % P)
                terms.append({"c": list(neg_gp), "v": [["fp3", l], ["fp", l * w + j]]})
        if mask is None:
            terms.append({"c": [P - 1, 0, 0], "v": []})
        else:
            p_idx = len(q_pubs)
            q_pubs.append(mask)
            terms.append({"c": [P - 1, 0, 0], "v": [["pub", p_idx]]})
        q_cons.append(terms)
    flat_q_mles = [m for grp in q_mles for m in grp]
    query_zc = py_forge_zerocheck(
        q_low_vars, q_high_vars, ["full"] * (n_q * w), ["full"] * n_q,
        q_pubs, q_cons, flat_q_mles, h_q_limbs, b"logup-q-zc", tr,
    )

    t_pubs = [{"kind": "explicit", "evals": col} for col in table["cols"]]
    t_terms: list[dict] = []
    if alpha != FP3_ZERO:
        t_terms.append({"c": list(alpha), "v": [["fp3", 0]]})
    for j, gp in enumerate(g_pows):
        if gp != FP3_ZERO:
            neg_gp = ((P - gp[0]) % P, (P - gp[1]) % P, (P - gp[2]) % P)
            t_terms.append({"c": list(neg_gp), "v": [["fp3", 0], ["pub", j]]})
    t_terms.append({"c": [P - 1, 0, 0], "v": [["fp", 0]]})
    table_zc = py_forge_zerocheck(
        t_vars, 0, ["full"], ["full"], t_pubs, [t_terms],
        [fake_m], [h_t_limbs], b"logup-t-zc", tr,
    )

    half_q = [fp3_from_base(INV_TWO)] * q_vars
    half_t = [fp3_from_base(INV_TWO)] * t_vars
    hq_half = [[mle_eval_fp(lm, half_q) for lm in limbs] for limbs in h_q_limbs]
    ht_half = [mle_eval_fp(lm, half_t) for lm in h_t_limbs]
    for limbs in hq_half:
        for e in limbs:
            tr.absorb_fp3(b"lu_hq_half", e)
    for e in ht_half:
        tr.absorb_fp3(b"lu_ht_half", e)

    proof = {
        "h_q_coms": [[c.hex() for c in limbs] for limbs in hq_coms],
        "h_t_com": [c.hex() for c in ht_com],
        "query_zc": query_zc,
        "table_zc": table_zc,
        "h_q_half": [[list(e) for e in limbs] for limbs in hq_half],
        "h_t_half": [list(e) for e in ht_half],
    }
    wit = {"m": fake_m, "h_q": h_q_limbs, "h_t": h_t_limbs}
    return proof, wit


def expect_reject(label: str, fn, expected_substr: str | None = None) -> None:
    try:
        fn()
    except RuntimeError as exc:
        if expected_substr is not None and expected_substr not in str(exc):
            raise RuntimeError(
                f"CHEAT {label} rejected with wrong reason '{exc}' (expected substring '{expected_substr}')"
            ) from exc
        return
    raise RuntimeError(f"CHEAT ACCEPTED: {label} should have been rejected!")


def verify_circ_bundle(b: dict) -> None:
    audit_circuit_tables_and_degrees(b["spec"], b["tag"])
    tr = Blake3Transcript(b["tag"].encode("utf-8"))
    verify_circuit_against_witnesses(b["spec"], b["cols"], b["proof"], b["aux"], b["binding"].encode("utf-8"), tr)
    require(tr.squeeze_fp3(b"oracle_post") == parse_fp3(b["post"]), f"{b['tag']} post challenge mismatch")


def main() -> int:
    # Self-check incremental pure-Python BLAKE3 and Fp3 inversion.
    require(
        blake3_hash(bytes(i % 251 for i in range(2048))).hex()
        == "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        "BLAKE3 2048-byte vector mismatch",
    )
    require(
        blake3_hash(bytes(i % 251 for i in range(4096))).hex()
        == "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
        "BLAKE3 4096-byte vector mismatch",
    )
    sample_a = (123456789, P - 7, 42424242)
    require(fp3_mul(sample_a, fp3_inv(sample_a)) == FP3_ONE, "fp3_inv self-check failed")

    # Self-check Python scalar reference canonical & domain enforcement across ALL 65,536 u16s!
    canon_count = 0
    excluded_count = 0
    for bits in range(65536):
        if py_is_canonical(bits):
            canon_count += 1
        else:
            excluded_count += 1
            expect_reject(f"py_bf16_add bad 0x{bits:04X}", lambda b=bits: py_bf16_add(0, b))
            expect_reject(f"py_bf16_sub bad 0x{bits:04X}", lambda b=bits: py_bf16_sub(0, b))
            expect_reject(f"py_strict_argmax bad 0x{bits:04X}", lambda b=bits: py_strict_argmax([0, b]))
    require(canon_count == 65_025 and excluded_count == 511, "BF16 canonical partition count mismatch")
    expect_reject("py_recip(0)", lambda: py_recip(0))
    expect_reject("py_rsqrt(0)", lambda: py_rsqrt(0))
    expect_reject("py_exp_nonpos(+1)", lambda: py_exp_nonpos(0x3F80))
    expect_reject("py_v_q20(e=142)", lambda: py_v_q20(0x4700))
    expect_reject("py_layernorm length mismatch", lambda: py_layernorm_row([0x3F80, 0x3F80], [0x3F80], [0]))

    print("[m3-oracle] Rebuilding release prover-cli...")
    subprocess.run(
        ["cargo", "build", "--offline", "--release", "-p", "prover-cli"],
        cwd=REPO_ROOT,
        check=True,
    )
    cli = REPO_ROOT / "target" / "release" / "prover-cli"
    proc = subprocess.run([str(cli), "m3-oracle-dump"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    dump = json.loads(proc.stdout)
    require(dump["modulus"] == P, "Goldilocks modulus mismatch")
    require(dump["m1_m3_parity_ok"] is True, "M1<->M3 exhaustive 65,025 BF16 parity failed")

    # 1) Public indicators
    ind = dump["indicators"]
    r_row = [parse_fp3(x) for x in ind["r_row"]]
    r_col = [parse_fp3(x) for x in ind["r_col"]]
    require(prefix_lt_eval(r_row, 5) == parse_fp3(ind["prefix_lt_5"]), "prefix_lt_eval mismatch")
    require(causal_indicator_eval(r_row, r_col, 5) == parse_fp3(ind["causal_5"]), "causal_indicator_eval mismatch")
    require(argmax_below_eval(r_row, r_col, 2, [1, 5, 0, 7]) == parse_fp3(ind["argmax_below"]), "argmax_below_eval mismatch")
    print("[m3-oracle] Public indicator MLEs (Prefix~, Causal~, ArgmaxBelow~): OK")

    # 2) Verify all 8 single-domain circuits + independent Python table/constraint audits + direct
    #    output-column parity AND zero-padding checks!
    def check_1d_out_col(bundle: dict, out_col: int, expected: list[int], label: str) -> None:
        col = bundle["cols"][out_col]
        n_act = len(expected)
        exp_fp = [v % P for v in expected]
        require(col[:n_act] == exp_fp, f"{label}: direct output column active mismatch")
        require(all(v == 0 for v in col[n_act:]), f"{label}: non-zero output column on padded lanes!")

    def has_norm_poly(constraints: list[list[dict]], want_terms: list[tuple[Fp3, tuple[tuple[str, int], ...]]]) -> bool:
        want = sorted(want_terms)
        for c in constraints:
            norm = sorted((parse_fp3(m["c"]), tuple(sorted((k, idx) for k, idx in m["v"]))) for m in c)
            if norm == want:
                return True
        return False

    rr = dump["round_rne"]
    verify_circ_bundle(rr["bundle"])
    rr_exp = [py_round_rne(v, e) for v, e in zip(rr["vals"], rr["exp2s"])]
    require(rr["out"] == rr_exp, "round_rne output mismatch vs Python")
    check_1d_out_col(rr["bundle"], rr["out_col"], rr_exp, "round_rne")
    # Independent structural audit of load-bearing round_rne constraints (tie guard, zero-lane
    # pinning, standalone payload padding closure).
    rr_cons = rr["bundle"]["spec"]["constraints"]
    wc = rr["wire_cols"]
    require(
        has_norm_poly(rr_cons, [(FP3_ONE, tuple(sorted([("fp", wc["en_hi"]), ("fp", wc["rem_eq_half"]), ("fp", wc["rem_gt_half"])])))]),
        "round_rne missing ehi * rem_eq_half * rem_gt_half == 0 tie guard!",
    )
    require(
        has_norm_poly(rr_cons, [(FP3_ONE, tuple(sorted([("fp", wc["is_zero"]), ("fp", wc["mag"])])))]),
        "round_rne missing is_zero * mag == 0!",
    )
    require(
        has_norm_poly(rr_cons, [(FP3_ONE, tuple(sorted([("fp", wc["is_zero"]), ("fp", wc["msb"])])))]),
        "round_rne missing is_zero * msb == 0 helper pin!",
    )
    require(
        has_off_mask_zero_constraint(rr_cons, 0, wc["val"])
        and has_off_mask_zero_constraint(rr_cons, 0, wc["exp2"]),
        "round_rne missing standalone padded payload zero closure on val/exp2!",
    )

    ba = dump["bf16_add"]
    verify_circ_bundle(ba["bundle"])
    ba_exp = [py_bf16_add(a, b) for a, b in zip(ba["a"], ba["b"])]
    require(ba["out"] == ba_exp, "bf16_add mismatch")
    check_1d_out_col(ba["bundle"], ba["out_col"], ba_exp, "bf16_add")

    bm = dump["bf16_mul"]
    verify_circ_bundle(bm["bundle"])
    bm_exp = [py_bf16_mul(a, b) for a, b in zip(bm["a"], bm["b"])]
    require(bm["out"] == bm_exp, "bf16_mul mismatch")
    check_1d_out_col(bm["bundle"], bm["out_col"], bm_exp, "bf16_mul")

    rsq = dump["rsqrt"]
    verify_circ_bundle(rsq["bundle"])
    rsq_exp = [py_rsqrt(x) for x in rsq["x"]]
    require(rsq["out"] == rsq_exp, "rsqrt mismatch")
    check_1d_out_col(rsq["bundle"], rsq["out_col"], rsq_exp, "rsqrt")

    rec = dump["recip"]
    verify_circ_bundle(rec["bundle"])
    rec_exp = [py_recip(x) for x in rec["x"]]
    require(rec["out"] == rec_exp, "recip mismatch")
    check_1d_out_col(rec["bundle"], rec["out_col"], rec_exp, "recip")

    ex = dump["exp_nonpos"]
    verify_circ_bundle(ex["bundle"])
    ex_exp = [py_exp_nonpos(x) for x in ex["x"]]
    require(ex["out"] == ex_exp, "exp_nonpos mismatch")
    check_1d_out_col(ex["bundle"], ex["out_col"], ex_exp, "exp_nonpos")

    ge = dump["gelu_new"]
    verify_circ_bundle(ge["bundle"])
    ge_exp = [py_gelu_new(x) for x in ge["x"]]
    require(ge["out"] == ge_exp, "gelu_new mismatch")
    check_1d_out_col(ge["bundle"], ge["out_col"], ge_exp, "gelu_new")

    vq = dump["v_q20"]
    verify_circ_bundle(vq["bundle"])
    vq_exp = [py_v_q20(x) for x in vq["x"]]
    require(vq["out"] == vq_exp, "v_q20 mismatch")
    check_1d_out_col(vq["bundle"], vq["out_col"], vq_exp, "v_q20")
    vq_tbl = [t for t in vq["bundle"]["spec"]["tables"] if t["name"] == "vq20_exp_0_141"][0]
    require(max(vq_tbl["cols"][0]) == 141, "V_q20 table allowed e > 141!")
    print("[m3-oracle] All 8 single-domain M3 circuits + 12 table audits + direct output-column parity: OK")

    # 3) Verify all 4 dual-domain circuits (RowAlignment, LayerNorm, CausalSoftmax, Argmax)
    #    with independent structural spec checks AND direct witness output-column parity!
    ra = dump["row_alignment"]
    audit_dual_domain_wiring(ra["spec"], "row_alignment")
    require(
        {"kind": "col_range", "lo": 1, "hi": 4} in ra["spec"]["row_circuit"]["pub_cols"]
        and {"kind": "active_rect", "row_lo": 1, "row_hi": 4, "col_lo": 0, "col_hi": 9}
        in ra["spec"]["cell_circuit"]["pub_cols"],
        "row_alignment shifted window pub_cols missing",
    )
    require(
        any(
            rs["cell_col"] == ra["is_max_col"]
            and rs["rhs_row_pubs"] == [[{"kind": "col_range", "lo": 1, "hi": 4}, 1]]
            for rs in ra["spec"]["row_sums"]
        ),
        "row_alignment shifted RowSum(is_max) == I_row missing",
    )
    tr_ra = Blake3Transcript(ra["tag"].encode("utf-8"))
    verify_dual_domain_against_witnesses(
        ra["spec"], ra["row_cols"], None, ra["cell_cols"], ra["proof"], ra["aux"], ra["binding"].encode("utf-8"), tr_ra
    )
    require(tr_ra.squeeze_fp3(b"oracle_post") == parse_fp3(ra["post"]), "row_alignment post mismatch")
    ra_rows, ra_cols, ra_off = ra["real_rows"], ra["real_cols"], ra["row_offset"]
    require(ra_rows == 3 and ra_cols == 9 and ra_off == 1, "row_alignment fixture shape")
    # Explicitly verify truncating right-shift boundaries (delta = 16, 17, 23, 24 +/-)
    require(ra["aligned"][1:9] == [255, -255, 127, -127, 1, -1, 0, 0], "row_alignment truncating shift mismatch")
    ra_mu_col = ra["row_cols"][ra["mu_col"]]
    ra_al_col = ra["cell_cols"][ra["aligned_col"]]
    ra_cv = ra["spec"]["cell_circuit"]["low_vars"]
    ra_rv = ra["spec"]["cell_circuit"]["high_vars"]
    for t in range(1 << ra_rv):
        if ra_off <= t < ra_off + ra_rows:
            lr = t - ra_off
            row = ra["x"][lr * ra_cols : (lr + 1) * ra_cols]
            mu = max((b >> 7) & 0xFF for b in row)
            require(ra["mus"][lr] == mu and ra_mu_col[t] == mu, f"row_alignment mu[{t}] mismatch")
            exp_al = [py_align(b, mu) for b in row]
            require(ra["aligned"][lr * ra_cols : (lr + 1) * ra_cols] == exp_al, "row_alignment aligned mismatch")
            for c in range(1 << ra_cv):
                got = ra_al_col[(t << ra_cv) | c]
                want = (exp_al[c] % P) if c < ra_cols else 0
                require(got == want, f"row_alignment cell col ({t},{c}) mismatch")
        else:
            require(ra_mu_col[t] == 0, f"row_alignment inactive row {t} mu != 0")
            for c in range(1 << ra_cv):
                require(ra_al_col[(t << ra_cv) | c] == 0, f"row_alignment inactive cell ({t},{c}) != 0")

    ln = dump["layernorm"]
    audit_dual_domain_wiring(ln["spec"], "layernorm")
    require(ln["spec"]["col_circuit"] is not None, "layernorm missing col_circuit")
    require(
        any(rs["rhs_row_cols"] == [[ln["q_col"], 5], [ln["r_col"], 1]] for rs in ln["spec"]["row_sums"]),
        "layernorm RowSum(m) == 5*q + r identity missing",
    )
    tr_ln = Blake3Transcript(ln["tag"].encode("utf-8"))
    verify_dual_domain_against_witnesses(
        ln["spec"], ln["row_cols"], ln["col_cols"], ln["cell_cols"], ln["proof"], ln["aux"], ln["binding"].encode("utf-8"), tr_ln
    )
    require(tr_ln.squeeze_fp3(b"oracle_post") == parse_fp3(ln["post"]), "layernorm post mismatch")
    ln_out_col = ln["cell_cols"][ln["out_bits_col"]]
    ln_dv = ln["spec"]["cell_circuit"]["low_vars"]
    ln_rv = ln["spec"]["cell_circuit"]["high_vars"]
    for t in range(1 << ln_rv):
        if t < 3:
            exp_row = py_layernorm_row(ln["x"][t * 5 : (t + 1) * 5], ln["gamma"], ln["beta"])
            require(ln["out"][t * 5 : (t + 1) * 5] == exp_row, f"layernorm row {t} mismatch")
            for j in range(1 << ln_dv):
                want = exp_row[j] if j < 5 else 0
                require(ln_out_col[(t << ln_dv) | j] == want, f"layernorm cell col ({t},{j}) mismatch")
        else:
            for j in range(1 << ln_dv):
                require(ln_out_col[(t << ln_dv) | j] == 0, f"layernorm padded cell ({t},{j}) != 0")

    sm = dump["causal_softmax"]
    audit_dual_domain_wiring(sm["spec"], "causal_softmax")
    sm_pubs = sm["spec"]["cell_circuit"]["pub_cols"]
    require({"kind": "causal_triangle", "active_len": 4} in sm_pubs, "softmax CausalTriangle missing")
    ic_pub_idx = sm_pubs.index({"kind": "causal_triangle", "active_len": 4})
    sm_cons = sm["spec"]["cell_circuit"]["constraints"]
    for cname, cid in [
        ("sel", sm["sel_col"]),
        ("e_tilde", sm["e_tilde_col"]),
        ("prob_bits", sm["prob_bits_col"]),
        ("p_q16", sm["p_q16_col"]),
    ]:
        require(
            has_off_mask_zero_constraint(sm_cons, ic_pub_idx, cid),
            f"causal_softmax missing explicit (1 - I_causal) * {cname} == 0 constraint!",
        )
    tr_sm = Blake3Transcript(sm["tag"].encode("utf-8"))
    verify_dual_domain_against_witnesses(
        sm["spec"], sm["row_cols"], None, sm["cell_cols"], sm["proof"], sm["aux"], sm["binding"].encode("utf-8"), tr_sm
    )
    require(tr_sm.squeeze_fp3(b"oracle_post") == parse_fp3(sm["post"]), "softmax post mismatch")
    exp_p, exp_pq = py_causal_softmax(sm["scores"], 4)
    require(sm["probs"] == exp_p and sm["p_q16"] == exp_pq, "causal_softmax output mismatch")
    sm_p_col = sm["cell_cols"][sm["prob_bits_col"]]
    sm_pq_col = sm["cell_cols"][sm["p_q16_col"]]
    for t in range(4):
        for s in range(4):
            idx = (t << 2) | s
            require(sm_p_col[idx] == (exp_p[t * 4 + s] if s <= t else 0), f"softmax prob col ({t},{s}) mismatch")
            require(sm_pq_col[idx] == (exp_pq[t * 4 + s] if s <= t else 0), f"softmax p_q16 col ({t},{s}) mismatch")

    am = dump["argmax"]
    audit_dual_domain_wiring(am["dual_spec"], "argmax")
    am_pubs = am["dual_spec"]["cell_circuit"]["pub_cols"]
    require(
        {"kind": "active_rect", "row_lo": 3, "row_hi": 7, "col_lo": 0, "col_hi": 11} in am_pubs
        and {"kind": "argmax_below", "row_offset": 3, "y_star": [2, 10, 0, 0]} in am_pubs,
        "argmax public indicator constraints missing",
    )
    verify_argmax_bundle(am)
    am_win_col = am["row_cols"][am["win_col"]]
    am_log_col = am["cell_cols"][am["logits_col"]]
    am_off = am["am_spec"]["row_offset"]
    am_rows = am["am_spec"]["real_rows"]
    am_vs = am["am_spec"]["vocab_size"]
    am_vv = am["am_spec"]["v_vars"]
    for t in range(1 << am["am_spec"]["p_vars"]):
        if am_off <= t < am_off + am_rows:
            i = t - am_off
            row = am["logits"][i * am_vs : (i + 1) * am_vs]
            w_idx = py_strict_argmax(row)
            require(am["y_star"][i] == w_idx, f"argmax winner {i} mismatch")
            require(am_win_col[t] == row[w_idx], f"argmax win_col[{t}] mismatch")
            for v in range(1 << am_vv):
                want = row[v] if v < am_vs else 0
                require(am_log_col[(t << am_vv) | v] == want, f"argmax logits col ({t},{v}) mismatch")
        else:
            require(am_win_col[t] == 0, f"argmax inactive win_col[{t}] != 0")
            for v in range(1 << am_vv):
                require(am_log_col[(t << am_vv) | v] == 0, f"argmax inactive logits ({t},{v}) != 0")
    print("[m3-oracle] All 4 dual-domain circuits + structural audits + direct output-column parity: OK")

    # 4) Adversarial cheating-prover suite (including honest-commitment forges & mutation switches!)
    # Cheat 1: tamper ZeroCheck round poly on round_rne
    rr_bad1 = copy.deepcopy(rr["bundle"])
    rr_bad1["proof"]["zerocheck"]["round_polys"][0][0][0] = (rr_bad1["proof"]["zerocheck"]["round_polys"][0][0][0] + 1) % P
    expect_reject("round_rne ZeroCheck round_poly tamper", lambda: verify_circ_bundle(rr_bad1), "g(0)+g(1) != claim")

    # Cheat 2: tamper ZeroCheck final eval on round_rne
    rr_bad2 = copy.deepcopy(rr["bundle"])
    rr_bad2["proof"]["zerocheck"]["fp_evals"][0][0] = (rr_bad2["proof"]["zerocheck"]["fp_evals"][0][0] + 1) % P
    expect_reject("round_rne ZeroCheck fp_eval tamper", lambda: verify_circ_bundle(rr_bad2), "ZeroCheck final_claim mismatch")

    # Cheat 3: tamper LogUp h_q_half sum-equality claim
    rr_bad3 = copy.deepcopy(rr["bundle"])
    rr_bad3["proof"]["logups"][0]["h_q_half"][0][0][0] = (rr_bad3["proof"]["logups"][0]["h_q_half"][0][0][0] + 1) % P
    expect_reject("LogUp h_q_half tamper", lambda: verify_circ_bundle(rr_bad3), "h_q_half opening mismatch")

    # Cheat 4 (honest-commitment LogUp forge, NOT replay!): mutate a byte-table query limb to 256,
    # commit HONESTLY to mutated queries + fake multiplicity, prove BOTH query_zc and table_zc
    # honestly, and verify rejection specifically at 2^q * sum(h_q) != 2^t * sum(h_t)!
    rr_spec = rr["bundle"]["spec"]
    byte_tid = next(i for i, t in enumerate(rr_spec["tables"]) if t["name"] == "byte_u8")
    byte_tbl = rr_spec["tables"][byte_tid]
    byte_masks = [q["mask"] for q in rr_spec["lookups"] if q["table"] == byte_tid]
    byte_qids = [q["cols"] for q in rr_spec["lookups"] if q["table"] == byte_tid]
    bad_rr_cols = copy.deepcopy(rr["bundle"]["cols"])
    bad_rr_cols[byte_qids[0][0]][0] = 256  # out-of-range byte!
    bad_q_mles = [[bad_rr_cols[cid] for cid in ids] for ids in byte_qids]
    fake_m = list(rr["bundle"]["aux"]["logups"][byte_tid]["m"])
    lu_fp, lu_fw = py_forge_logup(
        rr_spec["low_vars"], rr_spec["high_vars"], byte_tbl, byte_masks,
        bad_q_mles, fake_m, b"byte_u8", Blake3Transcript(b"py-forge-lu-oob"),
    )
    expect_reject(
        "Honest-commitment LogUp out-of-range limb (256) forge",
        lambda: verify_logup_against_oracles(
            rr_spec["low_vars"], rr_spec["high_vars"], byte_tbl, byte_masks,
            bad_q_mles, lu_fp, lu_fw, b"byte_u8", Blake3Transcript(b"py-forge-lu-oob"),
        ),
        "LogUp 2^q * sum(h_q) != 2^t * sum(h_t)",
    )

    # Cheat 5: tamper LayerNorm RowSum cell_half claim
    ln_bad1 = copy.deepcopy(ln)
    ln_bad1["proof"]["rs_cell_half"][0][0] = (ln_bad1["proof"]["rs_cell_half"][0][0] + 1) % P
    expect_reject("LayerNorm RowSum cell_half tamper", lambda: verify_dual_domain_against_witnesses(
        ln_bad1["spec"], ln_bad1["row_cols"], ln_bad1["col_cols"], ln_bad1["cell_cols"],
        ln_bad1["proof"], ln_bad1["aux"], ln_bad1["binding"].encode("utf-8"), Blake3Transcript(ln_bad1["tag"].encode("utf-8")),
    ), "RowSum cell opening mismatch")

    # Cheat 6 (honest-commitment + mutation switch!): LayerNorm modular 5*q + r == 0 wraparound
    # on all-zero row 1 WITH consistent row_q_shifted, slack, and byte limbs!
    #   (a) LogUp OFF: honest ZeroCheck proof PASSES!
    #   (b) LogUp ON: honest-commitment LogUp forge REJECTS at sum equality!
    ln_rc = ln["spec"]["row_circuit"]
    bad_ln_rows = copy.deepcopy(ln["row_cols"])
    inv5 = pow(5, P - 2, P)
    fake_q = (P - inv5) % P
    max_bfp24 = (1 << 24) - 1
    fake_q_sh = (fake_q + max_bfp24) % P
    fake_q_slack = (2 * max_bfp24 - fake_q_sh) % P
    bad_ln_rows[ln["q_col"]][1] = fake_q
    bad_ln_rows[ln["q_shifted_col"]][1] = fake_q_sh
    bad_ln_rows[ln["q_val_limbs"][0]][1] = fake_q_sh
    for cid in ln["q_val_limbs"][1:]:
        bad_ln_rows[cid][1] = 0
    bad_ln_rows[ln["q_val_ts"]][1] = 254  # 256 - 2^(25 % 8)
    bad_ln_rows[ln["q_slack_col"]][1] = fake_q_slack
    bad_ln_rows[ln["q_slack_limbs"][0]][1] = fake_q_slack
    for cid in ln["q_slack_limbs"][1:]:
        bad_ln_rows[cid][1] = 0
    bad_ln_rows[ln["q_slack_ts"]][1] = 254
    bad_ln_rows[ln["r_col"]][1] = 1
    bad_ln_rows[ln["r_limb0"]][1] = 1
    bad_ln_rows[ln["r_slack"]][1] = 1 + (255 - 4)
    # (a) ZeroCheck-only (LogUp OFF) MUST ACCEPT!
    ln_zc_p = py_forge_zerocheck(
        ln_rc["low_vars"], ln_rc["high_vars"], ln_rc["col_scopes"], [],
        ln_rc["pub_cols"], ln_rc["constraints"], bad_ln_rows, [], b"ln-wrap-zc",
        Blake3Transcript(b"py-ln-wrap-zc"),
    )
    verify_zerocheck(
        ln_rc["low_vars"], ln_rc["high_vars"], ln_rc["col_scopes"], [],
        ln_rc["pub_cols"], ln_rc["constraints"], [mle_digest(c) for c in bad_ln_rows], [],
        ln_zc_p, b"ln-wrap-zc", Blake3Transcript(b"py-ln-wrap-zc"),
    )
    # (b) Byte-table LogUp ON MUST REJECT at sum equality!
    ln_btid = next(i for i, t in enumerate(ln_rc["tables"]) if t["name"] == "byte_u8")
    ln_btbl = ln_rc["tables"][ln_btid]
    ln_bmasks = [q["mask"] for q in ln_rc["lookups"] if q["table"] == ln_btid]
    ln_bqids = [q["cols"] for q in ln_rc["lookups"] if q["table"] == ln_btid]
    ln_bad_q = [[bad_ln_rows[cid] for cid in ids] for ids in ln_bqids]
    ln_fake_m = list(ln["aux"]["row_aux"]["logups"][ln_btid]["m"])
    ln_lfp, ln_lfw = py_forge_logup(
        ln_rc["low_vars"], ln_rc["high_vars"], ln_btbl, ln_bmasks,
        ln_bad_q, ln_fake_m, b"byte_u8", Blake3Transcript(b"py-ln-wrap-lu"),
    )
    expect_reject(
        "LayerNorm modular 5*q+r wraparound (honest-commitment LogUp forge)",
        lambda: verify_logup_against_oracles(
            ln_rc["low_vars"], ln_rc["high_vars"], ln_btbl, ln_bmasks,
            ln_bad_q, ln_lfp, ln_lfw, b"byte_u8", Blake3Transcript(b"py-ln-wrap-lu"),
        ),
        "LogUp 2^q * sum(h_q) != 2^t * sum(h_t)",
    )

    # Cheat 7 (honest-commitment propagating-lie + mutation switch!):
    # CausalSoftmax `cheat_future_p_q16_mass`: set P_q16[0, 1] = 1 AND update ALL coupled
    # P_q16 range-check limbs/slack honestly (so ZERO range-check constraints trip!).
    sm_cc = sm["spec"]["cell_circuit"]
    bad_sm_cells = copy.deepcopy(sm["cell_cols"])
    bad_sm_cells[sm["p_q16_col"]][1] = 1
    bad_sm_cells[sm["p_q16_val_limbs"][0]][1] = 1
    for cid in sm["p_q16_val_limbs"][1:]:
        bad_sm_cells[cid][1] = 0
    bad_sm_cells[sm["p_q16_val_ts"]][1] = 254  # 17 bits -> 256 - 2^1 = 254
    bad_sm_cells[sm["p_q16_slack_col"]][1] = 65_535
    bad_sm_cells[sm["p_q16_slack_limbs"][0]][1] = 255
    bad_sm_cells[sm["p_q16_slack_limbs"][1]][1] = 255
    bad_sm_cells[sm["p_q16_slack_limbs"][2]][1] = 0
    bad_sm_cells[sm["p_q16_slack_ts"]][1] = 254
    # (a) Full circuit: propagating-lie forge passes EVERY round and rejects ONLY at final_claim!
    sm_fp = py_forge_zerocheck(
        sm_cc["low_vars"], sm_cc["high_vars"], sm_cc["col_scopes"], [],
        sm_cc["pub_cols"], sm_cc["constraints"], bad_sm_cells, [], b"sm-future",
        Blake3Transcript(b"py-sm-future"),
    )
    expect_reject(
        "CausalSoftmax cheat_future_p_q16_mass (honest-commitment propagating-lie forge)",
        lambda: verify_zerocheck(
            sm_cc["low_vars"], sm_cc["high_vars"], sm_cc["col_scopes"], [],
            sm_cc["pub_cols"], sm_cc["constraints"], [mle_digest(c) for c in bad_sm_cells], [],
            sm_fp, b"sm-future", Blake3Transcript(b"py-sm-future"),
        ),
        "ZeroCheck final_claim mismatch",
    )
    # (b) Mutation switch: drop final 2 P_q16 off-triangle/alignment constraints -> SAME witness ACCEPTS!
    sm_cons_dropped = sm_cc["constraints"][:-2]
    sm_mp = py_forge_zerocheck(
        sm_cc["low_vars"], sm_cc["high_vars"], sm_cc["col_scopes"], [],
        sm_cc["pub_cols"], sm_cons_dropped, bad_sm_cells, [], b"sm-future-mut",
        Blake3Transcript(b"py-sm-future-mut"),
    )
    verify_zerocheck(
        sm_cc["low_vars"], sm_cc["high_vars"], sm_cc["col_scopes"], [],
        sm_cc["pub_cols"], sm_cons_dropped, [mle_digest(c) for c in bad_sm_cells], [],
        sm_mp, b"sm-future-mut", Blake3Transcript(b"py-sm-future-mut"),
    )

    # Cheat 8: Argmax `cheat_wrong_reply0_honest_suffix` (claim y_star[0] = 1 instead of 2)
    am_bad1 = copy.deepcopy(am)
    am_bad1["y_star"][0] = 1
    expect_reject("Argmax cheat_wrong_reply0_honest_suffix", lambda: verify_argmax_bundle(am_bad1))

    # Cheat 9: Argmax `cheat_reply511_padded_vocab` (claim y_star[1] = 13 >= vocab_size on all-negative row)
    am_bad2 = copy.deepcopy(am)
    am_bad2["y_star"][1] = 13
    expect_reject("Argmax cheat_reply511_padded_vocab", lambda: verify_argmax_bundle(am_bad2))

    # Cheat 10: Argmax higher-index tie (claim y_star[0] = 7 instead of lowest-index 2)
    am_bad3 = copy.deepcopy(am)
    am_bad3["y_star"][0] = 7
    expect_reject("Argmax higher-index tie cheat", lambda: verify_argmax_bundle(am_bad3))

    # Cheat 11: Argmax lookup sumcheck claimed_win tamper
    am_bad4 = copy.deepcopy(am)
    am_bad4["claimed_win"][0] = (am_bad4["claimed_win"][0] + 1) % P
    expect_reject("Argmax claimed_win tamper", lambda: verify_argmax_bundle(am_bad4))

    # Cheat 12 (E16): swap CausalSoftmax active_len = 4 -> 3 with identical binding/proof/witnesses!
    sm_swap = copy.deepcopy(sm)
    sm_swap["spec"]["cell_circuit"]["pub_cols"][ic_pub_idx]["active_len"] = 3
    require(dd_spec_digest(sm_swap["spec"]) != dd_spec_digest(sm["spec"]), "E16 active_len did not change dd_spec_digest!")
    expect_reject("CausalSoftmax E16 active_len swap", lambda: verify_dual_domain_against_witnesses(
        sm_swap["spec"], sm_swap["row_cols"], None, sm_swap["cell_cols"],
        sm_swap["proof"], sm_swap["aux"], sm_swap["binding"].encode("utf-8"), Blake3Transcript(sm_swap["tag"].encode("utf-8")),
    ))

    # Cheat 13 (CRITICAL regression): drop LayerNorm col_aux = None -> MUST reject!
    ln_drop = copy.deepcopy(ln)
    ln_drop["aux"]["col_aux"] = None
    expect_reject("LayerNorm dropped col_aux", lambda: verify_dual_domain_against_witnesses(
        ln_drop["spec"], ln_drop["row_cols"], ln_drop["col_cols"], ln_drop["cell_cols"],
        ln_drop["proof"], ln_drop["aux"], ln_drop["binding"].encode("utf-8"), Blake3Transcript(ln_drop["tag"].encode("utf-8")),
    ), "missing col_cols, col_proof, or col_aux")

    # Cheat 14 (honest-commitment + mutation switch!): `round_rne` RNE tie guard `ehi * req * rgt`
    # on idx 1 (val=257, exp2=-1, 128.5 tie-to-even -> 128): force rem_gt_half=1, round_up=1, q=129,
    # out=0x4301 (129.0)! Full circuit rejects at final_claim; dropping ONLY ehi*req*rgt ACCEPTS!
    tie_cols = copy.deepcopy(rr["bundle"]["cols"])
    tie_cols[wc["rem_gt_half"]][1] = 1
    tie_cols[wc["round_up"]][1] = 1
    tie_cols[wc["q"]][1] = 129
    tie_cols[wc["frac_out"]][1] = 1
    tie_cols[wc["frac_out_limb0"]][1] = 1
    tie_cols[wc["out_frac"]][1] = 1
    tie_cols[wc["out_sig"]][1] = 129
    tie_cols[rr["out_col"]][1] = 0x4301
    # Also update frac_out_bits top_shift (width 7 -> shift_add = 128, top_shift = 1 + 128 = 129)
    # Locate the unique top_shift column linked to frac_out_limb0 by scanning constraints!
    for c in rr_cons:
        if len(c) == 3:
            fps = [idx for m in c for k, idx in m["v"] if k == "fp"]
            if wc["frac_out_limb0"] in fps and len(fps) == 2:
                other = fps[0] if fps[1] == wc["frac_out_limb0"] else fps[1]
                if other != wc["frac_out"]:
                    tie_cols[other][1] = 129
    rr_tie_fp = py_forge_zerocheck(
        rr_spec["low_vars"], rr_spec["high_vars"], rr_spec["col_scopes"], [],
        rr_spec["pub_cols"], rr_cons, tie_cols, [], b"rr-tie-on",
        Blake3Transcript(b"py-rr-tie-on"),
    )
    expect_reject(
        "round_rne tie rem_gt_half=1 forge (ehi*req*rgt ON)",
        lambda: verify_zerocheck(
            rr_spec["low_vars"], rr_spec["high_vars"], rr_spec["col_scopes"], [],
            rr_spec["pub_cols"], rr_cons, [mle_digest(c) for c in tie_cols], [],
            rr_tie_fp, b"rr-tie-on", Blake3Transcript(b"py-rr-tie-on"),
        ),
        "ZeroCheck final_claim mismatch",
    )
    tie_guard_want = [(FP3_ONE, tuple(sorted([("fp", wc["en_hi"]), ("fp", wc["rem_eq_half"]), ("fp", wc["rem_gt_half"])])))]
    rr_cons_no_tie = [
        c for c in rr_cons
        if sorted((parse_fp3(m["c"]), tuple(sorted((k, idx) for k, idx in m["v"]))) for m in c) != tie_guard_want
    ]
    require(len(rr_cons_no_tie) == len(rr_cons) - 1, "failed to isolate ehi*req*rgt constraint")
    rr_tie_off = py_forge_zerocheck(
        rr_spec["low_vars"], rr_spec["high_vars"], rr_spec["col_scopes"], [],
        rr_spec["pub_cols"], rr_cons_no_tie, tie_cols, [], b"rr-tie-off",
        Blake3Transcript(b"py-rr-tie-off"),
    )
    verify_zerocheck(
        rr_spec["low_vars"], rr_spec["high_vars"], rr_spec["col_scopes"], [],
        rr_spec["pub_cols"], rr_cons_no_tie, [mle_digest(c) for c in tie_cols], [],
        rr_tie_off, b"rr-tie-off", Blake3Transcript(b"py-rr-tie-off"),
    )

    # Cheat 15 (Oracle truncation defense): truncated LogUp h_q_half = [] with m = 0 & out-of-range
    # queries (256, P - 1) MUST be rejected!
    trunc_tbl = {"name": "byte_u8", "table_vars": 8, "width": 1, "cols": EXPECTED_TABLES["byte_u8"]}
    trunc_q = [[[256, P - 1, 0, 1]]]
    trunc_p, trunc_w = py_forge_logup(
        2, 0, trunc_tbl, [None], trunc_q, [0] * 256, b"trunc", Blake3Transcript(b"py-trunc-lu"),
    )
    trunc_p["h_q_half"] = []
    expect_reject(
        "Oracle LogUp truncated h_q_half bypass",
        lambda: verify_logup_against_oracles(
            2, 0, trunc_tbl, [None], trunc_q, trunc_p, trunc_w, b"trunc", Blake3Transcript(b"py-trunc-lu"),
        ),
        "LogUp h_q_half length mismatch",
    )

    # Cheat 16 (Oracle truncation defense): truncated RowSum rs_rhs[1] = [] (dropping both q and r
    # from the 2-term `RowSum(m) == 5*q + r` identity!) MUST be rejected!
    ln_trunc = copy.deepcopy(ln)
    require(len(ln_trunc["proof"]["rs_rhs"][1]) == 2, "expected 2-term RowSum(m) == 5*q + r at idx 1")
    ln_trunc["proof"]["rs_rhs"][1] = []
    expect_reject(
        "Oracle LayerNorm truncated rs_rhs",
        lambda: verify_dual_domain_against_witnesses(
            ln_trunc["spec"], ln_trunc["row_cols"], ln_trunc["col_cols"], ln_trunc["cell_cols"],
            ln_trunc["proof"], ln_trunc["aux"], ln_trunc["binding"].encode("utf-8"), Blake3Transcript(ln_trunc["tag"].encode("utf-8")),
        ),
        "RowSum rhs_evals length mismatch",
    )

    print("[m3-oracle] All 16 adversarial cheating-prover, truncation & mutation-switch tests PASSED!")
    print("[m3-oracle] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
