#!/usr/bin/env python3
"""Independent pure-Python M2 oracle for field-iop (Goldilocks Fp, cubic Fp3, BLAKE3
Fiat-Shamir transcript, multilinear extensions, general sumcheck, Thaler MatMul,
12-head batched MatMul, and 6-round + full 16-round GPT-2 sparse wte lookup).

Re-implements every primitive from scratch using completely independent algorithms
(schoolbook Fp3 multiplication, Frobenius norm inversion, direct/factored MLE evaluation,
and pure-Python BLAKE3 XOF verified against official test vectors), always rebuilds
`prover-cli` to avoid stale binaries, cross-checks every proof and challenge emitted by
`prover-cli m2-oracle-dump`, and verifies rejection of both single-entry and adaptive
Cramer 4-cell forgery mutations.
"""

from __future__ import annotations

import copy
import json
import pathlib
import struct
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
P = (1 << 64) - (1 << 32) + 1
MAX_SUMCHECK_DEGREE = 16


def require(cond: bool, msg: str) -> None:
    """Unconditional check that cannot be stripped under `python3 -O`."""
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# 1. Pure-Python BLAKE3 (standard mode + XOF), verified on official vectors
# ---------------------------------------------------------------------------

_B3_IV = [
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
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


def _b3_compress(
    cv: list[int], block_words: list[int], counter: int, block_len: int, flags: int
) -> list[int]:
    s = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        _B3_IV[0],
        _B3_IV[1],
        _B3_IV[2],
        _B3_IV[3],
        counter & 0xFFFFFFFF,
        (counter >> 32) & 0xFFFFFFFF,
        block_len,
        flags,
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


def _b3_root_params(data: bytes) -> tuple[list[int], list[int], int, int]:
    """Returns (input_cv, block_words, block_len, flags) for the root output node."""
    stack: list[list[int]] = []
    chunk_counter = 0
    pos = 0
    total = len(data)

    def make_parent_node(
        left_cv: list[int], right_cv: list[int]
    ) -> tuple[list[int], list[int], int, int]:
        return (list(_B3_IV), left_cv + right_cv, 64, _PARENT)

    while True:
        chunk = data[pos : pos + 1024]
        pos += len(chunk)
        is_last = pos >= total

        cv = list(_B3_IV)
        if len(chunk) == 0:
            block = b""
            flags = _CHUNK_START | _CHUNK_END
            block_len = 0
            words = _words_from_bytes(block)
        else:
            offset = 0
            block_idx = 0
            while len(chunk) - offset > 64:
                block = chunk[offset : offset + 64]
                fl = _CHUNK_START if block_idx == 0 else 0
                cv = _b3_compress(cv, _words_from_bytes(block), chunk_counter, 64, fl)[:8]
                offset += 64
                block_idx += 1
            block = chunk[offset:]
            fl = (_CHUNK_START if block_idx == 0 else 0) | _CHUNK_END
            block_len = len(block)
            words = _words_from_bytes(block)
            flags = fl

        if is_last and not stack:
            return (cv, words, block_len, flags)

        new_cv = _b3_compress(cv, words, chunk_counter, block_len, flags)[:8]
        chunk_counter += 1

        if is_last:
            while len(stack) > 1:
                left = stack.pop()
                p_cv, p_w, p_len, p_fl = make_parent_node(left, new_cv)
                new_cv = _b3_compress(p_cv, p_w, 0, p_len, p_fl)[:8]
            left = stack.pop()
            return make_parent_node(left, new_cv)

        total_chunks = chunk_counter
        while (total_chunks & 1) == 0:
            left = stack.pop()
            p_cv, p_w, p_len, p_fl = make_parent_node(left, new_cv)
            new_cv = _b3_compress(p_cv, p_w, 0, p_len, p_fl)[:8]
            total_chunks >>= 1
        stack.append(new_cv)


def blake3_xof(data: bytes, out_len: int) -> bytes:
    cv, words, block_len, flags = _b3_root_params(data)
    out = bytearray()
    counter = 0
    while len(out) < out_len:
        state = _b3_compress(cv, words, counter, block_len, flags | _ROOT)
        out.extend(struct.pack("<16I", *state))
        counter += 1
    return bytes(out[:out_len])


def check_blake3_official_vectors() -> None:
    require(
        blake3_xof(b"", 32).hex()
        == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        "BLAKE3 empty vector mismatch",
    )
    require(
        blake3_xof(b"abc", 32).hex()
        == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
        "BLAKE3 abc vector mismatch",
    )
    require(
        blake3_xof(bytes(i % 251 for i in range(1024)), 32).hex()
        == "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        "BLAKE3 1024-byte vector mismatch",
    )
    require(
        blake3_xof(bytes(i % 251 for i in range(2048)), 32).hex()
        == "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        "BLAKE3 2048-byte vector mismatch",
    )
    require(
        blake3_xof(bytes(i % 251 for i in range(4096)), 32).hex()
        == "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969",
        "BLAKE3 4096-byte vector mismatch",
    )
    x96 = blake3_xof(b"abc", 96)
    require(
        x96[:32].hex() == "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        and len(x96) == 96,
        "BLAKE3 XOF prefix mismatch",
    )


# ---------------------------------------------------------------------------
# 2. Independent Goldilocks Fp and cubic Fp3 = Fp[u] / (u^3 - u - 1)
# ---------------------------------------------------------------------------

Fp3 = tuple[int, int, int]
FP3_ZERO: Fp3 = (0, 0, 0)
FP3_ONE: Fp3 = (1, 0, 0)


def fp_check(c: int) -> int:
    if not isinstance(c, int) or isinstance(c, bool) or not (0 <= c < P):
        raise ValueError(f"non-canonical Goldilocks Fp: {c}")
    return c


def fp3_check(x: list[int] | Fp3) -> Fp3:
    if len(x) != 3:
        raise ValueError(f"expected 3 limbs for Fp3, got {len(x)}")
    return (fp_check(x[0]), fp_check(x[1]), fp_check(x[2]))


def fp3_add(a: Fp3, b: Fp3) -> Fp3:
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def fp3_sub(a: Fp3, b: Fp3) -> Fp3:
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def fp3_mul_schoolbook(a: Fp3, b: Fp3) -> Fp3:
    """Schoolbook polynomial multiplication modulo u^3 - u - 1 (independent of Karatsuba)."""
    p0 = a[0] * b[0]
    p1 = a[0] * b[1] + a[1] * b[0]
    p2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0]
    p3 = a[1] * b[2] + a[2] * b[1]
    p4 = a[2] * b[2]
    return ((p0 + p3) % P, (p1 + p3 + p4) % P, (p2 + p4) % P)


def fp3_pow(a: Fp3, exp: int) -> Fp3:
    res = FP3_ONE
    base = a
    while exp > 0:
        if exp & 1:
            res = fp3_mul_schoolbook(res, base)
        base = fp3_mul_schoolbook(base, base)
        exp >>= 1
    return res


def fp3_inv_frobenius(a: Fp3) -> Fp3:
    """Independent inversion using Frobenius conjugates: a^-1 = (a^p * a^(p^2)) / N(a)."""
    assert a != FP3_ZERO
    ap = fp3_pow(a, P)
    ap2 = fp3_pow(ap, P)
    conj = fp3_mul_schoolbook(ap, ap2)
    norm = fp3_mul_schoolbook(a, conj)
    assert norm[1] == 0 and norm[2] == 0 and norm[0] != 0
    inv_norm = pow(norm[0], -1, P)
    return ((conj[0] * inv_norm) % P, (conj[1] * inv_norm) % P, (conj[2] * inv_norm) % P)


def kernel4(w: list[Fp3]) -> list[int]:
    """Cramer 4-cell adaptive kernel over Fp: sum_n d[n] * w[n] == 0 in Fp3."""
    def det(a: Fp3, b: Fp3, c: Fp3) -> int:
        return (
            a[0] * (b[1] * c[2] - c[1] * b[2])
            - b[0] * (a[1] * c[2] - c[1] * a[2])
            + c[0] * (a[1] * b[2] - b[1] * a[2])
        ) % P

    return [
        det(w[3], w[1], w[2]),
        det(w[0], w[3], w[2]),
        det(w[0], w[1], w[3]),
        (-det(w[0], w[1], w[2])) % P,
    ]


# ---------------------------------------------------------------------------
# 3. Independent Blake3Transcript & Canonical Oracle Digests
# ---------------------------------------------------------------------------

class PyTranscript:
    def __init__(self, tag: bytes) -> None:
        self.buf = bytearray()
        self.buf.extend(b"gpt2-zk-transcript-v1")
        self.buf.extend(struct.pack("<Q", len(tag)))
        self.buf.extend(tag)

    def absorb_bytes(self, label: bytes, data: bytes) -> None:
        self.buf.append(0x01)
        self.buf.extend(struct.pack("<Q", len(label)))
        self.buf.extend(label)
        self.buf.extend(struct.pack("<Q", len(data)))
        self.buf.extend(data)

    def absorb_u64(self, label: bytes, val: int) -> None:
        self.absorb_bytes(label, struct.pack("<Q", val))

    def absorb_fp3(self, label: bytes, x: Fp3) -> None:
        self.absorb_bytes(label, struct.pack("<3Q", x[0], x[1], x[2]))

    def squeeze_fp3(self, label: bytes) -> Fp3:
        self.buf.append(0x02)
        self.buf.extend(struct.pack("<Q", len(label)))
        self.buf.extend(label)

        coords: list[int] = []
        stream_len = 64
        xof = blake3_xof(bytes(self.buf), stream_len)
        offset = 0
        while len(coords) < 3:
            if offset + 8 > len(xof):
                stream_len += 64
                xof = blake3_xof(bytes(self.buf), stream_len)
            v = struct.unpack_from("<Q", xof, offset)[0]
            offset += 8
            if v < P:
                coords.append(v)
        out = (coords[0], coords[1], coords[2])
        self.buf.append(0x03)
        self.buf.extend(struct.pack("<3Q", out[0], out[1], out[2]))
        return out


def mle_fp_digest(num_vars: int, evals: list[int], active_len: int | None = None) -> bytes:
    expected_len = 1 << num_vars
    if len(evals) != expected_len:
        raise ValueError(f"MleFp len mismatch: {len(evals)} != {expected_len}")
    for idx, v in enumerate(evals):
        fp_check(v)
        if active_len is not None and idx >= active_len and v != 0:
            raise ValueError(f"non-zero padding in MleFp at index {idx}")
    payload = bytearray(b"gpt2-zk-mle-fp-v1")
    payload.extend(struct.pack("<Q", num_vars))
    payload.extend(struct.pack(f"<{len(evals)}Q", *evals))
    return blake3_xof(bytes(payload), 32)


def matrix_fp_digest(
    real_rows: int, real_cols: int, row_vars: int, col_vars: int, evals: list[int]
) -> bytes:
    padded_rows = 1 << row_vars
    padded_cols = 1 << col_vars
    if real_rows <= 0 or real_cols <= 0 or real_rows > padded_rows or real_cols > padded_cols:
        raise ValueError("MatrixFp real dimensions invalid")
    if len(evals) != padded_rows * padded_cols:
        raise ValueError(f"MatrixFp len mismatch: {len(evals)} != {padded_rows * padded_cols}")
    for i in range(padded_rows):
        base = i * padded_cols
        for j in range(padded_cols):
            v = fp_check(evals[base + j])
            if (i >= real_rows or j >= real_cols) and v != 0:
                raise ValueError(f"non-zero padding in MatrixFp at ({i}, {j})")
    payload = bytearray(b"gpt2-zk-matrix-fp-v1")
    payload.extend(struct.pack("<4Q", real_rows, real_cols, row_vars, col_vars))
    payload.extend(struct.pack(f"<{len(evals)}Q", *evals))
    return blake3_xof(bytes(payload), 32)


# ---------------------------------------------------------------------------
# 4. MLE evaluation and independent sumcheck / IOP verifiers
# ---------------------------------------------------------------------------

def eq_eval_index(r: list[Fp3], idx: int) -> Fp3:
    acc = FP3_ONE
    for k, rk in enumerate(r):
        if (idx >> k) & 1:
            acc = fp3_mul_schoolbook(acc, rk)
        else:
            acc = fp3_mul_schoolbook(acc, fp3_sub(FP3_ONE, rk))
    return acc


def eq_table(r: list[Fp3]) -> list[Fp3]:
    tbl = [FP3_ONE]
    for rk in r:
        om = fp3_sub(FP3_ONE, rk)
        nxt = [FP3_ZERO] * (len(tbl) * 2)
        for i, v in enumerate(tbl):
            nxt[i] = fp3_mul_schoolbook(v, om)
            nxt[i + len(tbl)] = fp3_mul_schoolbook(v, rk)
        tbl = nxt
    return tbl


def mle_eval_fp(evals: list[int], point: list[Fp3]) -> Fp3:
    assert len(evals) == (1 << len(point))
    eq = eq_table(point)
    a0 = a1 = a2 = 0
    for v, w in zip(evals, eq):
        if v != 0:
            a0 = (a0 + w[0] * v) % P
            a1 = (a1 + w[1] * v) % P
            a2 = (a2 + w[2] * v) % P
    return (a0, a1, a2)


def mle_eval_fp3(evals: list[Fp3], point: list[Fp3]) -> Fp3:
    assert len(evals) == (1 << len(point))
    acc = FP3_ZERO
    for idx, v in enumerate(evals):
        acc = fp3_add(acc, fp3_mul_schoolbook(v, eq_eval_index(point, idx)))
    return acc


def eval_matrix_fp(evals: list[int], r_row: list[Fp3], r_col: list[Fp3]) -> Fp3:
    eq_r = eq_table(r_row)
    eq_c = eq_table(r_col)
    n_cols = len(eq_c)
    total = FP3_ZERO
    for i, wr in enumerate(eq_r):
        base = i * n_cols
        r0 = r1 = r2 = 0
        for j, wc in enumerate(eq_c):
            v = evals[base + j]
            if v != 0:
                r0 = (r0 + wc[0] * v) % P
                r1 = (r1 + wc[1] * v) % P
                r2 = (r2 + wc[2] * v) % P
        if r0 or r1 or r2:
            total = fp3_add(total, fp3_mul_schoolbook(wr, (r0, r1, r2)))
    return total


def eval_poly(coeffs: list[Fp3], x: Fp3) -> Fp3:
    acc = FP3_ZERO
    for c in reversed(coeffs):
        acc = fp3_add(fp3_mul_schoolbook(acc, x), c)
    return acc


def verify_sumcheck(
    claimed_sum: Fp3,
    num_vars: int,
    max_degree: int,
    round_polys: list[list[Fp3]],
    tr: PyTranscript,
) -> tuple[list[Fp3], Fp3]:
    if max_degree < 0 or max_degree > MAX_SUMCHECK_DEGREE or (num_vars > 0 and max_degree == 0):
        raise ValueError(f"invalid sumcheck degree {max_degree} for num_vars={num_vars}")
    if len(round_polys) != num_vars:
        raise ValueError(f"round count mismatch: {len(round_polys)} != {num_vars}")
    tr.absorb_u64(b"sc_num_vars", num_vars)
    tr.absorb_u64(b"sc_max_deg", max_degree)
    tr.absorb_fp3(b"sc_claim", claimed_sum)

    cur = claimed_sum
    challenges: list[Fp3] = []
    for rnd, poly in enumerate(round_polys):
        if len(poly) != max_degree + 1:
            raise ValueError(f"round {rnd} degree mismatch")
        s01 = fp3_add(eval_poly(poly, FP3_ZERO), eval_poly(poly, FP3_ONE))
        if s01 != cur:
            raise ValueError(f"round {rnd} sumcheck g(0)+g(1) != claim")
        tr.absorb_u64(b"sc_poly_len", len(poly))
        for c in poly:
            tr.absorb_fp3(b"sc_c", c)
        r = tr.squeeze_fp3(b"sc_r")
        cur = eval_poly(poly, r)
        challenges.append(r)
    return challenges, cur


def absorb_matmul_spec(
    tr: PyTranscript, domain: bytes, spec: dict, batch: int, binding: bytes
) -> None:
    tr.absorb_bytes(b"mm_domain", domain)
    tr.absorb_u64(b"mm_batch", batch)
    tr.absorb_u64(b"mm_real_m", spec["real_m"])
    tr.absorb_u64(b"mm_real_k", spec["real_k"])
    tr.absorb_u64(b"mm_real_n", spec["real_n"])
    tr.absorb_u64(b"mm_row_vars", spec["row_vars"])
    tr.absorb_u64(b"mm_k_vars", spec["k_vars"])
    tr.absorb_u64(b"mm_col_vars", spec["col_vars"])
    tr.absorb_u64(b"mm_transposed", 1 if spec["right_transposed"] else 0)
    tr.absorb_bytes(b"mm_binding", binding)


def verify_matmul_case(
    case: dict, b_override: list[int] | None = None
) -> tuple[Fp3, list[Fp3], list[Fp3]]:
    spec = case["spec"]
    proof = case["proof"]
    b_evals = b_override if b_override is not None else case["b"]

    com_a = matrix_fp_digest(
        spec["real_m"], spec["real_k"], spec["row_vars"], spec["k_vars"], case["a"]
    )
    if spec["right_transposed"]:
        com_b = matrix_fp_digest(
            spec["real_n"], spec["real_k"], spec["col_vars"], spec["k_vars"], b_evals
        )
    else:
        com_b = matrix_fp_digest(
            spec["real_k"], spec["real_n"], spec["k_vars"], spec["col_vars"], b_evals
        )
    com_c = matrix_fp_digest(
        spec["real_m"], spec["real_n"], spec["row_vars"], spec["col_vars"], case["c"]
    )

    tr = PyTranscript(case["tag"].encode())
    absorb_matmul_spec(tr, b"thaler-matmul-v1", spec, 1, case["binding"].encode())
    tr.absorb_bytes(b"mm_com_a", com_a)
    tr.absorb_bytes(b"mm_com_b", com_b)
    tr.absorb_bytes(b"mm_com_c", com_c)

    r_row = [tr.squeeze_fp3(b"mm_r_row") for _ in range(spec["row_vars"])]
    r_col = [tr.squeeze_fp3(b"mm_r_col") for _ in range(spec["col_vars"])]
    claimed_c = fp3_check(proof["claimed_c"])
    tr.absorb_fp3(b"mm_claimed_c", claimed_c)

    rpolys = [[fp3_check(c) for c in p] for p in proof["round_polys"]]
    r_k, final_claim = verify_sumcheck(claimed_c, spec["k_vars"], 2, rpolys, tr)
    eval_a = fp3_check(proof["eval_a"])
    eval_b = fp3_check(proof["eval_b"])
    if fp3_mul_schoolbook(eval_a, eval_b) != final_claim:
        raise ValueError("matmul final_claim != eval_a * eval_b")
    tr.absorb_fp3(b"mm_eval_a", eval_a)
    tr.absorb_fp3(b"mm_eval_b", eval_b)

    if eval_matrix_fp(case["c"], r_row, r_col) != claimed_c:
        raise ValueError("C~(r_row, r_col) mismatch")
    if eval_matrix_fp(case["a"], r_row, r_k) != eval_a:
        raise ValueError("A~(r_row, r_k) mismatch")
    exp_b = (
        eval_matrix_fp(b_evals, r_col, r_k)
        if spec["right_transposed"]
        else eval_matrix_fp(b_evals, r_k, r_col)
    )
    if exp_b != eval_b:
        raise ValueError("B~ eval mismatch")
    return tr.squeeze_fp3(b"oracle_post"), r_row, r_col


def verify_batched_case(case: dict) -> tuple[Fp3, list[Fp3], list[Fp3]]:
    spec = case["spec"]
    proof = case["proof"]
    h_count = len(case["as"])
    if (
        h_count == 0
        or len(case["bs"]) != h_count
        or len(case["cs"]) != h_count
        or len(proof["claimed_cs"]) != h_count
        or len(proof["eval_as"]) != h_count
        or len(proof["eval_bs"]) != h_count
    ):
        raise ValueError("batched matmul vector length mismatch")
    tr = PyTranscript(case["tag"].encode())
    absorb_matmul_spec(tr, b"thaler-batched-matmul-v1", spec, h_count, case["binding"].encode())
    for h in range(h_count):
        com_a = matrix_fp_digest(
            spec["real_m"], spec["real_k"], spec["row_vars"], spec["k_vars"], case["as"][h]
        )
        if spec["right_transposed"]:
            com_b = matrix_fp_digest(
                spec["real_n"], spec["real_k"], spec["col_vars"], spec["k_vars"], case["bs"][h]
            )
        else:
            com_b = matrix_fp_digest(
                spec["real_k"], spec["real_n"], spec["k_vars"], spec["col_vars"], case["bs"][h]
            )
        com_c = matrix_fp_digest(
            spec["real_m"], spec["real_n"], spec["row_vars"], spec["col_vars"], case["cs"][h]
        )
        tr.absorb_bytes(b"bmm_com_a", com_a)
        tr.absorb_bytes(b"bmm_com_b", com_b)
        tr.absorb_bytes(b"bmm_com_c", com_c)

    r_row = [tr.squeeze_fp3(b"bmm_r_row") for _ in range(spec["row_vars"])]
    r_col = [tr.squeeze_fp3(b"bmm_r_col") for _ in range(spec["col_vars"])]
    claimed_cs = [fp3_check(c) for c in proof["claimed_cs"]]
    for c in claimed_cs:
        tr.absorb_fp3(b"bmm_claimed_c", c)
    alpha = tr.squeeze_fp3(b"bmm_alpha")

    combined = FP3_ZERO
    w = FP3_ONE
    for c in claimed_cs:
        combined = fp3_add(combined, fp3_mul_schoolbook(w, c))
        w = fp3_mul_schoolbook(w, alpha)

    rpolys = [[fp3_check(c) for c in p] for p in proof["round_polys"]]
    r_k, final_claim = verify_sumcheck(combined, spec["k_vars"], 2, rpolys, tr)
    eval_as = [fp3_check(c) for c in proof["eval_as"]]
    eval_bs = [fp3_check(c) for c in proof["eval_bs"]]

    comb_fin = FP3_ZERO
    w = FP3_ONE
    for ea, eb in zip(eval_as, eval_bs):
        comb_fin = fp3_add(comb_fin, fp3_mul_schoolbook(w, fp3_mul_schoolbook(ea, eb)))
        w = fp3_mul_schoolbook(w, alpha)
    if comb_fin != final_claim:
        raise ValueError("batched final_claim mismatch")
    for ea, eb in zip(eval_as, eval_bs):
        tr.absorb_fp3(b"bmm_eval_a", ea)
        tr.absorb_fp3(b"bmm_eval_b", eb)

    for h in range(h_count):
        if eval_matrix_fp(case["cs"][h], r_row, r_col) != claimed_cs[h]:
            raise ValueError(f"head {h} C mismatch")
        if eval_matrix_fp(case["as"][h], r_row, r_k) != eval_as[h]:
            raise ValueError(f"head {h} A mismatch")
        exp_b = (
            eval_matrix_fp(case["bs"][h], r_col, r_k)
            if spec["right_transposed"]
            else eval_matrix_fp(case["bs"][h], r_k, r_col)
        )
        if exp_b != eval_bs[h]:
            raise ValueError(f"head {h} B mismatch")
    return tr.squeeze_fp3(b"oracle_post"), r_row, r_col


def verify_sparse_lookup_case(case: dict) -> tuple[Fp3, list[Fp3]]:
    spec = case["spec"]
    proof = case["proof"]
    seq_in = case["seq_in"]
    if len(seq_in) != spec["active_len"]:
        raise ValueError("seq_in len mismatch")
    for tok in seq_in:
        if tok < 0 or tok >= spec["vocab_size"]:
            raise ValueError(f"token {tok} out of range")

    com_w_emb = matrix_fp_digest(
        spec["vocab_size"], spec["d_real"], spec["v_vars"], spec["d_vars"], case["w_emb"]
    )
    com_nu_v = mle_fp_digest(spec["v_vars"], case["nu_v"], active_len=spec["vocab_size"])
    com_e_raw = matrix_fp_digest(
        spec["active_len"], spec["d_real"], spec["t_vars"], spec["d_vars"], case["e_raw"]
    )
    com_nu_tok = mle_fp_digest(spec["t_vars"], case["nu_tok"], active_len=spec["active_len"])

    tr = PyTranscript(case["tag"].encode())
    tr.absorb_bytes(b"lu_domain", b"sparse-wte-lookup-v1")
    tr.absorb_u64(b"lu_active_len", spec["active_len"])
    tr.absorb_u64(b"lu_t_vars", spec["t_vars"])
    tr.absorb_u64(b"lu_vocab", spec["vocab_size"])
    tr.absorb_u64(b"lu_v_vars", spec["v_vars"])
    tr.absorb_u64(b"lu_d_real", spec["d_real"])
    tr.absorb_u64(b"lu_d_vars", spec["d_vars"])
    tr.absorb_bytes(b"lu_binding", case["binding"].encode())
    tr.absorb_bytes(b"lu_com_w_emb", com_w_emb)
    tr.absorb_bytes(b"lu_com_nu_v", com_nu_v)
    tr.absorb_bytes(b"lu_com_e_raw", com_e_raw)
    tr.absorb_bytes(b"lu_com_nu_tok", com_nu_tok)
    tr.absorb_bytes(b"lu_seq_in", b"".join(struct.pack("<I", tok) for tok in seq_in))

    r_t = [tr.squeeze_fp3(b"lu_r_t") for _ in range(spec["t_vars"])]
    r_j = [tr.squeeze_fp3(b"lu_r_j") for _ in range(spec["d_vars"])]
    claimed_e = fp3_check(proof["claimed_e"])
    claimed_nu = fp3_check(proof["claimed_nu"])
    tr.absorb_fp3(b"lu_claimed_e", claimed_e)
    tr.absorb_fp3(b"lu_claimed_nu", claimed_nu)

    beta = tr.squeeze_fp3(b"lu_beta")
    combined = fp3_add(claimed_e, fp3_mul_schoolbook(beta, claimed_nu))

    rpolys = [[fp3_check(c) for c in p] for p in proof["round_polys"]]
    r_v, final_claim = verify_sumcheck(combined, spec["v_vars"], 2, rpolys, tr)
    eval_w_emb = fp3_check(proof["eval_w_emb"])
    eval_nu_v = fp3_check(proof["eval_nu_v"])

    eq_t = eq_table(r_t)
    s_eval = FP3_ZERO
    for t, tok in enumerate(seq_in):
        s_eval = fp3_add(s_eval, fp3_mul_schoolbook(eq_t[t], eq_eval_index(r_v, tok)))
    rhs = fp3_mul_schoolbook(s_eval, fp3_add(eval_w_emb, fp3_mul_schoolbook(beta, eval_nu_v)))
    if rhs != final_claim:
        raise ValueError("sparse lookup final_claim mismatch")
    tr.absorb_fp3(b"lu_eval_w_emb", eval_w_emb)
    tr.absorb_fp3(b"lu_eval_nu_v", eval_nu_v)

    if eval_matrix_fp(case["e_raw"], r_t, r_j) != claimed_e:
        raise ValueError("E_raw oracle mismatch")
    if mle_eval_fp(case["nu_tok"], r_t) != claimed_nu:
        raise ValueError("nu_tok oracle mismatch")
    if eval_matrix_fp(case["w_emb"], r_v, r_j) != eval_w_emb:
        raise ValueError("W_emb oracle mismatch")
    if mle_eval_fp(case["nu_v"], r_v) != eval_nu_v:
        raise ValueError("nu_v oracle mismatch")
    return tr.squeeze_fp3(b"oracle_post"), r_t


def assert_rejects(label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"cheating mutation unexpectedly PASSED: {label}")


def main() -> int:
    check_blake3_official_vectors()
    print("[oracle] Pure-Python BLAKE3 official vectors: PASS")

    # Always rebuild prover-cli so the oracle never verifies a stale release binary.
    subprocess.run(
        ["cargo", "build", "--offline", "--release", "-p", "prover-cli"],
        cwd=REPO_ROOT,
        check=True,
    )
    bin_path = REPO_ROOT / "target" / "release" / "prover-cli"
    proc = subprocess.run(
        [str(bin_path), "m2-oracle-dump"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    require(data["modulus"] == P, "modulus mismatch")

    # 1) Independent Fp3 arithmetic & Frobenius verification.
    fv = data["field_vec"]
    a = fp3_check(fv["a"])
    b = fp3_check(fv["b"])
    require(fp3_add(a, b) == fp3_check(fv["sum"]), "Fp3 add mismatch")
    require(fp3_sub(a, b) == fp3_check(fv["diff"]), "Fp3 sub mismatch")
    require(fp3_mul_schoolbook(a, b) == fp3_check(fv["prod"]), "Fp3 mul mismatch")
    require(fp3_inv_frobenius(a) == fp3_check(fv["inv_a"]), "Fp3 inv mismatch")
    require(fp3_pow((0, 1, 0), P) == fp3_check(fv["u_p"]), "Fp3 Frobenius u^p mismatch")
    print("[oracle] Fp / Fp3 schoolbook mul, Frobenius inv, and u^p: PASS")

    # 2) Independent degree-3 general sumcheck verification.
    # Low-level sumcheck owns ONLY header + round polys; post_challenge is squeezed immediately
    # after the last round without absorbing local prover final_evals.
    gs = data["general_sc"]
    require(gs["num_vars"] == 4 and gs["max_degree"] == 3, "unexpected general_sc shape")
    tr = PyTranscript(gs["tag"].encode())
    rpolys = [[fp3_check(c) for c in p] for p in gs["round_polys"]]
    ch, fin = verify_sumcheck(
        fp3_check(gs["claimed_sum"]), gs["num_vars"], gs["max_degree"], rpolys, tr
    )
    require(ch == [fp3_check(c) for c in gs["challenges"]], "sumcheck challenges mismatch")
    f_ev = mle_eval_fp3([fp3_check(x) for x in gs["f"]], ch)
    g_ev = mle_eval_fp3([fp3_check(x) for x in gs["g"]], ch)
    h_ev = mle_eval_fp3([fp3_check(x) for x in gs["h"]], ch)
    require([f_ev, g_ev, h_ev] == [fp3_check(x) for x in gs["final_evals"]], "final_evals mismatch")
    expected_fin = fp3_add(
        fp3_mul_schoolbook(fp3_mul_schoolbook(f_ev, g_ev), h_ev),
        fp3_mul_schoolbook(fp3_mul_schoolbook(f_ev, f_ev), f_ev),
    )
    require(fin == expected_fin, "general sumcheck final_claim mismatch")
    require(tr.squeeze_fp3(b"oracle_post") == fp3_check(gs["post_challenge"]), "general post_challenge mismatch")
    print("[oracle] General degree-3 sumcheck + transcript ownership contract: PASS")

    # 3) Standard and transposed Thaler MatMul (with recomputed oracle commitments).
    mm_post, mm_r_row, mm_r_col = verify_matmul_case(data["matmul_std"])
    require(mm_post == fp3_check(data["matmul_std"]["post_challenge"]), "matmul_std post mismatch")
    mmt_post, _, _ = verify_matmul_case(data["matmul_trans"])
    require(mmt_post == fp3_check(data["matmul_trans"]["post_challenge"]), "matmul_trans post mismatch")
    print("[oracle] Thaler MatMul (standard & transposed) bit-exact parity: PASS")

    # 4) 12-head batched Q*K^T and P*V.
    qkt_post, qkt_r_row, qkt_r_col = verify_batched_case(data["batched_qkt"])
    require(qkt_post == fp3_check(data["batched_qkt"]["post_challenge"]), "batched_qkt post mismatch")
    pv_post, _, _ = verify_batched_case(data["batched_pv"])
    require(pv_post == fp3_check(data["batched_pv"]["post_challenge"]), "batched_pv post mismatch")
    print("[oracle] 12-head batched MatMul (Q*K^T & P*V) bit-exact parity: PASS")

    # 5) Small sparse wte lookup (E01) + tied lm_head (E14) sharing W_emb.
    lu_post, lu_r_t = verify_sparse_lookup_case(data["sparse_lookup"])
    require(lu_post == fp3_check(data["sparse_lookup"]["post_challenge"]), "sparse_lookup post mismatch")
    lm_post, _, _ = verify_matmul_case(
        data["tied_lm_head"], b_override=data["sparse_lookup"]["w_emb"]
    )
    require(lm_post == fp3_check(data["tied_lm_head"]["post_challenge"]), "tied_lm_head post mismatch")
    print("[oracle] Small sparse wte lookup (E01) + tied lm_head (E14) bit-exact parity: PASS")

    # 6) Full 16-round GPT-2 vocab & context sparse wte lookup (V=50257->65536, T_active=1023->1024).
    lu16 = data["sparse_lookup_16r"]
    require(lu16["spec"]["vocab_size"] == 50_257, "16r vocab_size mismatch")
    require(lu16["spec"]["v_vars"] == 16, "16r v_vars mismatch")
    require(lu16["spec"]["active_len"] == 1023, "16r active_len mismatch")
    require(len(lu16["proof"]["round_polys"]) == 16, "16r round count mismatch")
    lu16_post, _ = verify_sparse_lookup_case(lu16)
    require(lu16_post == fp3_check(lu16["post_challenge"]), "16r post mismatch")
    print("[oracle] Full 16-round GPT-2 vocab (V=50257, T=1023) sparse lookup parity: PASS")

    # 7) Negative adversarial mutations (degree bounds, single-entry, non-canonical Fp, adaptive Cramer swaps).
    assert_rejects(
        "invalid sumcheck degree 0 for num_vars=1",
        lambda: verify_sumcheck((2, 0, 0), 1, 0, [[(1, 0, 0)]], PyTranscript(b"bad-deg0")),
    )
    assert_rejects(
        "invalid sumcheck degree 17 > MAX_SUMCHECK_DEGREE",
        lambda: verify_sumcheck(
            (2, 0, 0),
            1,
            17,
            [[(1, 0, 0)] + [(0, 0, 0)] * 17],
            PyTranscript(b"bad-deg17"),
        ),
    )

    bad_mm = copy.deepcopy(data["matmul_std"])
    bad_mm["proof"]["round_polys"][1][0][0] = (bad_mm["proof"]["round_polys"][1][0][0] + 1) % P
    assert_rejects("tamper matmul round poly", lambda: verify_matmul_case(bad_mm))

    bad_mm_c = copy.deepcopy(data["matmul_std"])
    bad_mm_c["c"][3] = (bad_mm_c["c"][3] + 1) % P
    assert_rejects("tamper matmul C entry", lambda: verify_matmul_case(bad_mm_c))

    # Adaptive Cramer 4-cell swap on MatMul C preserving C~(r_row, r_col)!
    swap_mm = copy.deepcopy(data["matmul_std"])
    cols_pad = 1 << swap_mm["spec"]["col_vars"]
    cells = [(0, 0), (0, 1), (1, 0), (2, 3)]
    w_mm = [
        fp3_mul_schoolbook(eq_eval_index(mm_r_row, i), eq_eval_index(mm_r_col, j))
        for i, j in cells
    ]
    d_mm = kernel4(w_mm)
    require(any(x != 0 for x in d_mm), "kernel4 returned zero vector")
    for (i, j), delta in zip(cells, d_mm):
        swap_mm["c"][i * cols_pad + j] = (swap_mm["c"][i * cols_pad + j] + delta) % P
    require(
        eval_matrix_fp(swap_mm["c"], mm_r_row, mm_r_col) == fp3_check(swap_mm["proof"]["claimed_c"]),
        "Cramer MatMul swap failed to preserve C~",
    )
    assert_rejects("adaptive Cramer 4-cell MatMul C swap", lambda: verify_matmul_case(swap_mm))

    bad_mm_bind = copy.deepcopy(data["matmul_std"])
    bad_mm_bind["binding"] = "vk-wrong"
    assert_rejects("tamper matmul binding", lambda: verify_matmul_case(bad_mm_bind))

    # Adaptive Cramer 4-cell swap on head 9 of batched Q*K^T!
    swap_bmm = copy.deepcopy(data["batched_qkt"])
    bcols_pad = 1 << swap_bmm["spec"]["col_vars"]
    w_bmm = [
        fp3_mul_schoolbook(eq_eval_index(qkt_r_row, i), eq_eval_index(qkt_r_col, j))
        for i, j in cells
    ]
    d_bmm = kernel4(w_bmm)
    for (i, j), delta in zip(cells, d_bmm):
        swap_bmm["cs"][9][i * bcols_pad + j] = (swap_bmm["cs"][9][i * bcols_pad + j] + delta) % P
    require(
        eval_matrix_fp(swap_bmm["cs"][9], qkt_r_row, qkt_r_col)
        == fp3_check(swap_bmm["proof"]["claimed_cs"][9]),
        "Cramer batched swap failed to preserve C_9~",
    )
    assert_rejects("adaptive Cramer 4-cell batched head swap", lambda: verify_batched_case(swap_bmm))

    bad_lu_tok = copy.deepcopy(data["sparse_lookup"])
    bad_lu_tok["seq_in"][2] = bad_lu_tok["spec"]["vocab_size"]
    assert_rejects("out-of-range token id", lambda: verify_sparse_lookup_case(bad_lu_tok))

    bad_lu_e = copy.deepcopy(data["sparse_lookup"])
    bad_lu_e["e_raw"][7 * 16] = 1
    assert_rejects("non-zero padded time slot in e_raw", lambda: verify_sparse_lookup_case(bad_lu_e))

    # Adaptive Cramer 4-cell swap on nu_tok over ACTIVE slots 0..4 (preserving zero padding)!
    swap_lu_act = copy.deepcopy(data["sparse_lookup"])
    active_slots = [0, 1, 2, 3]
    d_lu_act = kernel4([eq_eval_index(lu_r_t, t) for t in active_slots])
    for t, delta in zip(active_slots, d_lu_act):
        swap_lu_act["nu_tok"][t] = (swap_lu_act["nu_tok"][t] + delta) % P
    require(swap_lu_act["nu_tok"][7] == 0, "active swap altered padding")
    require(
        mle_eval_fp(swap_lu_act["nu_tok"], lu_r_t) == fp3_check(swap_lu_act["proof"]["claimed_nu"]),
        "Cramer active nu_tok swap failed to preserve nu_tok~",
    )
    assert_rejects(
        "adaptive Cramer 4-cell active nu_tok swap", lambda: verify_sparse_lookup_case(swap_lu_act)
    )

    # Adaptive Cramer 4-cell swap on nu_tok including padding slot 7!
    swap_lu = copy.deepcopy(data["sparse_lookup"])
    slots = [4, 5, 6, 7]
    d_lu = kernel4([eq_eval_index(lu_r_t, t) for t in slots])
    for t, delta in zip(slots, d_lu):
        swap_lu["nu_tok"][t] = (swap_lu["nu_tok"][t] + delta) % P
    require(swap_lu["nu_tok"][7] != 0, "padding swap did not change slot 7")
    require(
        mle_eval_fp(swap_lu["nu_tok"], lu_r_t) == fp3_check(swap_lu["proof"]["claimed_nu"]),
        "Cramer padding nu_tok swap failed to preserve nu_tok~",
    )
    assert_rejects(
        "adaptive Cramer 4-cell nu_tok padding swap", lambda: verify_sparse_lookup_case(swap_lu)
    )

    # Non-canonical base-field entries (P and 2^64 - 1) MUST be rejected unconditionally!
    bad_noncanon = copy.deepcopy(data["matmul_std"])
    bad_noncanon["a"][0] = P
    assert_rejects("non-canonical Fp == P in matrix A", lambda: verify_matmul_case(bad_noncanon))
    bad_noncanon2 = copy.deepcopy(data["sparse_lookup"])
    bad_noncanon2["nu_v"][0] = (1 << 64) - 1
    assert_rejects("non-canonical Fp == 2^64-1 in nu_v", lambda: verify_sparse_lookup_case(bad_noncanon2))

    bad_lu_nu = copy.deepcopy(data["sparse_lookup"])
    bad_lu_nu["proof"]["eval_nu_v"][0] = (bad_lu_nu["proof"]["eval_nu_v"][0] + 1) % P
    assert_rejects("tamper eval_nu_v", lambda: verify_sparse_lookup_case(bad_lu_nu))

    print(
        "[oracle] All 14 adversarial mutation checks (degree bounds, 4 Cramer swaps, non-canonical Fp) rejected: PASS"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
