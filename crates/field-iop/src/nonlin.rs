//! Goldilocks multilinear IOP proofs for all 4 pure-integer Chebyshev nonlinearities
//! (`rsqrt_bf16`, `recip_bf16`, `exp_nonpos_bf16`, `gelu_new_bf16`), `LayerNorm`
//! (`E03`/`E09`/`E14`), causal `Softmax` + `P_q16` (`E06`), and causal `V_q20` (`E07`).
//!
//! All coefficient tables and constants match `crates/gpt2-model/src/poly.rs` and `docs/spec.md`
//! bit-for-bit without adding a compile-time dependency on `gpt2-model`.

use crate::bits::{
    AlignElemWire, Bf16AddWire, Bf16DecompWire, Bf16MulWire, Bf16Wire, CircuitAuxWitness,
    CircuitOracleClaims, CircuitProof, CircuitSpec, ColId, CrossDomainWire, DualDomainAuxWitness,
    DualDomainCommitments, DualDomainOracleClaims, DualDomainProof, DualDomainSpec,
    DualDomainWitnessRef, LeBoundWire, LogUpTable, PolyExpr, PubColSpec, PubId, RoundRneWire,
    RowAlignmentSpec, RowAlignmentWire, RowSumIdentity, UBitsWire, WitnessBuilder, add_align_elem,
    add_bf16_add, add_bf16_canonical, add_bf16_mul, add_le_bound_check, add_round_rne,
    add_row_alignment_to_dual, add_u_bits_check, bf16_add_bits, bf16_align_to_mu,
    bf16_is_canonical, bf16_mul_bits, bf16_ord_key, bf16_round_rne_i128, bf16_sub_bits,
    fill_align_elem, fill_bf16_add, fill_bf16_canonical, fill_bf16_mul, fill_le_bound,
    fill_round_rne, fill_row_alignment_full, fill_u_bits, prove_circuit, prove_dual_domain,
    verify_circuit_against_witnesses, verify_dual_domain_against_witnesses,
};
use crate::field::Fp;
use crate::mle::{IopError, MAX_MLE_VARS, MleFp};
use crate::sumcheck::Transcript;

// ============================================================================
// Normative M1/M3 constants and pure-integer Chebyshev coefficient tables
// ============================================================================

/// Mantissa polynomial fractional precision for `rsqrt` and `recip` (`2^-28`).
pub const Q_MANT: i32 = 28;
/// Fractional precision for `exp_nonpos` (`2^-46`).
pub const Q_EXP: i32 = 46;
/// Fractional precision for `gelu_new` factor `g(x)` (`2^-44`).
pub const Q_GELU: i32 = 44;
/// `round(ln(2) * 2^24)` for pure-integer `exp` range reduction.
pub const LN2_Q24: u32 = 11_629_080;
/// LayerNorm epsilon `bf16(1e-5)` (`0x3728`).
pub const BF16_LN_EPS_BITS: u16 = 0x3728;
/// Canonical `BF16` `+1.0` (`0x3F80`).
pub const BF16_ONE_BITS: u16 = 0x3F80;
/// Maximum allowed `V` biased exponent for causal `V_q20` (`|V| < 32_768`).
pub const PV_V_MAX_EXP: u8 = 141;

/// 8-interval degree-3 Chebyshev coefficients for `1 / sqrt(m)` on `[1, 2)` (`Q = 28`).
pub const RSQRT_EVEN_COEFFS: [[i64; 4]; 8] = [
    [268_435_456, -1_048_431, 6_086, -33],
    [253_083_322, -878_648, 4_538, -22],
    [240_095_937, -750_228, 3_493, -16],
    [228_922_504, -650_301, 2_755, -11],
    [219_176_617, -570_740, 2_219, -8],
    [210_578_086, -506_174, 1_818, -6],
    [202_918_124, -452_926, 1_511, -5],
    [196_037_534, -408_399, 1_272, -4],
];

/// 8-interval degree-3 Chebyshev coefficients for `1 / sqrt(2*m)` on `[2, 4)` (`Q = 28`).
pub const RSQRT_ODD_COEFFS: [[i64; 4]; 8] = [
    [189_812_469, -741_322, 4_299, -23],
    [178_956_933, -621_298, 3_209, -16],
    [169_773_465, -530_491, 2_470, -11],
    [161_872_655, -459_832, 1_948, -8],
    [154_981_272, -403_574, 1_569, -6],
    [148_901_193, -357_919, 1_285, -5],
    [143_484_781, -320_267, 1_068, -4],
    [138_619_469, -288_782, 900, -3],
];

/// 8-interval degree-3 Chebyshev coefficients for `1 / m` on `[1, 2)` (`Q = 28`).
pub const RECIP_COEFFS: [[i64; 4]; 8] = [
    [268_435_456, -2_096_632, 16_176, -103],
    [238_609_115, -1_656_625, 11_377, -65],
    [214_748_257, -1_341_946, 8_310, -44],
    [195_225_718, -1_109_092, 6_253, -30],
    [178_956_926, -931_972, 4_822, -22],
    [165_191_020, -794_123, 3_796, -16],
    [153_391_668, -684_739, 3_042, -12],
    [143_165_561, -596_491, 2_475, -9],
];

/// 3-interval degree-3 Chebyshev coefficients for `exp(-r)` on `[0, 3*1024/4096)` (`Q = 46`).
pub const EXP_NEG_COEFFS: [[i64; 4]; 3] = [
    [70_368_663_463_571, -17_177_340_396, 2_084_686, -151],
    [54_803_170_209_118, -13_377_726_152, 1_623_555, -117],
    [42_680_751_873_656, -10_418_583_603, 1_264_426, -91],
];

/// 16-interval degree-3 Chebyshev coefficients for `g(x) = gelu_new(x) / x` on `[-4.0, 4.0)` (`Q = 44`).
pub const GELU_G_COEFFS: [[i64; 4]; 16] = [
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
];

#[inline]
const fn eval_deg3_i128(coeffs: [i64; 4], u: i64) -> i128 {
    let u128 = u as i128;
    let u2 = u128 * u128;
    let u3 = u2 * u128;
    (coeffs[0] as i128)
        + (coeffs[1] as i128) * u128
        + (coeffs[2] as i128) * u2
        + (coeffs[3] as i128) * u3
}

/// Pure-integer reference `rsqrt_bf16(x > 0)` returning canonical `BF16` bits.
pub fn eval_rsqrt_bf16_bits(bits: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(bits) || bits == 0 || (bits & 0x8000) != 0 {
        return Err(IopError::DimensionMismatch(format!(
            "rsqrt domain error: 0x{bits:04X}"
        )));
    }
    let e_unbiased = i32::from((bits >> 7) & 0xFF) - 127;
    let k = e_unbiased.div_euclid(2);
    let odd = e_unbiased.rem_euclid(2) != 0;
    let f = (bits & 0x7F) as usize;
    let idx = f >> 4;
    let u = (f & 0x0F) as i64;
    let coeffs = if odd {
        RSQRT_ODD_COEFFS[idx]
    } else {
        RSQRT_EVEN_COEFFS[idx]
    };
    let p = eval_deg3_i128(coeffs, u);
    bf16_round_rne_i128(p, -Q_MANT - k)
}

/// Pure-integer reference `recip_bf16(x > 0)` returning canonical `BF16` bits.
pub fn eval_recip_bf16_bits(bits: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(bits) || bits == 0 || (bits & 0x8000) != 0 {
        return Err(IopError::DimensionMismatch(format!(
            "recip domain error: 0x{bits:04X}"
        )));
    }
    let e_unbiased = i32::from((bits >> 7) & 0xFF) - 127;
    let f = (bits & 0x7F) as usize;
    let idx = f >> 4;
    let u = (f & 0x0F) as i64;
    let p = eval_deg3_i128(RECIP_COEFFS[idx], u);
    bf16_round_rne_i128(p, -Q_MANT - e_unbiased)
}

/// Pure-integer reference `exp_nonpos_bf16(d <= 0)` returning canonical `BF16` bits.
pub fn eval_exp_nonpos_bf16_bits(bits: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(bits) {
        return Err(IopError::DimensionMismatch(format!(
            "exp_nonpos non-canonical: 0x{bits:04X}"
        )));
    }
    if bits == 0 {
        return Ok(BF16_ONE_BITS);
    }
    if (bits & 0x8000) == 0 {
        return Err(IopError::DimensionMismatch(format!(
            "exp_nonpos positive input: 0x{bits:04X}"
        )));
    }
    let e = ((bits >> 7) & 0xFF) as u8;
    let frac = (bits & 0x7F) as u8;
    if e < 110 {
        return Ok(BF16_ONE_BITS);
    }
    if e > 133 || (e == 133 && frac >= 48) {
        return Ok(0);
    }
    let sig = u32::from(128 + frac);
    let mag_q24 = sig << (e - 110);
    let q = (mag_q24 / LN2_Q24) as i32;
    let rem_q24 = mag_q24 % LN2_Q24;
    let u12 = (rem_q24 >> 12) as usize;
    let idx = u12 >> 10;
    let u = (u12 & 0x3FF) as i64;
    let p = eval_deg3_i128(EXP_NEG_COEFFS[idx], u);
    bf16_round_rne_i128(p, -Q_EXP - q)
}

/// Pure-integer reference `gelu_new_bf16(x)` returning canonical `BF16` bits.
pub fn eval_gelu_new_bf16_bits(bits: u16) -> Result<u16, IopError> {
    if !bf16_is_canonical(bits) {
        return Err(IopError::DimensionMismatch(format!(
            "gelu_new non-canonical: 0x{bits:04X}"
        )));
    }
    if bits == 0 {
        return Ok(0);
    }
    let sign = (bits >> 15) & 1;
    let e = ((bits >> 7) & 0xFF) as u8;
    if e >= 129 {
        return Ok(if sign != 0 { 0 } else { bits });
    }
    let sig = i32::from(128 + (bits & 0x7F));
    let shift = i32::from(e) - 124;
    let mag_q10 = if shift >= 0 {
        sig << shift
    } else if -shift >= 8 {
        0
    } else {
        sig >> (-shift)
    };
    let x_q10 = if sign != 0 { -mag_q10 } else { mag_q10 };
    let x_sh = x_q10 + 4096;
    let idx = (x_sh >> 9) as usize;
    let u = (x_sh & 0x1FF) as i64;
    let p = eval_deg3_i128(GELU_G_COEFFS[idx], u);
    let signed_sig = if sign != 0 { -i128::from(sig) } else { i128::from(sig) };
    bf16_round_rne_i128(signed_sig * p, i32::from(e) - 134 - Q_GELU)
}

/// Pure-integer reference causal `V_q20` quantization (`e_V <= 141`).
pub fn eval_v_q20(bits: u16) -> Result<i64, IopError> {
    if !bf16_is_canonical(bits) {
        return Err(IopError::DimensionMismatch(format!(
            "v_q20 non-canonical: 0x{bits:04X}"
        )));
    }
    if bits == 0 {
        return Ok(0);
    }
    let e = ((bits >> 7) & 0xFF) as u8;
    if e > PV_V_MAX_EXP {
        return Err(IopError::DimensionMismatch(format!(
            "v_q20 exponent {e} > {PV_V_MAX_EXP}"
        )));
    }
    let sig = i64::from(128 + (bits & 0x7F));
    let shift = i32::from(e) - 114;
    let mag = if shift >= 0 {
        sig << (shift as u32)
    } else if -shift >= 8 {
        0
    } else {
        sig >> ((-shift) as u32)
    };
    Ok(if (bits & 0x8000) != 0 { -mag } else { mag })
}

// ============================================================================
// Public `LogUp` tables for nonlinearities and `V_q20`
// ============================================================================

/// 256-row `rsqrt` exponent halving table (`e in 0..=254`, row 255 duplicates row 0):
/// `(e, k_bias = (e - 127).div_euclid(2) + 64, is_odd)`.
#[must_use]
pub fn rsqrt_exp_table() -> LogUpTable {
    let mut c_e = Vec::with_capacity(256);
    let mut c_kb = Vec::with_capacity(256);
    let mut c_odd = Vec::with_capacity(256);
    for raw in 0u64..256 {
        let e = if raw <= 254 { raw as i32 } else { 0 };
        let k_bias = ((e - 127).div_euclid(2) + 64) as u64;
        let is_odd = (e - 127).rem_euclid(2) as u64;
        c_e.push(Fp::from_u64_reduce(e as u64));
        c_kb.push(Fp::from_u64_reduce(k_bias));
        c_odd.push(Fp::from_u64_reduce(is_odd));
    }
    LogUpTable::new(
        "rsqrt_exp_0_254",
        vec![
            MleFp::new(c_e).unwrap(),
            MleFp::new(c_kb).unwrap(),
            MleFp::new(c_odd).unwrap(),
        ],
    )
    .unwrap()
}

/// 16-row `rsqrt` Chebyshev coefficient table (`seg = 8 * is_odd + idx in 0..16`).
#[must_use]
pub fn rsqrt_coeff_table() -> LogUpTable {
    let mut c_seg = Vec::with_capacity(16);
    let mut c0 = Vec::with_capacity(16);
    let mut c1 = Vec::with_capacity(16);
    let mut c2 = Vec::with_capacity(16);
    let mut c3 = Vec::with_capacity(16);
    for seg in 0..16usize {
        let row = if seg < 8 {
            RSQRT_EVEN_COEFFS[seg]
        } else {
            RSQRT_ODD_COEFFS[seg - 8]
        };
        c_seg.push(Fp::from_u64_reduce(seg as u64));
        c0.push(Fp::from_signed_i64(row[0]).unwrap());
        c1.push(Fp::from_signed_i64(row[1]).unwrap());
        c2.push(Fp::from_signed_i64(row[2]).unwrap());
        c3.push(Fp::from_signed_i64(row[3]).unwrap());
    }
    LogUpTable::new(
        "rsqrt_coeffs_16",
        vec![
            MleFp::new(c_seg).unwrap(),
            MleFp::new(c0).unwrap(),
            MleFp::new(c1).unwrap(),
            MleFp::new(c2).unwrap(),
            MleFp::new(c3).unwrap(),
        ],
    )
    .unwrap()
}

/// 8-row `recip` Chebyshev coefficient table (`idx in 0..8`).
#[must_use]
pub fn recip_coeff_table() -> LogUpTable {
    let mut c_idx = Vec::with_capacity(8);
    let mut c0 = Vec::with_capacity(8);
    let mut c1 = Vec::with_capacity(8);
    let mut c2 = Vec::with_capacity(8);
    let mut c3 = Vec::with_capacity(8);
    for (idx, row) in RECIP_COEFFS.iter().enumerate() {
        c_idx.push(Fp::from_u64_reduce(idx as u64));
        c0.push(Fp::from_signed_i64(row[0]).unwrap());
        c1.push(Fp::from_signed_i64(row[1]).unwrap());
        c2.push(Fp::from_signed_i64(row[2]).unwrap());
        c3.push(Fp::from_signed_i64(row[3]).unwrap());
    }
    LogUpTable::new(
        "recip_coeffs_8",
        vec![
            MleFp::new(c_idx).unwrap(),
            MleFp::new(c0).unwrap(),
            MleFp::new(c1).unwrap(),
            MleFp::new(c2).unwrap(),
            MleFp::new(c3).unwrap(),
        ],
    )
    .unwrap()
}

/// 256-row `exp_nonpos` exponent branch table (`e in 0..=254`, row 255 duplicates row 0):
/// `(e, e_lt_110, e_eq_133, e_gt_133, pow2_shift)`.
#[must_use]
pub fn exp_exp_table() -> LogUpTable {
    let mut c_e = Vec::with_capacity(256);
    let mut c_lt = Vec::with_capacity(256);
    let mut c_eq = Vec::with_capacity(256);
    let mut c_gt = Vec::with_capacity(256);
    let mut c_sh = Vec::with_capacity(256);
    for raw in 0u64..256 {
        let e = if raw <= 254 { raw } else { 0 };
        c_e.push(Fp::from_u64_reduce(e));
        c_lt.push(Fp::from_u64_reduce(u64::from(e < 110)));
        c_eq.push(Fp::from_u64_reduce(u64::from(e == 133)));
        c_gt.push(Fp::from_u64_reduce(u64::from(e > 133)));
        let sh = if (110..=133).contains(&e) {
            1u64 << (e - 110)
        } else {
            0
        };
        c_sh.push(Fp::from_u64_reduce(sh));
    }
    LogUpTable::new(
        "exp_nonpos_exp_0_254",
        vec![
            MleFp::new(c_e).unwrap(),
            MleFp::new(c_lt).unwrap(),
            MleFp::new(c_eq).unwrap(),
            MleFp::new(c_gt).unwrap(),
            MleFp::new(c_sh).unwrap(),
        ],
    )
    .unwrap()
}

/// 128-row `exp_nonpos` fraction threshold table (`frac in 0..128`): `(frac, frac_ge_48)`.
#[must_use]
pub fn exp_frac_table() -> LogUpTable {
    let mut c_f = Vec::with_capacity(128);
    let mut c_ge = Vec::with_capacity(128);
    for f in 0u64..128 {
        c_f.push(Fp::from_u64_reduce(f));
        c_ge.push(Fp::from_u64_reduce(u64::from(f >= 48)));
    }
    LogUpTable::new(
        "exp_nonpos_frac_0_127",
        vec![MleFp::new(c_f).unwrap(), MleFp::new(c_ge).unwrap()],
    )
    .unwrap()
}

/// 4-row `exp_nonpos` Chebyshev coefficient table (rows `0..3` valid, row `3` duplicates row `0`
/// so `idx` can ONLY take `{0, 1, 2}`).
#[must_use]
pub fn exp_coeff_table() -> LogUpTable {
    let mut c_idx = Vec::with_capacity(4);
    let mut c0 = Vec::with_capacity(4);
    let mut c1 = Vec::with_capacity(4);
    let mut c2 = Vec::with_capacity(4);
    let mut c3 = Vec::with_capacity(4);
    for raw in 0..4usize {
        let idx = if raw < 3 { raw } else { 0 };
        let row = EXP_NEG_COEFFS[idx];
        c_idx.push(Fp::from_u64_reduce(idx as u64));
        c0.push(Fp::from_signed_i64(row[0]).unwrap());
        c1.push(Fp::from_signed_i64(row[1]).unwrap());
        c2.push(Fp::from_signed_i64(row[2]).unwrap());
        c3.push(Fp::from_signed_i64(row[3]).unwrap());
    }
    LogUpTable::new(
        "exp_nonpos_coeffs_3",
        vec![
            MleFp::new(c_idx).unwrap(),
            MleFp::new(c0).unwrap(),
            MleFp::new(c1).unwrap(),
            MleFp::new(c2).unwrap(),
            MleFp::new(c3).unwrap(),
        ],
    )
    .unwrap()
}

/// 256-row `gelu_new` exponent branch table (`e in 0..=254`, row 255 duplicates row 0):
/// `(e, e_ge_129, is_lshift, is_rshift, pow2_lshift, pow2_rshift)`.
#[must_use]
pub fn gelu_exp_table() -> LogUpTable {
    let mut c_e = Vec::with_capacity(256);
    let mut c_ge = Vec::with_capacity(256);
    let mut c_l = Vec::with_capacity(256);
    let mut c_r = Vec::with_capacity(256);
    let mut c_pl = Vec::with_capacity(256);
    let mut c_pr = Vec::with_capacity(256);
    for raw in 0u64..256 {
        let e = if raw <= 254 { raw } else { 0 };
        let ge = u64::from(e >= 129);
        let isl = u64::from((124..=128).contains(&e));
        let isr = u64::from((117..=123).contains(&e));
        let pl = if isl == 1 { 1u64 << (e - 124) } else { 0 };
        let pr = if isr == 1 { 1u64 << (124 - e) } else { 0 };
        c_e.push(Fp::from_u64_reduce(e));
        c_ge.push(Fp::from_u64_reduce(ge));
        c_l.push(Fp::from_u64_reduce(isl));
        c_r.push(Fp::from_u64_reduce(isr));
        c_pl.push(Fp::from_u64_reduce(pl));
        c_pr.push(Fp::from_u64_reduce(pr));
    }
    LogUpTable::new(
        "gelu_exp_0_254",
        vec![
            MleFp::new(c_e).unwrap(),
            MleFp::new(c_ge).unwrap(),
            MleFp::new(c_l).unwrap(),
            MleFp::new(c_r).unwrap(),
            MleFp::new(c_pl).unwrap(),
            MleFp::new(c_pr).unwrap(),
        ],
    )
    .unwrap()
}

/// 16-row `gelu_new` Chebyshev coefficient table (`idx in 0..16`).
#[must_use]
pub fn gelu_coeff_table() -> LogUpTable {
    let mut c_idx = Vec::with_capacity(16);
    let mut c0 = Vec::with_capacity(16);
    let mut c1 = Vec::with_capacity(16);
    let mut c2 = Vec::with_capacity(16);
    let mut c3 = Vec::with_capacity(16);
    for (idx, row) in GELU_G_COEFFS.iter().enumerate() {
        c_idx.push(Fp::from_u64_reduce(idx as u64));
        c0.push(Fp::from_signed_i64(row[0]).unwrap());
        c1.push(Fp::from_signed_i64(row[1]).unwrap());
        c2.push(Fp::from_signed_i64(row[2]).unwrap());
        c3.push(Fp::from_signed_i64(row[3]).unwrap());
    }
    LogUpTable::new(
        "gelu_coeffs_16",
        vec![
            MleFp::new(c_idx).unwrap(),
            MleFp::new(c0).unwrap(),
            MleFp::new(c1).unwrap(),
            MleFp::new(c2).unwrap(),
            MleFp::new(c3).unwrap(),
        ],
    )
    .unwrap()
}

/// 256-row causal `V_q20` exponent table strictly admitting ONLY `e in 0..=141` (rows `142..256`
/// duplicate row `0`, unconditionally banning `e_V >= 142`):
/// `(e, br_rshift, pow2_lshift, pow2_rshift)`.
#[must_use]
pub fn v_q20_exp_table() -> LogUpTable {
    let mut c_e = Vec::with_capacity(256);
    let mut c_r = Vec::with_capacity(256);
    let mut c_pl = Vec::with_capacity(256);
    let mut c_pr = Vec::with_capacity(256);
    for raw in 0u64..256 {
        let e = if raw <= u64::from(PV_V_MAX_EXP) { raw } else { 0 };
        let isr = u64::from((107..=113).contains(&e));
        let pl = if (114..=141).contains(&e) {
            1u64 << (e - 114)
        } else {
            0
        };
        let pr = if isr == 1 { 1u64 << (114 - e) } else { 0 };
        c_e.push(Fp::from_u64_reduce(e));
        c_r.push(Fp::from_u64_reduce(isr));
        c_pl.push(Fp::from_u64_reduce(pl));
        c_pr.push(Fp::from_u64_reduce(pr));
    }
    LogUpTable::new(
        "vq20_exp_0_141",
        vec![
            MleFp::new(c_e).unwrap(),
            MleFp::new(c_r).unwrap(),
            MleFp::new(c_pl).unwrap(),
            MleFp::new(c_pr).unwrap(),
        ],
    )
    .unwrap()
}

// ============================================================================
// Composable Non-linearity Gadget Builders (`rsqrt`, `recip`, `exp`, `gelu`, `v_q20`)
// ============================================================================

/// Allocated columns for `rsqrt_bf16(x > 0)`.
#[derive(Debug, Clone)]
pub struct RsqrtWire {
    /// `k_bias = (e - 127).div_euclid(2) + 64`.
    pub k_bias: ColId,
    /// `is_odd = (e - 127).rem_euclid(2)`.
    pub is_odd: ColId,
    /// Fraction high 3 bits `idx = frac >> 4`.
    pub idx: ColId,
    /// Explicit range check `idx in [0, 8)`.
    pub idx_bits: UBitsWire,
    /// Fraction low 4 bits `u = frac & 0x0F`.
    pub u: ColId,
    /// Range check `u in [0, 16)`.
    pub u_bits: UBitsWire,
    /// Table key `seg = 8 * is_odd + idx in 0..16`.
    pub seg: ColId,
    /// Chebyshev coefficients `(c0, c1, c2, c3)`.
    pub coeffs: [ColId; 4],
    /// `u^2`.
    pub u2: ColId,
    /// `u^3`.
    pub u3: ColId,
    /// `p_val = c0 + c1*u + c2*u^2 + c3*u^3`.
    pub p_val: ColId,
    /// Single-round RNE (`B = 2^29 - 1`, `exp2 = 36 - k_bias`).
    pub round: RoundRneWire,
}

/// Adds `rsqrt_bf16(x > 0)` to `cs` (enforcing `x > 0` on active lanes).
pub fn add_rsqrt(
    cs: &mut CircuitSpec,
    x: Bf16Wire,
    active_pub: Option<PubId>,
) -> Result<RsqrtWire, IopError> {
    if let Some(pid) = active_pub {
        let act = PolyExpr::pub_col(pid.0);
        cs.add_constraint(act.mul(&PolyExpr::fp(x.sign.0)));
        cs.add_constraint(act.mul(&PolyExpr::fp(x.is_zero.0)));
    } else {
        cs.add_constraint(PolyExpr::fp(x.sign.0));
        cs.add_constraint(PolyExpr::fp(x.is_zero.0));
    }

    let exp_tid = cs.register_table(rsqrt_exp_table());
    let coeff_tid = cs.register_table(rsqrt_coeff_table());
    let k_bias = cs.alloc_full();
    let is_odd = cs.alloc_full();
    cs.add_lookup(exp_tid, vec![x.exp, k_bias, is_odd], None)?;

    let idx = cs.alloc_full();
    let idx_bits = add_u_bits_check(cs, &PolyExpr::fp(idx.0), 3)?;
    let u = cs.alloc_full();
    let u_bits = add_u_bits_check(cs, &PolyExpr::fp(u.0), 4)?;
    cs.add_constraint(
        PolyExpr::fp(x.frac.0)
            .sub(&PolyExpr::fp(idx.0).scale_fp(Fp::from_u64_reduce(16)))
            .sub(&PolyExpr::fp(u.0)),
    );

    let seg = cs.alloc_full();
    cs.add_constraint(
        PolyExpr::fp(seg.0)
            .sub(&PolyExpr::fp(is_odd.0).scale_fp(Fp::from_u64_reduce(8)))
            .sub(&PolyExpr::fp(idx.0)),
    );
    let coeffs = [cs.alloc_full(), cs.alloc_full(), cs.alloc_full(), cs.alloc_full()];
    cs.add_lookup(
        coeff_tid,
        vec![seg, coeffs[0], coeffs[1], coeffs[2], coeffs[3]],
        None,
    )?;

    let u2 = cs.alloc_full();
    let u3 = cs.alloc_full();
    let p_val = cs.alloc_full();
    let ue = PolyExpr::fp(u.0);
    let u2e = PolyExpr::fp(u2.0);
    let u3e = PolyExpr::fp(u3.0);
    cs.add_constraint(u2e.sub(&ue.mul(&ue)));
    cs.add_constraint(u3e.sub(&u2e.mul(&ue)));
    let poly_expr = PolyExpr::fp(coeffs[0].0)
        .add(&PolyExpr::fp(coeffs[1].0).mul(&ue))
        .add(&PolyExpr::fp(coeffs[2].0).mul(&u2e))
        .add(&PolyExpr::fp(coeffs[3].0).mul(&u3e));
    cs.add_constraint(PolyExpr::fp(p_val.0).sub(&poly_expr));

    // k_bias in 0..=127 => exp2 = -28 - (k_bias - 64) = 36 - k_bias in [-91, 36] subset [-512, 511].
    let exp2_expr = PolyExpr::const_u64(36).sub(&PolyExpr::fp(k_bias.0));
    let round = add_round_rne(
        cs,
        &PolyExpr::fp(p_val.0),
        &exp2_expr,
        (1u64 << 29) - 1,
        active_pub,
        false,
    )?;

    Ok(RsqrtWire {
        k_bias,
        is_odd,
        idx,
        idx_bits,
        u,
        u_bits,
        seg,
        coeffs,
        u2,
        u3,
        p_val,
        round,
    })
}

/// Populates witness columns of `RsqrtWire` at `idx`, returning canonical output `BF16` bits.
pub fn fill_rsqrt(
    wb: &mut WitnessBuilder,
    rw: &RsqrtWire,
    idx: usize,
    x_bits: u16,
    active: bool,
) -> Result<u16, IopError> {
    if active && (!bf16_is_canonical(x_bits) || x_bits == 0 || (x_bits & 0x8000) != 0) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_rsqrt domain error: 0x{x_bits:04X}"
        )));
    }
    let e = if active { ((x_bits >> 7) & 0xFF) as i32 } else { 0 };
    let frac = if active { (x_bits & 0x7F) as u64 } else { 0 };
    let k = (e - 127).div_euclid(2);
    let k_bias = (k + 64) as u64;
    let is_odd = (e - 127).rem_euclid(2) as u64;
    let seg_idx = frac >> 4;
    let u = frac & 0x0F;
    let seg = (8 * is_odd + seg_idx) as usize;
    let c_row = if seg < 8 {
        RSQRT_EVEN_COEFFS[seg]
    } else {
        RSQRT_ODD_COEFFS[seg - 8]
    };
    let p_val = eval_deg3_i128(c_row, u as i64);

    wb.set(rw.k_bias, idx, Fp::from_u64_reduce(k_bias));
    wb.set(rw.is_odd, idx, Fp::from_u64_reduce(is_odd));
    wb.set(rw.idx, idx, Fp::from_u64_reduce(seg_idx));
    fill_u_bits(wb, &rw.idx_bits, idx, seg_idx)?;
    wb.set(rw.u, idx, Fp::from_u64_reduce(u));
    fill_u_bits(wb, &rw.u_bits, idx, u)?;
    wb.set(rw.seg, idx, Fp::from_u64_reduce(seg as u64));
    for (col, &cv) in rw.coeffs.iter().zip(c_row.iter()) {
        wb.set(*col, idx, Fp::from_signed_i64(cv)?);
    }
    wb.set(rw.u2, idx, Fp::from_u64_reduce(u * u));
    wb.set(rw.u3, idx, Fp::from_u64_reduce(u * u * u));
    wb.set(rw.p_val, idx, Fp::from_signed_i128(p_val)?);
    fill_round_rne(wb, &rw.round, idx, p_val, 36 - (k_bias as i32), active)
}

/// Allocated columns for `recip_bf16(x > 0)`.
#[derive(Debug, Clone)]
pub struct RecipWire {
    /// Fraction high 3 bits `idx = frac >> 4`.
    pub idx: ColId,
    /// Explicit range check `idx in [0, 8)`.
    pub idx_bits: UBitsWire,
    /// Fraction low 4 bits `u = frac & 0x0F`.
    pub u: ColId,
    /// Range check `u in [0, 16)`.
    pub u_bits: UBitsWire,
    /// Chebyshev coefficients `(c0, c1, c2, c3)`.
    pub coeffs: [ColId; 4],
    /// `u^2`.
    pub u2: ColId,
    /// `u^3`.
    pub u3: ColId,
    /// `p_val = c0 + c1*u + c2*u^2 + c3*u^3`.
    pub p_val: ColId,
    /// Single-round RNE (`B = 2^29 - 1`, `exp2 = 99 - e`).
    pub round: RoundRneWire,
}

/// Adds `recip_bf16(x > 0)` to `cs` (enforcing `x > 0` on active lanes).
pub fn add_recip(
    cs: &mut CircuitSpec,
    x: Bf16Wire,
    active_pub: Option<PubId>,
) -> Result<RecipWire, IopError> {
    if let Some(pid) = active_pub {
        let act = PolyExpr::pub_col(pid.0);
        cs.add_constraint(act.mul(&PolyExpr::fp(x.sign.0)));
        cs.add_constraint(act.mul(&PolyExpr::fp(x.is_zero.0)));
    } else {
        cs.add_constraint(PolyExpr::fp(x.sign.0));
        cs.add_constraint(PolyExpr::fp(x.is_zero.0));
    }

    let coeff_tid = cs.register_table(recip_coeff_table());
    let idx = cs.alloc_full();
    let idx_bits = add_u_bits_check(cs, &PolyExpr::fp(idx.0), 3)?;
    let u = cs.alloc_full();
    let u_bits = add_u_bits_check(cs, &PolyExpr::fp(u.0), 4)?;
    cs.add_constraint(
        PolyExpr::fp(x.frac.0)
            .sub(&PolyExpr::fp(idx.0).scale_fp(Fp::from_u64_reduce(16)))
            .sub(&PolyExpr::fp(u.0)),
    );

    let coeffs = [cs.alloc_full(), cs.alloc_full(), cs.alloc_full(), cs.alloc_full()];
    cs.add_lookup(
        coeff_tid,
        vec![idx, coeffs[0], coeffs[1], coeffs[2], coeffs[3]],
        None,
    )?;

    let u2 = cs.alloc_full();
    let u3 = cs.alloc_full();
    let p_val = cs.alloc_full();
    let ue = PolyExpr::fp(u.0);
    let u2e = PolyExpr::fp(u2.0);
    let u3e = PolyExpr::fp(u3.0);
    cs.add_constraint(u2e.sub(&ue.mul(&ue)));
    cs.add_constraint(u3e.sub(&u2e.mul(&ue)));
    let poly_expr = PolyExpr::fp(coeffs[0].0)
        .add(&PolyExpr::fp(coeffs[1].0).mul(&ue))
        .add(&PolyExpr::fp(coeffs[2].0).mul(&u2e))
        .add(&PolyExpr::fp(coeffs[3].0).mul(&u3e));
    cs.add_constraint(PolyExpr::fp(p_val.0).sub(&poly_expr));

    // e in [0, 254] => exp2 = -28 - (e - 127) = 99 - e in [-155, 99] subset [-512, 511].
    let exp2_expr = PolyExpr::const_u64(99).sub(&PolyExpr::fp(x.exp.0));
    let round = add_round_rne(
        cs,
        &PolyExpr::fp(p_val.0),
        &exp2_expr,
        (1u64 << 29) - 1,
        active_pub,
        false,
    )?;

    Ok(RecipWire {
        idx,
        idx_bits,
        u,
        u_bits,
        coeffs,
        u2,
        u3,
        p_val,
        round,
    })
}

/// Populates witness columns of `RecipWire` at `idx`, returning canonical output `BF16` bits.
pub fn fill_recip(
    wb: &mut WitnessBuilder,
    rw: &RecipWire,
    idx: usize,
    x_bits: u16,
    active: bool,
) -> Result<u16, IopError> {
    if active && (!bf16_is_canonical(x_bits) || x_bits == 0 || (x_bits & 0x8000) != 0) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_recip domain error: 0x{x_bits:04X}"
        )));
    }
    let e = if active { i32::from((x_bits >> 7) & 0xFF) } else { 0 };
    let frac = if active { u64::from(x_bits & 0x7F) } else { 0 };
    let seg_idx = frac >> 4;
    let u = frac & 0x0F;
    let c_row = RECIP_COEFFS[seg_idx as usize];
    let p_val = eval_deg3_i128(c_row, u as i64);

    wb.set(rw.idx, idx, Fp::from_u64_reduce(seg_idx));
    fill_u_bits(wb, &rw.idx_bits, idx, seg_idx)?;
    wb.set(rw.u, idx, Fp::from_u64_reduce(u));
    fill_u_bits(wb, &rw.u_bits, idx, u)?;
    for (col, &cv) in rw.coeffs.iter().zip(c_row.iter()) {
        wb.set(*col, idx, Fp::from_signed_i64(cv)?);
    }
    wb.set(rw.u2, idx, Fp::from_u64_reduce(u * u));
    wb.set(rw.u3, idx, Fp::from_u64_reduce(u * u * u));
    wb.set(rw.p_val, idx, Fp::from_signed_i128(p_val)?);
    fill_round_rne(wb, &rw.round, idx, p_val, 99 - e, active)
}

/// Allocated columns for `exp_nonpos_bf16(d <= 0)`.
#[derive(Debug, Clone)]
pub struct ExpNonposWire {
    /// Validated canonical `BF16` output wire (`>= 0`, `0` on inactive lanes).
    pub out: Bf16Wire,
    /// Public branch flags from `EXP_EXP_TABLE` and `EXP_FRAC_TABLE`.
    pub e_lt_110: ColId,
    /// `e == 133`.
    pub e_eq_133: ColId,
    /// `e > 133`.
    pub e_gt_133: ColId,
    /// `2^(e - 110)` when `110 <= e <= 133`, else `0`.
    pub pow2_shift: ColId,
    /// `frac >= 48` from `EXP_FRAC_TABLE`.
    pub frac_ge_48: ColId,
    /// `br_zero = e_gt_133 + e_eq_133 * frac_ge_48`.
    pub br_zero: ColId,
    /// `en_one = active * e_lt_110`.
    pub en_one: ColId,
    /// `en_poly = active * (1 - e_lt_110 - br_zero)`.
    pub en_poly: ColId,
    /// `mag_q24 = en_poly * sig * pow2_shift`.
    pub mag_q24: ColId,
    /// Quotient `q in [0, 126]`.
    pub q: ColId,
    /// Range check `q in [0, 126]`.
    pub q_bound: LeBoundWire,
    /// Remainder `rem_q24 in [0, LN2_Q24 - 1]`.
    pub rem_q24: ColId,
    /// Range check `rem_q24 in [0, LN2_Q24 - 1]`.
    pub rem_bound: LeBoundWire,
    /// Low 12 truncated bits `rem_lo12 = rem_q24 & 0xFFF`.
    pub rem_lo12: ColId,
    /// Range check `rem_lo12 in [0, 4096)`.
    pub rem_lo12_bits: UBitsWire,
    /// Interval index `idx in {0, 1, 2}` (enforced by `EXP_COEFF_TABLE`).
    pub idx: ColId,
    /// Local coordinate `u in [0, 1024)`.
    pub u: ColId,
    /// Range check `u in [0, 1024)`.
    pub u_bits: UBitsWire,
    /// Chebyshev coefficients `(c0, c1, c2, c3)`.
    pub coeffs: [ColId; 4],
    /// `u^2`.
    pub u2: ColId,
    /// `u^3`.
    pub u3: ColId,
    /// `p_val = c0 + c1*u + c2*u^2 + c3*u^3`.
    pub p_val: ColId,
    /// `en_poly * p_val` fed to `round_rne`.
    pub gated_p: ColId,
    /// Polynomial-branch single-round RNE (`B = 2^46 - 1`, `exp2 = -46 - q`).
    pub round: RoundRneWire,
}

/// Adds `exp_nonpos_bf16(d <= 0)` to `cs` (enforcing `d <= 0` on active lanes and deriving all
/// 3 branches purely from public `LogUp` tables).
pub fn add_exp_nonpos(
    cs: &mut CircuitSpec,
    d: Bf16Wire,
    active_pub: Option<PubId>,
) -> Result<ExpNonposWire, IopError> {
    // Domain check on active lanes: d <= 0 <=> (1 - is_zero) * (1 - sign) == 0.
    let pos_nz = PolyExpr::fp(d.is_zero.0)
        .one_minus()
        .mul(&PolyExpr::fp(d.sign.0).one_minus());
    if let Some(pid) = active_pub {
        cs.add_constraint(PolyExpr::pub_col(pid.0).mul(&pos_nz));
    } else {
        cs.add_constraint(pos_nz);
    }

    let exp_tid = cs.register_table(exp_exp_table());
    let frac_tid = cs.register_table(exp_frac_table());
    let coeff_tid = cs.register_table(exp_coeff_table());

    let e_lt_110 = cs.alloc_full();
    let e_eq_133 = cs.alloc_full();
    let e_gt_133 = cs.alloc_full();
    let pow2_shift = cs.alloc_full();
    cs.add_lookup(
        exp_tid,
        vec![d.exp, e_lt_110, e_eq_133, e_gt_133, pow2_shift],
        None,
    )?;

    let frac_ge_48 = cs.alloc_full();
    cs.add_lookup(frac_tid, vec![d.frac, frac_ge_48], None)?;

    let br_zero = cs.alloc_full();
    let en_one = cs.alloc_full();
    let en_poly = cs.alloc_full();
    cs.add_constraint(
        PolyExpr::fp(br_zero.0).sub(
            &PolyExpr::fp(e_gt_133.0)
                .add(&PolyExpr::fp(e_eq_133.0).mul(&PolyExpr::fp(frac_ge_48.0))),
        ),
    );
    let br_poly_expr = PolyExpr::const_fp(Fp::ONE)
        .sub(&PolyExpr::fp(e_lt_110.0))
        .sub(&PolyExpr::fp(br_zero.0));
    if let Some(pid) = active_pub {
        let act = PolyExpr::pub_col(pid.0);
        cs.add_constraint(PolyExpr::fp(en_one.0).sub(&act.mul(&PolyExpr::fp(e_lt_110.0))));
        cs.add_constraint(PolyExpr::fp(en_poly.0).sub(&act.mul(&br_poly_expr)));
    } else {
        cs.add_constraint(PolyExpr::fp(en_one.0).sub(&PolyExpr::fp(e_lt_110.0)));
        cs.add_constraint(PolyExpr::fp(en_poly.0).sub(&br_poly_expr));
    }

    // Range reduction: mag_q24 = en_poly * sig * pow2_shift == q * LN2_Q24 + rem_q24.
    let mag_q24 = cs.alloc_full();
    cs.add_constraint(
        PolyExpr::fp(mag_q24.0).sub(
            &PolyExpr::fp(en_poly.0)
                .mul(&PolyExpr::fp(d.sig.0))
                .mul(&PolyExpr::fp(pow2_shift.0)),
        ),
    );
    let q = cs.alloc_full();
    let q_bound = add_le_bound_check(cs, &PolyExpr::fp(q.0), 126)?;
    let rem_q24 = cs.alloc_full();
    let rem_bound = add_le_bound_check(cs, &PolyExpr::fp(rem_q24.0), u64::from(LN2_Q24 - 1))?;
    cs.add_constraint(
        PolyExpr::fp(mag_q24.0)
            .sub(&PolyExpr::fp(q.0).scale_fp(Fp::from_u64_reduce(u64::from(LN2_Q24))))
            .sub(&PolyExpr::fp(rem_q24.0)),
    );

    // Truncating shift rem_q24 >> 12 == 1024 * idx + u.
    let rem_lo12 = cs.alloc_full();
    let rem_lo12_bits = add_u_bits_check(cs, &PolyExpr::fp(rem_lo12.0), 12)?;
    let idx = cs.alloc_full();
    let u = cs.alloc_full();
    let u_bits = add_u_bits_check(cs, &PolyExpr::fp(u.0), 10)?;
    let u12_expr = PolyExpr::fp(idx.0)
        .scale_fp(Fp::from_u64_reduce(1024))
        .add(&PolyExpr::fp(u.0));
    cs.add_constraint(
        PolyExpr::fp(rem_q24.0)
            .sub(&u12_expr.scale_fp(Fp::from_u64_reduce(4096)))
            .sub(&PolyExpr::fp(rem_lo12.0)),
    );

    let coeffs = [cs.alloc_full(), cs.alloc_full(), cs.alloc_full(), cs.alloc_full()];
    cs.add_lookup(
        coeff_tid,
        vec![idx, coeffs[0], coeffs[1], coeffs[2], coeffs[3]],
        None,
    )?;

    let u2 = cs.alloc_full();
    let u3 = cs.alloc_full();
    let p_val = cs.alloc_full();
    let gated_p = cs.alloc_full();
    let ue = PolyExpr::fp(u.0);
    let u2e = PolyExpr::fp(u2.0);
    let u3e = PolyExpr::fp(u3.0);
    cs.add_constraint(u2e.sub(&ue.mul(&ue)));
    cs.add_constraint(u3e.sub(&u2e.mul(&ue)));
    let poly_expr = PolyExpr::fp(coeffs[0].0)
        .add(&PolyExpr::fp(coeffs[1].0).mul(&ue))
        .add(&PolyExpr::fp(coeffs[2].0).mul(&u2e))
        .add(&PolyExpr::fp(coeffs[3].0).mul(&u3e));
    cs.add_constraint(PolyExpr::fp(p_val.0).sub(&poly_expr));
    cs.add_constraint(
        PolyExpr::fp(gated_p.0).sub(&PolyExpr::fp(en_poly.0).mul(&PolyExpr::fp(p_val.0))),
    );

    // q in [0, 126] => exp2 = -46 - q in [-172, -46] subset [-512, 511].
    let exp2_expr = PolyExpr::const_i64(-i64::from(Q_EXP)).sub(&PolyExpr::fp(q.0));
    let round = add_round_rne(
        cs,
        &PolyExpr::fp(gated_p.0),
        &exp2_expr,
        (1u64 << 46) - 1,
        None,
        false,
    )?;

    // Assemble canonical Bf16Wire output (all degree 1!).
    let out_sign = cs.alloc_full();
    let out_exp = cs.alloc_full();
    let out_frac = cs.alloc_full();
    let out_is_zero = cs.alloc_full();
    let out_sig = cs.alloc_full();
    let out_bits = cs.alloc_full();
    let en1 = PolyExpr::fp(en_one.0);
    cs.add_constraint(PolyExpr::fp(out_sign.0)); // exp(d) >= 0 always!
    cs.add_constraint(
        PolyExpr::fp(out_exp.0)
            .sub(&en1.scale_fp(Fp::from_u64_reduce(127)))
            .sub(&PolyExpr::fp(round.out.exp.0)),
    );
    cs.add_constraint(PolyExpr::fp(out_frac.0).sub(&PolyExpr::fp(round.out.frac.0)));
    cs.add_constraint(
        PolyExpr::fp(out_is_zero.0)
            .sub(&PolyExpr::fp(round.out.is_zero.0))
            .add(&en1),
    );
    cs.add_constraint(
        PolyExpr::fp(out_sig.0)
            .sub(&en1.scale_fp(Fp::from_u64_reduce(128)))
            .sub(&PolyExpr::fp(round.out.sig.0)),
    );
    cs.add_constraint(
        PolyExpr::fp(out_bits.0)
            .sub(&PolyExpr::fp(out_exp.0).scale_fp(Fp::from_u64_reduce(128)))
            .sub(&PolyExpr::fp(out_frac.0)),
    );

    Ok(ExpNonposWire {
        out: Bf16Wire {
            bits: out_bits,
            sign: out_sign,
            exp: out_exp,
            frac: out_frac,
            is_zero: out_is_zero,
            sig: out_sig,
        },
        e_lt_110,
        e_eq_133,
        e_gt_133,
        pow2_shift,
        frac_ge_48,
        br_zero,
        en_one,
        en_poly,
        mag_q24,
        q,
        q_bound,
        rem_q24,
        rem_bound,
        rem_lo12,
        rem_lo12_bits,
        idx,
        u,
        u_bits,
        coeffs,
        u2,
        u3,
        p_val,
        gated_p,
        round,
    })
}

/// Populates witness columns of `ExpNonposWire` at `idx`, returning canonical output `BF16` bits.
pub fn fill_exp_nonpos(
    wb: &mut WitnessBuilder,
    ew: &ExpNonposWire,
    idx: usize,
    d_bits: u16,
    active: bool,
) -> Result<u16, IopError> {
    if active && (!bf16_is_canonical(d_bits) || (d_bits != 0 && (d_bits & 0x8000) == 0)) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_exp_nonpos domain error: 0x{d_bits:04X}"
        )));
    }
    let eff = if active { d_bits } else { 0 };
    let e = ((eff >> 7) & 0xFF) as u64;
    let frac = u64::from(eff & 0x7F);
    let sig = if eff == 0 { 0u64 } else { 128 + frac };
    let e_lt = u64::from(e < 110);
    let e_eq = u64::from(e == 133);
    let e_gt = u64::from(e > 133);
    let sh = if (110..=133).contains(&e) {
        1u64 << (e - 110)
    } else {
        0
    };
    let f_ge = u64::from(frac >= 48);
    let br_z = e_gt + e_eq * f_ge;
    let en_one = u64::from(active) * e_lt;
    let en_poly = u64::from(active) * (1 - e_lt - br_z);

    wb.set(ew.e_lt_110, idx, Fp::from_u64_reduce(e_lt));
    wb.set(ew.e_eq_133, idx, Fp::from_u64_reduce(e_eq));
    wb.set(ew.e_gt_133, idx, Fp::from_u64_reduce(e_gt));
    wb.set(ew.pow2_shift, idx, Fp::from_u64_reduce(sh));
    wb.set(ew.frac_ge_48, idx, Fp::from_u64_reduce(f_ge));
    wb.set(ew.br_zero, idx, Fp::from_u64_reduce(br_z));
    wb.set(ew.en_one, idx, Fp::from_u64_reduce(en_one));
    wb.set(ew.en_poly, idx, Fp::from_u64_reduce(en_poly));

    let mag_q24 = en_poly * sig * sh;
    let q = mag_q24 / u64::from(LN2_Q24);
    let rem_q24 = mag_q24 % u64::from(LN2_Q24);
    let rem_lo12 = rem_q24 & 0xFFF;
    let u12 = rem_q24 >> 12;
    let seg_idx = u12 >> 10;
    let u = u12 & 0x3FF;
    let c_row = EXP_NEG_COEFFS[seg_idx as usize];
    let p_val = eval_deg3_i128(c_row, u as i64);
    let gated_p = if en_poly == 1 { p_val } else { 0 };

    wb.set(ew.mag_q24, idx, Fp::from_u64_reduce(mag_q24));
    wb.set(ew.q, idx, Fp::from_u64_reduce(q));
    fill_le_bound(wb, &ew.q_bound, idx, q)?;
    wb.set(ew.rem_q24, idx, Fp::from_u64_reduce(rem_q24));
    fill_le_bound(wb, &ew.rem_bound, idx, rem_q24)?;
    wb.set(ew.rem_lo12, idx, Fp::from_u64_reduce(rem_lo12));
    fill_u_bits(wb, &ew.rem_lo12_bits, idx, rem_lo12)?;
    wb.set(ew.idx, idx, Fp::from_u64_reduce(seg_idx));
    wb.set(ew.u, idx, Fp::from_u64_reduce(u));
    fill_u_bits(wb, &ew.u_bits, idx, u)?;
    for (col, &cv) in ew.coeffs.iter().zip(c_row.iter()) {
        wb.set(*col, idx, Fp::from_signed_i64(cv)?);
    }
    wb.set(ew.u2, idx, Fp::from_u64_reduce(u * u));
    wb.set(ew.u3, idx, Fp::from_u64_reduce(u * u * u));
    wb.set(ew.p_val, idx, Fp::from_signed_i128(p_val)?);
    wb.set(ew.gated_p, idx, Fp::from_signed_i128(gated_p)?);

    let poly_bits = fill_round_rne(wb, &ew.round, idx, gated_p, -Q_EXP - (q as i32), true)?;
    let out_bits = if en_one == 1 { BF16_ONE_BITS } else { poly_bits };
    let out_exp = u64::from((out_bits >> 7) & 0xFF);
    let out_frac = u64::from(out_bits & 0x7F);
    let out_iz = u64::from(out_bits == 0);
    let out_sig = if out_bits == 0 { 0 } else { 128 + out_frac };

    wb.set(ew.out.sign, idx, Fp::ZERO);
    wb.set(ew.out.exp, idx, Fp::from_u64_reduce(out_exp));
    wb.set(ew.out.frac, idx, Fp::from_u64_reduce(out_frac));
    wb.set(ew.out.is_zero, idx, Fp::from_u64_reduce(out_iz));
    wb.set(ew.out.sig, idx, Fp::from_u64_reduce(out_sig));
    wb.set(ew.out.bits, idx, Fp::from_u64_reduce(u64::from(out_bits)));
    Ok(out_bits)
}

/// Allocated columns for `gelu_new_bf16(x)` (`E11`, with explicit intermediate `p_val = g(u)`).
#[derive(Debug, Clone)]
pub struct GeluNewWire {
    /// Validated canonical `BF16` output wire.
    pub out: Bf16Wire,
    /// `e >= 129` from `GELU_EXP_TABLE`.
    pub e_ge_129: ColId,
    /// `124 <= e <= 128`.
    pub is_lshift: ColId,
    /// `117 <= e <= 123`.
    pub is_rshift: ColId,
    /// `2^(e - 124)` when `124 <= e <= 128`, else `0`.
    pub pow2_lshift: ColId,
    /// `2^(124 - e)` when `117 <= e <= 123`, else `0`.
    pub pow2_rshift: ColId,
    /// `en_sat_pos = active * e_ge_129 * (1 - sign)`.
    pub en_sat_pos: ColId,
    /// `en_poly = active * (1 - is_zero) * (1 - e_ge_129)`.
    pub en_poly: ColId,
    /// Right-shift quotient `q_rshift in [0, 128)`.
    pub q_rshift: ColId,
    /// Range check for `q_rshift`.
    pub q_rshift_bits: UBitsWire,
    /// Right-shift remainder `r_rshift in [0, 128)`.
    pub r_rshift: ColId,
    /// Range check for `r_rshift`.
    pub r_rshift_bits: UBitsWire,
    /// `is_rshift * (pow2_rshift - 1 - r_rshift)` in `[0, 128)`.
    pub r_slack: ColId,
    /// Range check for `r_slack`.
    pub r_slack_bits: UBitsWire,
    /// Unsigned `mag_q10`.
    pub mag_q10: ColId,
    /// Signed `x_q10 = (1 - 2 * sign) * mag_q10`.
    pub signed_q10: ColId,
    /// Interval index `idx in 0..16` (checked by `GELU_COEFF_TABLE`).
    pub idx: ColId,
    /// Local coordinate `u in [0, 512)`.
    pub u: ColId,
    /// Range check `u in [0, 512)`.
    pub u_bits: UBitsWire,
    /// Chebyshev coefficients `(c0, c1, c2, c3)`.
    pub coeffs: [ColId; 4],
    /// `u^2`.
    pub u2: ColId,
    /// `u^3`.
    pub u3: ColId,
    /// Explicit cubic intermediate `p_val = g(u)` (separated from `signed_sig * p_val`).
    pub p_val: ColId,
    /// Signed significand `(1 - 2 * sign) * sig`.
    pub signed_sig: ColId,
    /// Single-round product `en_poly * signed_sig * p_val`.
    pub prod_val: ColId,
    /// Single-round RNE (`B = 2^52 - 1`, `exp2 = e - 178`).
    pub round: RoundRneWire,
}

/// Adds `gelu_new_bf16(x)` (`E11`) to `cs` with explicit `p_val = g(u)` separation so every
/// monomial has degree `<= 3` (`ZeroCheck` `max_degree <= 4`).
pub fn add_gelu_new(
    cs: &mut CircuitSpec,
    x: Bf16Wire,
    active_pub: Option<PubId>,
) -> Result<GeluNewWire, IopError> {
    let exp_tid = cs.register_table(gelu_exp_table());
    let coeff_tid = cs.register_table(gelu_coeff_table());

    let e_ge_129 = cs.alloc_full();
    let is_lshift = cs.alloc_full();
    let is_rshift = cs.alloc_full();
    let pow2_lshift = cs.alloc_full();
    let pow2_rshift = cs.alloc_full();
    cs.add_lookup(
        exp_tid,
        vec![x.exp, e_ge_129, is_lshift, is_rshift, pow2_lshift, pow2_rshift],
        None,
    )?;

    let en_sat_pos = cs.alloc_full();
    let en_poly = cs.alloc_full();
    let ge = PolyExpr::fp(e_ge_129.0);
    let sat_pos_expr = ge.mul(&PolyExpr::fp(x.sign.0).one_minus());
    let poly_br_expr = PolyExpr::fp(x.is_zero.0).one_minus().mul(&ge.one_minus());
    if let Some(pid) = active_pub {
        let act = PolyExpr::pub_col(pid.0);
        cs.add_constraint(PolyExpr::fp(en_sat_pos.0).sub(&act.mul(&sat_pos_expr)));
        cs.add_constraint(PolyExpr::fp(en_poly.0).sub(&act.mul(&poly_br_expr)));
    } else {
        cs.add_constraint(PolyExpr::fp(en_sat_pos.0).sub(&sat_pos_expr));
        cs.add_constraint(PolyExpr::fp(en_poly.0).sub(&poly_br_expr));
    }

    // Truncating right shift for 117 <= e <= 123.
    let q_rshift = cs.alloc_full();
    let r_rshift = cs.alloc_full();
    let r_slack = cs.alloc_full();
    let q_rshift_bits = add_u_bits_check(cs, &PolyExpr::fp(q_rshift.0), 7)?;
    let r_rshift_bits = add_u_bits_check(cs, &PolyExpr::fp(r_rshift.0), 7)?;
    let r_slack_bits = add_u_bits_check(cs, &PolyExpr::fp(r_slack.0), 7)?;
    let isr = PolyExpr::fp(is_rshift.0);
    let sig_e = PolyExpr::fp(x.sig.0);
    let p2r = PolyExpr::fp(pow2_rshift.0);
    let qr = PolyExpr::fp(q_rshift.0);
    let rr = PolyExpr::fp(r_rshift.0);
    cs.add_constraint(isr.mul(&sig_e.sub(&qr.mul(&p2r)).sub(&rr)));
    cs.add_constraint(
        PolyExpr::fp(r_slack.0).sub(&isr.mul(&p2r.sub(&PolyExpr::const_fp(Fp::ONE)).sub(&rr))),
    );
    cs.add_constraint(isr.one_minus().mul(&qr));
    cs.add_constraint(isr.one_minus().mul(&rr));

    let mag_q10 = cs.alloc_full();
    let signed_q10 = cs.alloc_full();
    cs.add_constraint(
        PolyExpr::fp(mag_q10.0).sub(&sig_e.mul(&PolyExpr::fp(pow2_lshift.0)).add(&qr)),
    );
    let sign_factor = PolyExpr::const_fp(Fp::ONE).sub(&PolyExpr::fp(x.sign.0).scale_fp(Fp::TWO));
    cs.add_constraint(
        PolyExpr::fp(signed_q10.0).sub(&sign_factor.mul(&PolyExpr::fp(mag_q10.0))),
    );

    let idx = cs.alloc_full();
    let u = cs.alloc_full();
    let u_bits = add_u_bits_check(cs, &PolyExpr::fp(u.0), 9)?;
    // en_poly * (4096 + signed_q10) == 512 * idx + u  (deg 2!)
    cs.add_constraint(
        PolyExpr::fp(en_poly.0)
            .mul(&PolyExpr::const_u64(4096).add(&PolyExpr::fp(signed_q10.0)))
            .sub(&PolyExpr::fp(idx.0).scale_fp(Fp::from_u64_reduce(512)))
            .sub(&PolyExpr::fp(u.0)),
    );

    let coeffs = [cs.alloc_full(), cs.alloc_full(), cs.alloc_full(), cs.alloc_full()];
    cs.add_lookup(
        coeff_tid,
        vec![idx, coeffs[0], coeffs[1], coeffs[2], coeffs[3]],
        None,
    )?;

    let u2 = cs.alloc_full();
    let u3 = cs.alloc_full();
    let p_val = cs.alloc_full();
    let signed_sig = cs.alloc_full();
    let prod_val = cs.alloc_full();
    let ue = PolyExpr::fp(u.0);
    let u2e = PolyExpr::fp(u2.0);
    let u3e = PolyExpr::fp(u3.0);
    cs.add_constraint(u2e.sub(&ue.mul(&ue)));
    cs.add_constraint(u3e.sub(&u2e.mul(&ue)));
    let poly_expr = PolyExpr::fp(coeffs[0].0)
        .add(&PolyExpr::fp(coeffs[1].0).mul(&ue))
        .add(&PolyExpr::fp(coeffs[2].0).mul(&u2e))
        .add(&PolyExpr::fp(coeffs[3].0).mul(&u3e));
    cs.add_constraint(PolyExpr::fp(p_val.0).sub(&poly_expr));
    cs.add_constraint(PolyExpr::fp(signed_sig.0).sub(&sign_factor.mul(&sig_e)));
    // prod_val == en_poly * signed_sig * p_val  (deg 3!)
    cs.add_constraint(
        PolyExpr::fp(prod_val.0).sub(
            &PolyExpr::fp(en_poly.0)
                .mul(&PolyExpr::fp(signed_sig.0))
                .mul(&PolyExpr::fp(p_val.0)),
        ),
    );

    // e in [0, 254] => e - 178 in [-178, 76] subset [-512, 511].
    let exp2_expr = PolyExpr::fp(x.exp.0).sub(&PolyExpr::const_u64(134 + Q_GELU as u64));
    let round = add_round_rne(
        cs,
        &PolyExpr::fp(prod_val.0),
        &exp2_expr,
        (1u64 << 52) - 1,
        None,
        false,
    )?;

    let out_sign = cs.alloc_full();
    let out_exp = cs.alloc_full();
    let out_frac = cs.alloc_full();
    let out_is_zero = cs.alloc_full();
    let out_sig = cs.alloc_full();
    let out_bits = cs.alloc_full();
    let esat = PolyExpr::fp(en_sat_pos.0);
    cs.add_constraint(PolyExpr::fp(out_sign.0).sub(&PolyExpr::fp(round.out.sign.0)));
    cs.add_constraint(
        PolyExpr::fp(out_exp.0)
            .sub(&esat.mul(&PolyExpr::fp(x.exp.0)))
            .sub(&PolyExpr::fp(round.out.exp.0)),
    );
    cs.add_constraint(
        PolyExpr::fp(out_frac.0)
            .sub(&esat.mul(&PolyExpr::fp(x.frac.0)))
            .sub(&PolyExpr::fp(round.out.frac.0)),
    );
    cs.add_constraint(
        PolyExpr::fp(out_is_zero.0)
            .sub(&PolyExpr::fp(round.out.is_zero.0))
            .add(&esat),
    );
    cs.add_constraint(
        PolyExpr::fp(out_sig.0)
            .sub(&esat.mul(&sig_e))
            .sub(&PolyExpr::fp(round.out.sig.0)),
    );
    let packed = PolyExpr::fp(out_sign.0)
        .scale_fp(Fp::from_u64_reduce(32_768))
        .add(&PolyExpr::fp(out_exp.0).scale_fp(Fp::from_u64_reduce(128)))
        .add(&PolyExpr::fp(out_frac.0));
    cs.add_constraint(PolyExpr::fp(out_bits.0).sub(&packed));

    Ok(GeluNewWire {
        out: Bf16Wire {
            bits: out_bits,
            sign: out_sign,
            exp: out_exp,
            frac: out_frac,
            is_zero: out_is_zero,
            sig: out_sig,
        },
        e_ge_129,
        is_lshift,
        is_rshift,
        pow2_lshift,
        pow2_rshift,
        en_sat_pos,
        en_poly,
        q_rshift,
        q_rshift_bits,
        r_rshift,
        r_rshift_bits,
        r_slack,
        r_slack_bits,
        mag_q10,
        signed_q10,
        idx,
        u,
        u_bits,
        coeffs,
        u2,
        u3,
        p_val,
        signed_sig,
        prod_val,
        round,
    })
}

/// Populates witness columns of `GeluNewWire` at `idx`, returning canonical output `BF16` bits.
pub fn fill_gelu_new(
    wb: &mut WitnessBuilder,
    gw: &GeluNewWire,
    idx: usize,
    x_bits: u16,
    active: bool,
) -> Result<u16, IopError> {
    if active && !bf16_is_canonical(x_bits) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_gelu_new non-canonical input: 0x{x_bits:04X}"
        )));
    }
    let eff = if active { x_bits } else { 0 };
    let sign = u64::from(eff >> 15);
    let e = u64::from((eff >> 7) & 0xFF);
    let frac = u64::from(eff & 0x7F);
    let is_zero = u64::from(eff == 0);
    let sig = if eff == 0 { 0u64 } else { 128 + frac };

    let ge = u64::from(e >= 129);
    let isl = u64::from((124..=128).contains(&e));
    let isr = u64::from((117..=123).contains(&e));
    let pl = if isl == 1 { 1u64 << (e - 124) } else { 0 };
    let pr = if isr == 1 { 1u64 << (124 - e) } else { 0 };
    let en_sat_pos = u64::from(active) * ge * (1 - sign);
    let en_poly = u64::from(active) * (1 - is_zero) * (1 - ge);

    wb.set(gw.e_ge_129, idx, Fp::from_u64_reduce(ge));
    wb.set(gw.is_lshift, idx, Fp::from_u64_reduce(isl));
    wb.set(gw.is_rshift, idx, Fp::from_u64_reduce(isr));
    wb.set(gw.pow2_lshift, idx, Fp::from_u64_reduce(pl));
    wb.set(gw.pow2_rshift, idx, Fp::from_u64_reduce(pr));
    wb.set(gw.en_sat_pos, idx, Fp::from_u64_reduce(en_sat_pos));
    wb.set(gw.en_poly, idx, Fp::from_u64_reduce(en_poly));

    let (qr, rr, rs) = if isr == 1 {
        let qv = sig / pr;
        let rv = sig % pr;
        (qv, rv, pr - 1 - rv)
    } else {
        (0, 0, 0)
    };
    wb.set(gw.q_rshift, idx, Fp::from_u64_reduce(qr));
    fill_u_bits(wb, &gw.q_rshift_bits, idx, qr)?;
    wb.set(gw.r_rshift, idx, Fp::from_u64_reduce(rr));
    fill_u_bits(wb, &gw.r_rshift_bits, idx, rr)?;
    wb.set(gw.r_slack, idx, Fp::from_u64_reduce(rs));
    fill_u_bits(wb, &gw.r_slack_bits, idx, rs)?;

    let mag_q10 = sig * pl + qr;
    let signed_q10: i64 = if sign != 0 {
        -(mag_q10 as i64)
    } else {
        mag_q10 as i64
    };
    wb.set(gw.mag_q10, idx, Fp::from_u64_reduce(mag_q10));
    wb.set(gw.signed_q10, idx, Fp::from_signed_i64(signed_q10)?);

    let x_sh: u64 = if en_poly == 1 {
        (4096i64 + signed_q10) as u64
    } else {
        0
    };
    let seg_idx = x_sh >> 9;
    let u = x_sh & 0x1FF;
    let c_row = GELU_G_COEFFS[seg_idx as usize];
    let p_val = eval_deg3_i128(c_row, u as i64);
    let signed_sig: i64 = if sign != 0 {
        -(sig as i64)
    } else {
        sig as i64
    };
    let prod_val: i128 = if en_poly == 1 {
        i128::from(signed_sig) * p_val
    } else {
        0
    };

    wb.set(gw.idx, idx, Fp::from_u64_reduce(seg_idx));
    wb.set(gw.u, idx, Fp::from_u64_reduce(u));
    fill_u_bits(wb, &gw.u_bits, idx, u)?;
    for (col, &cv) in gw.coeffs.iter().zip(c_row.iter()) {
        wb.set(*col, idx, Fp::from_signed_i64(cv)?);
    }
    wb.set(gw.u2, idx, Fp::from_u64_reduce(u * u));
    wb.set(gw.u3, idx, Fp::from_u64_reduce(u * u * u));
    wb.set(gw.p_val, idx, Fp::from_signed_i128(p_val)?);
    wb.set(gw.signed_sig, idx, Fp::from_signed_i64(signed_sig)?);
    wb.set(gw.prod_val, idx, Fp::from_signed_i128(prod_val)?);

    let poly_bits = fill_round_rne(wb, &gw.round, idx, prod_val, (e as i32) - 134 - Q_GELU, true)?;
    let out_bits = if en_sat_pos == 1 { eff } else { poly_bits };
    let out_sign = u64::from(out_bits >> 15);
    let out_exp = u64::from((out_bits >> 7) & 0xFF);
    let out_frac = u64::from(out_bits & 0x7F);
    let out_iz = u64::from(out_bits == 0);
    let out_sig = if out_bits == 0 { 0 } else { 128 + out_frac };

    wb.set(gw.out.sign, idx, Fp::from_u64_reduce(out_sign));
    wb.set(gw.out.exp, idx, Fp::from_u64_reduce(out_exp));
    wb.set(gw.out.frac, idx, Fp::from_u64_reduce(out_frac));
    wb.set(gw.out.is_zero, idx, Fp::from_u64_reduce(out_iz));
    wb.set(gw.out.sig, idx, Fp::from_u64_reduce(out_sig));
    wb.set(gw.out.bits, idx, Fp::from_u64_reduce(u64::from(out_bits)));
    Ok(out_bits)
}

/// Allocated columns for causal `V_q20` quantization (`E07`, strictly banning `e_V >= 142`).
#[derive(Debug, Clone)]
pub struct Vq20Wire {
    /// `1_{107 <= e <= 113}` from `VQ20_EXP_TABLE`.
    pub br_rshift: ColId,
    /// `2^(e - 114)` if `114 <= e <= 141`, else `0`.
    pub pow2_lshift: ColId,
    /// `2^(114 - e)` if `107 <= e <= 113`, else `0`.
    pub pow2_rshift: ColId,
    /// Right-shift quotient `q_rshift in [0, 128)`.
    pub q_rshift: ColId,
    /// Range check for `q_rshift`.
    pub q_rshift_bits: UBitsWire,
    /// Right-shift remainder `r_rshift in [0, 128)`.
    pub r_rshift: ColId,
    /// Range check for `r_rshift`.
    pub r_rshift_bits: UBitsWire,
    /// `br_rshift * (pow2_rshift - 1 - r_rshift)` in `[0, 128)`.
    pub r_slack: ColId,
    /// Range check for `r_slack`.
    pub r_slack_bits: UBitsWire,
    /// Unsigned `mag_v`.
    pub mag_v: ColId,
    /// Signed `v_q20 = (1 - 2 * sign) * mag_v`.
    pub v_q20: ColId,
}

/// Adds causal `V_q20` (`E07`) to `cs` via the 142-row `VQ20_EXP_TABLE` (`e_V in 0..=141`).
pub fn add_v_q20(cs: &mut CircuitSpec, v: Bf16Wire) -> Result<Vq20Wire, IopError> {
    let tid = cs.register_table(v_q20_exp_table());
    let br_rshift = cs.alloc_full();
    let pow2_lshift = cs.alloc_full();
    let pow2_rshift = cs.alloc_full();
    // Unconditionally rejects any e_V >= 142 because VQ20_EXP_TABLE only contains e in 0..=141!
    cs.add_lookup(tid, vec![v.exp, br_rshift, pow2_lshift, pow2_rshift], None)?;

    let q_rshift = cs.alloc_full();
    let r_rshift = cs.alloc_full();
    let r_slack = cs.alloc_full();
    let q_rshift_bits = add_u_bits_check(cs, &PolyExpr::fp(q_rshift.0), 7)?;
    let r_rshift_bits = add_u_bits_check(cs, &PolyExpr::fp(r_rshift.0), 7)?;
    let r_slack_bits = add_u_bits_check(cs, &PolyExpr::fp(r_slack.0), 7)?;

    let brr = PolyExpr::fp(br_rshift.0);
    let sig_e = PolyExpr::fp(v.sig.0);
    let p2r = PolyExpr::fp(pow2_rshift.0);
    let qr = PolyExpr::fp(q_rshift.0);
    let rr = PolyExpr::fp(r_rshift.0);
    cs.add_constraint(brr.mul(&sig_e.sub(&qr.mul(&p2r)).sub(&rr)));
    cs.add_constraint(
        PolyExpr::fp(r_slack.0).sub(&brr.mul(&p2r.sub(&PolyExpr::const_fp(Fp::ONE)).sub(&rr))),
    );
    cs.add_constraint(brr.one_minus().mul(&qr));
    cs.add_constraint(brr.one_minus().mul(&rr));

    let mag_v = cs.alloc_full();
    let v_q20 = cs.alloc_full();
    cs.add_constraint(
        PolyExpr::fp(mag_v.0).sub(&sig_e.mul(&PolyExpr::fp(pow2_lshift.0)).add(&qr)),
    );
    let sign_factor = PolyExpr::const_fp(Fp::ONE).sub(&PolyExpr::fp(v.sign.0).scale_fp(Fp::TWO));
    cs.add_constraint(PolyExpr::fp(v_q20.0).sub(&sign_factor.mul(&PolyExpr::fp(mag_v.0))));

    Ok(Vq20Wire {
        br_rshift,
        pow2_lshift,
        pow2_rshift,
        q_rshift,
        q_rshift_bits,
        r_rshift,
        r_rshift_bits,
        r_slack,
        r_slack_bits,
        mag_v,
        v_q20,
    })
}

/// Populates witness columns of `Vq20Wire` at `idx`, returning signed `v_q20`.
pub fn fill_v_q20(
    wb: &mut WitnessBuilder,
    vw: &Vq20Wire,
    idx: usize,
    v_bits: u16,
    active: bool,
) -> Result<i64, IopError> {
    let eff = if active { v_bits } else { 0 };
    if !bf16_is_canonical(eff) {
        return Err(IopError::DimensionMismatch(format!(
            "fill_v_q20 non-canonical: 0x{eff:04X}"
        )));
    }
    let e = ((eff >> 7) & 0xFF) as u8;
    if e > PV_V_MAX_EXP {
        return Err(IopError::DimensionMismatch(format!(
            "fill_v_q20 exponent {e} > {PV_V_MAX_EXP}"
        )));
    }
    let sign = (eff >> 15) & 1;
    let sig = if eff == 0 { 0u64 } else { u64::from(128 + (eff & 0x7F)) };
    let isr = u64::from((107..=113).contains(&e));
    let pl = if (114..=141).contains(&e) {
        1u64 << (e - 114)
    } else {
        0
    };
    let pr = if isr == 1 { 1u64 << (114 - e) } else { 0 };

    wb.set(vw.br_rshift, idx, Fp::from_u64_reduce(isr));
    wb.set(vw.pow2_lshift, idx, Fp::from_u64_reduce(pl));
    wb.set(vw.pow2_rshift, idx, Fp::from_u64_reduce(pr));

    let (qr, rr, rs) = if isr == 1 {
        let qv = sig / pr;
        let rv = sig % pr;
        (qv, rv, pr - 1 - rv)
    } else {
        (0, 0, 0)
    };
    wb.set(vw.q_rshift, idx, Fp::from_u64_reduce(qr));
    fill_u_bits(wb, &vw.q_rshift_bits, idx, qr)?;
    wb.set(vw.r_rshift, idx, Fp::from_u64_reduce(rr));
    fill_u_bits(wb, &vw.r_rshift_bits, idx, rr)?;
    wb.set(vw.r_slack, idx, Fp::from_u64_reduce(rs));
    fill_u_bits(wb, &vw.r_slack_bits, idx, rs)?;

    let mag = sig * pl + qr;
    let signed = if sign != 0 { -(mag as i64) } else { mag as i64 };
    wb.set(vw.mag_v, idx, Fp::from_u64_reduce(mag));
    wb.set(vw.v_q20, idx, Fp::from_signed_i64(signed)?);
    Ok(signed)
}

// ============================================================================
// Standalone 1D Unary Prover/Verifier APIs (`rsqrt`, `recip`, `exp_nonpos`, `gelu_new`, `v_q20`)
// ============================================================================

/// Specification for any 1D elementwise nonlinearity or `V_q20` proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnaryOpSpec {
    /// Log2 domain length.
    pub num_vars: usize,
    /// Number of active lanes (`0..active_len`; padded lanes are constrained to `0`).
    pub active_len: usize,
}

impl UnaryOpSpec {
    /// Validates domain dimensions.
    pub fn validate(&self) -> Result<(), IopError> {
        if self.num_vars > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(self.num_vars));
        }
        let limit = 1usize << self.num_vars;
        if self.active_len == 0 || self.active_len > limit {
            return Err(IopError::DimensionMismatch(format!(
                "UnaryOpSpec active_len {} outside 1..={limit}",
                self.active_len
            )));
        }
        Ok(())
    }
}

macro_rules! define_unary_bf16_gadget {
    (
        $circuit_ty:ident, $wire_ty:ty, $build_fn:ident, $add_fn:ident, $fill_fn:ident,
        $prove_fn:ident, $verify_fn:ident, $out_expr:expr
    ) => {
        /// Deterministic standalone circuit handles.
        #[derive(Debug, Clone)]
        pub struct $circuit_ty {
            /// Deterministic circuit spec (identical for prover and verifier).
            pub circuit: CircuitSpec,
            /// Canonical input `BF16` decomposition.
            pub input: Bf16DecompWire,
            /// Core nonlinearity wire.
            pub op: $wire_ty,
        }

        /// Builds the deterministic circuit for `spec`.
        pub fn $build_fn(spec: &UnaryOpSpec) -> Result<$circuit_ty, IopError> {
            spec.validate()?;
            let mut cs = CircuitSpec::new(spec.num_vars, 0)?;
            let active_pub = if spec.active_len < (1usize << spec.num_vars) {
                Some(cs.add_pub(PubColSpec::ColRange {
                    lo: 0,
                    hi: spec.active_len,
                }))
            } else {
                None
            };
            let x_bits = cs.alloc_full();
            let input = add_bf16_canonical(&mut cs, x_bits, active_pub, false)?;
            let op = $add_fn(&mut cs, input.wire, active_pub)?;
            Ok($circuit_ty {
                circuit: cs,
                input,
                op,
            })
        }

        /// Proves elementwise execution across `x_vals` (`len == spec.active_len`).
        pub fn $prove_fn(
            spec: &UnaryOpSpec,
            x_vals: &[u16],
            statement_binding: &[u8],
            transcript: &mut impl Transcript,
        ) -> Result<(CircuitProof, Vec<MleFp>, CircuitAuxWitness, Vec<u16>), IopError> {
            let c = $build_fn(spec)?;
            if x_vals.len() != spec.active_len {
                return Err(IopError::DimensionMismatch("input length != active_len".into()));
            }
            let mut wb = WitnessBuilder::for_circuit(&c.circuit);
            let len = wb.full_len();
            let mut out = Vec::with_capacity(spec.active_len);
            for idx in 0..len {
                let active = idx < spec.active_len;
                let xv = if active { x_vals[idx] } else { 0 };
                fill_bf16_canonical(&mut wb, &c.input, idx, xv)?;
                let ov = $fill_fn(&mut wb, &c.op, idx, xv, active)?;
                if active {
                    out.push(ov);
                }
            }
            let _ = $out_expr(&c.op);
            let cols = wb.finish()?;
            let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
            let (proof, aux) = prove_circuit(&c.circuit, &cols, &coms, statement_binding, transcript)?;
            Ok((proof, cols, aux, out))
        }

        /// Verifies the proof directly against witness columns and auxiliary witnesses.
        pub fn $verify_fn(
            spec: &UnaryOpSpec,
            proof: &CircuitProof,
            cols: &[MleFp],
            aux: &CircuitAuxWitness,
            statement_binding: &[u8],
            transcript: &mut impl Transcript,
        ) -> Result<CircuitOracleClaims, IopError> {
            let c = $build_fn(spec)?;
            verify_circuit_against_witnesses(
                &c.circuit,
                proof,
                cols,
                aux,
                statement_binding,
                transcript,
            )
        }
    };
}

define_unary_bf16_gadget!(
    RsqrtCircuit,
    RsqrtWire,
    build_rsqrt_circuit,
    add_rsqrt,
    fill_rsqrt,
    prove_rsqrt,
    verify_rsqrt_against_witnesses,
    |op: &RsqrtWire| op.round.out.bits
);

define_unary_bf16_gadget!(
    RecipCircuit,
    RecipWire,
    build_recip_circuit,
    add_recip,
    fill_recip,
    prove_recip,
    verify_recip_against_witnesses,
    |op: &RecipWire| op.round.out.bits
);

define_unary_bf16_gadget!(
    ExpNonposCircuit,
    ExpNonposWire,
    build_exp_nonpos_circuit,
    add_exp_nonpos,
    fill_exp_nonpos,
    prove_exp_nonpos,
    verify_exp_nonpos_against_witnesses,
    |op: &ExpNonposWire| op.out.bits
);

define_unary_bf16_gadget!(
    GeluNewCircuit,
    GeluNewWire,
    build_gelu_new_circuit,
    add_gelu_new,
    fill_gelu_new,
    prove_gelu_new,
    verify_gelu_new_against_witnesses,
    |op: &GeluNewWire| op.out.bits
);

/// Deterministic standalone `V_q20` circuit handles.
#[derive(Debug, Clone)]
pub struct Vq20Circuit {
    /// Deterministic circuit spec.
    pub circuit: CircuitSpec,
    /// Canonical input `BF16` decomposition.
    pub input: Bf16DecompWire,
    /// `V_q20` quantization wire (output in `op.v_q20`).
    pub op: Vq20Wire,
}

/// Builds the deterministic `V_q20` circuit for `spec`.
pub fn build_v_q20_circuit(spec: &UnaryOpSpec) -> Result<Vq20Circuit, IopError> {
    spec.validate()?;
    let mut cs = CircuitSpec::new(spec.num_vars, 0)?;
    let active_pub = if spec.active_len < (1usize << spec.num_vars) {
        Some(cs.add_pub(PubColSpec::ColRange {
            lo: 0,
            hi: spec.active_len,
        }))
    } else {
        None
    };
    let v_bits = cs.alloc_full();
    let input = add_bf16_canonical(&mut cs, v_bits, active_pub, false)?;
    let op = add_v_q20(&mut cs, input.wire)?;
    Ok(Vq20Circuit {
        circuit: cs,
        input,
        op,
    })
}

/// Proves causal `V_q20` quantization (`e_V <= 141`) over `v_vals`.
pub fn prove_v_q20(
    spec: &UnaryOpSpec,
    v_vals: &[u16],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(CircuitProof, Vec<MleFp>, CircuitAuxWitness, Vec<i64>), IopError> {
    let c = build_v_q20_circuit(spec)?;
    if v_vals.len() != spec.active_len {
        return Err(IopError::DimensionMismatch(
            "prove_v_q20 input length != active_len".into(),
        ));
    }
    let mut wb = WitnessBuilder::for_circuit(&c.circuit);
    let len = wb.full_len();
    let mut out = Vec::with_capacity(spec.active_len);
    for idx in 0..len {
        let active = idx < spec.active_len;
        let vv = v_vals.get(idx).copied().unwrap_or(0);
        fill_bf16_canonical(&mut wb, &c.input, idx, vv)?;
        let qv = fill_v_q20(&mut wb, &c.op, idx, vv, active)?;
        if active {
            out.push(qv);
        }
    }
    let cols = wb.finish()?;
    let coms: Vec<[u8; 32]> = cols.iter().map(MleFp::digest).collect();
    let (proof, aux) = prove_circuit(&c.circuit, &cols, &coms, statement_binding, transcript)?;
    Ok((proof, cols, aux, out))
}

/// Verifies a `V_q20` proof directly against witness columns and auxiliary witnesses.
pub fn verify_v_q20_against_witnesses(
    spec: &UnaryOpSpec,
    proof: &CircuitProof,
    cols: &[MleFp],
    aux: &CircuitAuxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<CircuitOracleClaims, IopError> {
    let c = build_v_q20_circuit(spec)?;
    verify_circuit_against_witnesses(&c.circuit, proof, cols, aux, statement_binding, transcript)
}

// ============================================================================
// Cross-domain `Bf16Wire` helpers for `LayerNorm` and `CausalSoftmax`
// ============================================================================

fn wire_bf16_high(dual: &mut DualDomainSpec, src: Bf16Wire) -> Bf16Wire {
    let mut link = |s: ColId| -> ColId {
        let dst = dual.cell_circuit.alloc_high();
        dual.high_wires.push(CrossDomainWire {
            cell_col: dst,
            source_col: s,
        });
        dst
    };
    Bf16Wire {
        bits: link(src.bits),
        sign: link(src.sign),
        exp: link(src.exp),
        frac: link(src.frac),
        is_zero: link(src.is_zero),
        sig: link(src.sig),
    }
}

fn wire_bf16_low(dual: &mut DualDomainSpec, src: Bf16Wire) -> Bf16Wire {
    let mut link = |s: ColId| -> ColId {
        let dst = dual.cell_circuit.alloc_low();
        dual.low_wires.push(CrossDomainWire {
            cell_col: dst,
            source_col: s,
        });
        dst
    };
    Bf16Wire {
        bits: link(src.bits),
        sign: link(src.sign),
        exp: link(src.exp),
        frac: link(src.frac),
        is_zero: link(src.is_zero),
        sig: link(src.sig),
    }
}

fn copy_bf16_wire(src_wb: &WitnessBuilder, src: Bf16Wire, dst_wb: &mut WitnessBuilder, dst: Bf16Wire, len: usize) {
    for idx in 0..len {
        dst_wb.set(dst.bits, idx, src_wb.get(src.bits, idx));
        dst_wb.set(dst.sign, idx, src_wb.get(src.sign, idx));
        dst_wb.set(dst.exp, idx, src_wb.get(src.exp, idx));
        dst_wb.set(dst.frac, idx, src_wb.get(src.frac, idx));
        dst_wb.set(dst.is_zero, idx, src_wb.get(src.is_zero, idx));
        dst_wb.set(dst.sig, idx, src_wb.get(src.sig, idx));
    }
}

fn add_const_bf16_wire(cs: &mut CircuitSpec, bits_u16: u16, active_pub: PubId) -> Bf16Wire {
    let sign_v = u64::from(bits_u16 >> 15);
    let exp_v = u64::from((bits_u16 >> 7) & 0xFF);
    let frac_v = u64::from(bits_u16 & 0x7F);
    let sig_v = if bits_u16 == 0 { 0 } else { 128 + frac_v };
    let act = PolyExpr::pub_col(active_pub.0);

    let bits = cs.alloc_full();
    let sign = cs.alloc_full();
    let exp = cs.alloc_full();
    let frac = cs.alloc_full();
    let is_zero = cs.alloc_full();
    let sig = cs.alloc_full();

    cs.add_constraint(PolyExpr::fp(bits.0).sub(&act.scale_fp(Fp::from_u64_reduce(u64::from(bits_u16)))));
    cs.add_constraint(PolyExpr::fp(sign.0).sub(&act.scale_fp(Fp::from_u64_reduce(sign_v))));
    cs.add_constraint(PolyExpr::fp(exp.0).sub(&act.scale_fp(Fp::from_u64_reduce(exp_v))));
    cs.add_constraint(PolyExpr::fp(frac.0).sub(&act.scale_fp(Fp::from_u64_reduce(frac_v))));
    if bits_u16 == 0 {
        cs.add_constraint(PolyExpr::fp(is_zero.0).sub(&PolyExpr::const_fp(Fp::ONE)));
    } else {
        cs.add_constraint(PolyExpr::fp(is_zero.0).sub(&act.one_minus()));
    }
    cs.add_constraint(PolyExpr::fp(sig.0).sub(&act.scale_fp(Fp::from_u64_reduce(sig_v))));

    Bf16Wire {
        bits,
        sign,
        exp,
        frac,
        is_zero,
        sig,
    }
}

fn fill_const_bf16_wire(wb: &mut WitnessBuilder, w: Bf16Wire, idx: usize, bits_u16: u16, active: bool) {
    let eff = if active { bits_u16 } else { 0 };
    let sign = u64::from(eff >> 15);
    let exp = u64::from((eff >> 7) & 0xFF);
    let frac = u64::from(eff & 0x7F);
    let iz = u64::from(eff == 0);
    let sig = if eff == 0 { 0 } else { 128 + frac };
    wb.set(w.bits, idx, Fp::from_u64_reduce(u64::from(eff)));
    wb.set(w.sign, idx, Fp::from_u64_reduce(sign));
    wb.set(w.exp, idx, Fp::from_u64_reduce(exp));
    wb.set(w.frac, idx, Fp::from_u64_reduce(frac));
    wb.set(w.is_zero, idx, Fp::from_u64_reduce(iz));
    wb.set(w.sig, idx, Fp::from_u64_reduce(sig));
}

// ============================================================================
// LayerNorm (`E03` / `E09` / `E14`)
// ============================================================================

/// Specification for 2D `LayerNorm` over `[real_rows, real_d]` placed at rows
/// `row_offset..row_offset + real_rows` inside `[2^row_vars, 2^d_vars]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerNormSpec {
    /// Starting row index inside `0..2^row_vars` (`0` for `ln_1`/`ln_2`, `511` for `E14` `ln_f`).
    pub row_offset: usize,
    /// Active sequence rows (`>= 1`).
    pub real_rows: usize,
    /// Active hidden dimension `d` (`1 <= real_d <= 8191`, `768` for GPT-2).
    pub real_d: usize,
    /// Padded row variables (`2^row_vars >= row_offset + real_rows`).
    pub row_vars: usize,
    /// Padded hidden-dim variables (`2^d_vars >= real_d`).
    pub d_vars: usize,
    /// When `true`, omits `(1 - I_active) * x.bits == 0` on the input column so `E14` `ln_f`
    /// can share the exact commitment of Layer 11's full `X^(12)` (which is legitimately
    /// non-zero on rows `0..511`), while canonical `BF16` is still enforced everywhere and
    /// EVERY LayerNorm intermediate and output column remains strictly zeroed off-window.
    pub shared_unmasked_input: bool,
}

impl LayerNormSpec {
    /// Validates shapes and Goldilocks non-wraparound limits (`real_d <= 8191`).
    pub fn validate(&self) -> Result<(), IopError> {
        let total = self
            .row_vars
            .checked_add(self.d_vars)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total));
        }
        let row_hi = self
            .row_offset
            .checked_add(self.real_rows)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if self.real_rows == 0
            || self.real_d == 0
            || self.real_d > 8_191
            || row_hi > (1usize << self.row_vars)
            || self.real_d > (1usize << self.d_vars)
        {
            return Err(IopError::DimensionMismatch(
                "LayerNormSpec invalid dims or real_d > 8191".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic `LayerNorm` dual-domain circuit handles.
#[derive(Debug, Clone)]
pub struct LayerNormCircuit {
    /// Coupled row + col (`gamma`/`beta`) + cell dual-domain circuit spec.
    pub dual: DualDomainSpec,
    /// Row alignment wire (`mu`, `is_max`, `m`).
    pub align: RowAlignmentWire,
    /// 1D `col_circuit` canonical decompositions of `gamma` and `beta`.
    pub gamma_col: Bf16DecompWire,
    /// `beta` canonical decomposition in `col_circuit`.
    pub beta_col: Bf16DecompWire,
    /// 1D `row_circuit` mean quotient `q` and remainder `r` (`sum m = d * q + r`).
    pub row_q: ColId,
    /// `q + (2^24 - 1)` shifted unsigned check in `[0, 2^25 - 2]`.
    pub row_q_shifted: ColId,
    /// Range check for `row_q_shifted`.
    pub row_q_bound: LeBoundWire,
    /// Mean remainder `r in [0, d - 1]`.
    pub row_r: ColId,
    /// Range check for `r`.
    pub row_r_bound: LeBoundWire,
    /// Variance quotient `v_int in [0, 2^50 - 1]` (explicit 50-bit check).
    pub row_v_int: ColId,
    /// 50-bit range check for `v_int`.
    pub row_v_bits: UBitsWire,
    /// Variance remainder `r_v in [0, d - 1]`.
    pub row_rv: ColId,
    /// Range check for `r_v`.
    pub row_rv_bound: LeBoundWire,
    /// `var_bf = round_rne(v_int, 2*mu - 300, B = 2^50 - 1)`.
    pub row_var_round: RoundRneWire,
    /// Constant `eps = 0x3728` wire on active rows.
    pub row_eps: Bf16Wire,
    /// `var_plus_eps = bf16_add(var_bf, eps)`.
    pub row_var_eps_add: Bf16AddWire,
    /// `inv_std = rsqrt(var_plus_eps)`.
    pub row_inv_std: RsqrtWire,
    /// Cell-domain `High`-wired `q`, `inv_std`, and `Low`-wired `gamma`, `beta`.
    pub cell_q_high: ColId,
    /// Cell-domain `High`-wired `inv_std`.
    pub cell_inv_std_high: Bf16Wire,
    /// Cell-domain `Low`-wired `gamma`.
    pub cell_gamma_low: Bf16Wire,
    /// Cell-domain `Low`-wired `beta`.
    pub cell_beta_low: Bf16Wire,
    /// Cell-domain centered residual `z = active * (m - q)`.
    pub cell_z: ColId,
    /// Cell-domain `z^2`.
    pub cell_z_sq: ColId,
    /// `z_bf = round_rne(z, mu - 150, B = 2^25 - 1)`.
    pub cell_z_round: RoundRneWire,
    /// `x_hat = bf16_mul(z_bf, inv_std)`.
    pub cell_x_hat: Bf16MulWire,
    /// `scaled = bf16_mul(x_hat, gamma)` (strict left-to-right!).
    pub cell_scaled: Bf16MulWire,
    /// `out = bf16_add(scaled, beta)`.
    pub cell_out: Bf16AddWire,
}

/// Builds the deterministic `LayerNorm` dual-domain circuit (`E03`/`E09`/`E14`).
pub fn build_layernorm_circuit(spec: &LayerNormSpec) -> Result<LayerNormCircuit, IopError> {
    spec.validate()?;
    let mut row_cs = CircuitSpec::new(spec.row_vars, 0)?;
    let mut col_cs = CircuitSpec::new(spec.d_vars, 0)?;
    let mut cell_cs = CircuitSpec::new(spec.d_vars, spec.row_vars)?;
    let row_hi = spec.row_offset + spec.real_rows;

    let row_act = row_cs.add_pub(PubColSpec::ColRange {
        lo: spec.row_offset,
        hi: row_hi,
    });
    let col_act = col_cs.add_pub(PubColSpec::ColRange {
        lo: 0,
        hi: spec.real_d,
    });
    let cell_act = cell_cs.add_pub(PubColSpec::ActiveRect {
        row_lo: spec.row_offset,
        row_hi,
        col_lo: 0,
        col_hi: spec.real_d,
    });

    // Col circuit: canonical BF16 for gamma and beta (zero-padded on lanes >= real_d).
    let g_bits = col_cs.alloc_full();
    let b_bits = col_cs.alloc_full();
    let gamma_col = add_bf16_canonical(&mut col_cs, g_bits, Some(col_act), false)?;
    let beta_col = add_bf16_canonical(&mut col_cs, b_bits, Some(col_act), false)?;

    let x_bits = cell_cs.alloc_full();
    let mut dual = DualDomainSpec {
        row_circuit: row_cs,
        col_circuit: Some(col_cs),
        cell_circuit: cell_cs,
        high_wires: Vec::new(),
        low_wires: Vec::new(),
        row_sums: Vec::new(),
    };

    let ra_spec = RowAlignmentSpec {
        row_offset: spec.row_offset,
        real_rows: spec.real_rows,
        real_cols: spec.real_d,
        row_vars: spec.row_vars,
        col_vars: spec.d_vars,
        shared_unmasked_input: spec.shared_unmasked_input,
    };
    let align = add_row_alignment_to_dual(&ra_spec, &mut dual, row_act, cell_act, x_bits)?;

    // Row circuit: mean (q, r), variance (v_int, r_v), var_bf, +eps, rsqrt.
    let row_act_e = PolyExpr::pub_col(row_act.0);
    let max_bfp24: u64 = (1u64 << 24) - 1;
    let row_q = dual.row_circuit.alloc_full();
    let row_q_shifted = dual.row_circuit.alloc_full();
    dual.row_circuit
        .add_constraint(row_act_e.one_minus().mul(&PolyExpr::fp(row_q.0)));
    dual.row_circuit.add_constraint(
        PolyExpr::fp(row_q_shifted.0)
            .sub(&row_act_e.mul(&PolyExpr::fp(row_q.0).add(&PolyExpr::const_u64(max_bfp24)))),
    );
    let row_q_bound =
        add_le_bound_check(&mut dual.row_circuit, &PolyExpr::fp(row_q_shifted.0), 2 * max_bfp24)?;

    let row_r = dual.row_circuit.alloc_full();
    dual.row_circuit
        .add_constraint(row_act_e.one_minus().mul(&PolyExpr::fp(row_r.0)));
    let row_r_bound =
        add_le_bound_check(&mut dual.row_circuit, &PolyExpr::fp(row_r.0), (spec.real_d - 1) as u64)?;

    let row_v_int = dual.row_circuit.alloc_full();
    dual.row_circuit
        .add_constraint(row_act_e.one_minus().mul(&PolyExpr::fp(row_v_int.0)));
    let row_v_bits = add_u_bits_check(&mut dual.row_circuit, &PolyExpr::fp(row_v_int.0), 50)?;

    let row_rv = dual.row_circuit.alloc_full();
    dual.row_circuit
        .add_constraint(row_act_e.one_minus().mul(&PolyExpr::fp(row_rv.0)));
    let row_rv_bound =
        add_le_bound_check(&mut dual.row_circuit, &PolyExpr::fp(row_rv.0), (spec.real_d - 1) as u64)?;

    // var_bf = round_rne(v_int, 2 * mu - 300, B = 2^50 - 1) (exp2 in [-300, 208] subset [-512, 511])
    let var_exp2 = PolyExpr::fp(align.row_mu.0)
        .scale_fp(Fp::TWO)
        .sub(&PolyExpr::const_u64(300));
    let row_var_round = add_round_rne(
        &mut dual.row_circuit,
        &PolyExpr::fp(row_v_int.0),
        &var_exp2,
        (1u64 << 50) - 1,
        Some(row_act),
        false,
    )?;
    let row_eps = add_const_bf16_wire(&mut dual.row_circuit, BF16_LN_EPS_BITS, row_act);
    let row_var_eps_add = add_bf16_add(
        &mut dual.row_circuit,
        row_var_round.out,
        row_eps,
        false,
        Some(row_act),
    )?;
    let row_inv_std = add_rsqrt(&mut dual.row_circuit, row_var_eps_add.round.out, Some(row_act))?;

    // Cross-domain wiring into cell_circuit.
    let cell_q_high = dual.cell_circuit.alloc_high();
    dual.high_wires.push(CrossDomainWire {
        cell_col: cell_q_high,
        source_col: row_q,
    });
    let cell_inv_std_high = wire_bf16_high(&mut dual, row_inv_std.round.out);
    let cell_gamma_low = wire_bf16_low(&mut dual, gamma_col.wire);
    let cell_beta_low = wire_bf16_low(&mut dual, beta_col.wire);

    // Cell circuit: z = active * (m - q), (1 - active) * z == 0, z_sq = z * z.
    let cell_z = dual.cell_circuit.alloc_full();
    let cell_z_sq = dual.cell_circuit.alloc_full();
    let cact = PolyExpr::pub_col(cell_act.0);
    dual.cell_circuit.add_constraint(cact.mul(
        &PolyExpr::fp(cell_z.0)
            .sub(&PolyExpr::fp(align.align.aligned.0))
            .add(&PolyExpr::fp(cell_q_high.0)),
    ));
    dual.cell_circuit
        .add_constraint(cact.one_minus().mul(&PolyExpr::fp(cell_z.0)));
    dual.cell_circuit.add_constraint(
        PolyExpr::fp(cell_z_sq.0).sub(&PolyExpr::fp(cell_z.0).mul(&PolyExpr::fp(cell_z.0))),
    );

    // Exact row-sum identities: sum_j m == d * q + r and sum_j z_sq == d * v_int + r_v.
    let d_fp = Fp::from_u64_reduce(spec.real_d as u64);
    dual.row_sums.push(RowSumIdentity {
        cell_col: align.align.aligned,
        rhs_row_cols: vec![(row_q, d_fp), (row_r, Fp::ONE)],
        rhs_row_pubs: Vec::new(),
    });
    dual.row_sums.push(RowSumIdentity {
        cell_col: cell_z_sq,
        rhs_row_cols: vec![(row_v_int, d_fp), (row_rv, Fp::ONE)],
        rhs_row_pubs: Vec::new(),
    });

    // Final normalization in STRICT left-to-right order: ((z_bf * inv_std) * gamma) + beta.
    let z_exp2 = PolyExpr::fp(align.cell_mu_high.0).sub(&PolyExpr::const_u64(150));
    let cell_z_round = add_round_rne(
        &mut dual.cell_circuit,
        &PolyExpr::fp(cell_z.0),
        &z_exp2,
        (1u64 << 25) - 1,
        Some(cell_act),
        false,
    )?;
    let cell_x_hat = add_bf16_mul(
        &mut dual.cell_circuit,
        cell_z_round.out,
        cell_inv_std_high,
        Some(cell_act),
    )?;
    let cell_scaled = add_bf16_mul(
        &mut dual.cell_circuit,
        cell_x_hat.round.out,
        cell_gamma_low,
        Some(cell_act),
    )?;
    let cell_out = add_bf16_add(
        &mut dual.cell_circuit,
        cell_scaled.round.out,
        cell_beta_low,
        false,
        Some(cell_act),
    )?;

    Ok(LayerNormCircuit {
        dual,
        align,
        gamma_col,
        beta_col,
        row_q,
        row_q_shifted,
        row_q_bound,
        row_r,
        row_r_bound,
        row_v_int,
        row_v_bits,
        row_rv,
        row_rv_bound,
        row_var_round,
        row_eps,
        row_var_eps_add,
        row_inv_std,
        cell_q_high,
        cell_inv_std_high,
        cell_gamma_low,
        cell_beta_low,
        cell_z,
        cell_z_sq,
        cell_z_round,
        cell_x_hat,
        cell_scaled,
        cell_out,
    })
}

/// Witness container for a proved `LayerNorm` instance.
#[derive(Debug, Clone)]
pub struct LayerNormWitness {
    /// Row-domain witness columns.
    pub row_cols: Vec<MleFp>,
    /// Col-domain (`gamma`/`beta`) witness columns.
    pub col_cols: Vec<MleFp>,
    /// Cell-domain witness columns.
    pub cell_cols: Vec<MleFp>,
    /// Auxiliary `LogUp` witnesses across all domains.
    pub aux: DualDomainAuxWitness,
    /// Dense unpadded `BF16` output `[real_rows * real_d]`.
    pub out_bits: Vec<u16>,
}

/// Proves exact `BFP24 + BF16` `LayerNorm` (`E03`/`E09`/`E14`) over dense `x_rows`
/// (`[real_rows, real_d]`), zero-padding off-window input rows.
pub fn prove_layernorm(
    spec: &LayerNormSpec,
    x_rows: &[u16],
    gamma: &[u16],
    beta: &[u16],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(DualDomainProof, LayerNormWitness), IopError> {
    spec.validate()?;
    if x_rows.len() != spec.real_rows * spec.real_d {
        return Err(IopError::DimensionMismatch(
            "prove_layernorm input slice length mismatch".into(),
        ));
    }
    let padded_rows = 1usize << spec.row_vars;
    let padded_d = 1usize << spec.d_vars;
    let mut x_full = vec![0u16; padded_rows * padded_d];
    for r in 0..spec.real_rows {
        let dst = (spec.row_offset + r) * padded_d;
        let src = r * spec.real_d;
        x_full[dst..dst + spec.real_d].copy_from_slice(&x_rows[src..src + spec.real_d]);
    }
    prove_layernorm_with_shared_input(spec, &x_full, gamma, beta, statement_binding, transcript)
}

/// Proves exact `BFP24 + BF16` `LayerNorm` over a FULL padded canonical grid `x_full`
/// (`2^(row_vars + d_vars)`). When `spec.shared_unmasked_input == true` (for `E14` `ln_f`),
/// `x_full` may carry genuine non-zero upstream rows outside `[row_offset, row_offset + real_rows)`
/// so `cell_cols[lc.align.x.wire.bits.0]` shares ONE commitment directly with Layer 11's `X^(12)`,
/// while every LayerNorm intermediate and output column is strictly zeroed off-window.
pub fn prove_layernorm_with_shared_input(
    spec: &LayerNormSpec,
    x_full: &[u16],
    gamma: &[u16],
    beta: &[u16],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(DualDomainProof, LayerNormWitness), IopError> {
    let lc = build_layernorm_circuit(spec)?;
    let padded_rows = 1usize << spec.row_vars;
    let padded_d = 1usize << spec.d_vars;
    if x_full.len() != padded_rows * padded_d
        || gamma.len() != spec.real_d
        || beta.len() != spec.real_d
    {
        return Err(IopError::DimensionMismatch(
            "prove_layernorm_with_shared_input slice length mismatch".into(),
        ));
    }
    let d_i64 = spec.real_d as i64;
    let d_i128 = spec.real_d as i128;
    let max_bfp24: i64 = (1i64 << 24) - 1;

    let mut row_wb = WitnessBuilder::for_circuit(&lc.dual.row_circuit);
    let mut col_wb = WitnessBuilder::for_circuit(lc.dual.col_circuit.as_ref().unwrap());
    let mut cell_wb = WitnessBuilder::for_circuit(&lc.dual.cell_circuit);

    // 1) Fill col_circuit (gamma, beta) and copy to cell_circuit Low wires.
    for j in 0..padded_d {
        let active = j < spec.real_d;
        let gv = if active { gamma[j] } else { 0 };
        let bv = if active { beta[j] } else { 0 };
        fill_bf16_canonical(&mut col_wb, &lc.gamma_col, j, gv)?;
        fill_bf16_canonical(&mut col_wb, &lc.beta_col, j, bv)?;
    }
    copy_bf16_wire(&col_wb, lc.gamma_col.wire, &mut cell_wb, lc.cell_gamma_low, padded_d);
    copy_bf16_wire(&col_wb, lc.beta_col.wire, &mut cell_wb, lc.cell_beta_low, padded_d);

    // 2) Fill row alignment across row_wb & cell_wb.
    let row_hi = spec.row_offset + spec.real_rows;
    let ra_spec = RowAlignmentSpec {
        row_offset: spec.row_offset,
        real_rows: spec.real_rows,
        real_cols: spec.real_d,
        row_vars: spec.row_vars,
        col_vars: spec.d_vars,
        shared_unmasked_input: spec.shared_unmasked_input,
    };
    let (mus, aligned) =
        fill_row_alignment_full(&ra_spec, &lc.align, &mut row_wb, &mut cell_wb, x_full)?;

    // 3) Fill row mean, variance, var + eps, rsqrt, and cell normalization.
    let mut inv_stds = vec![0u16; padded_rows];
    let mut qs = vec![0i64; padded_rows];
    for t in 0..padded_rows {
        let active = t >= spec.row_offset && t < row_hi;
        let (mu, q, r, v_int, rv) = if active {
            let local_r = t - spec.row_offset;
            let m_row = &aligned[local_r * spec.real_d..(local_r + 1) * spec.real_d];
            let sum_m: i64 = m_row.iter().map(|&v| i64::from(v)).sum();
            let qv = sum_m.div_euclid(d_i64);
            let rv_m = sum_m.rem_euclid(d_i64) as u64;
            let mut sum_sq: i128 = 0;
            for &mj in m_row {
                let zj = i64::from(mj) - qv;
                sum_sq += i128::from(zj) * i128::from(zj);
            }
            let vi = sum_sq.div_euclid(d_i128) as u64;
            let r_v = sum_sq.rem_euclid(d_i128) as u64;
            (mus[local_r], qv, rv_m, vi, r_v)
        } else {
            (0u8, 0i64, 0u64, 0u64, 0u64)
        };
        qs[t] = q;
        let q_fp = Fp::from_signed_i64(q)?;
        row_wb.set(lc.row_q, t, q_fp);
        cell_wb.set(lc.cell_q_high, t, q_fp);
        let q_sh = if active { (q + max_bfp24) as u64 } else { 0 };
        row_wb.set(lc.row_q_shifted, t, Fp::from_u64_reduce(q_sh));
        fill_le_bound(&mut row_wb, &lc.row_q_bound, t, q_sh)?;

        row_wb.set(lc.row_r, t, Fp::from_u64_reduce(r));
        fill_le_bound(&mut row_wb, &lc.row_r_bound, t, r)?;

        row_wb.set(lc.row_v_int, t, Fp::from_u64_reduce(v_int));
        fill_u_bits(&mut row_wb, &lc.row_v_bits, t, v_int)?;

        row_wb.set(lc.row_rv, t, Fp::from_u64_reduce(rv));
        fill_le_bound(&mut row_wb, &lc.row_rv_bound, t, rv)?;

        let var_bf = fill_round_rne(
            &mut row_wb,
            &lc.row_var_round,
            t,
            i128::from(v_int),
            2 * (i32::from(mu) - 150),
            active,
        )?;
        fill_const_bf16_wire(&mut row_wb, lc.row_eps, t, BF16_LN_EPS_BITS, active);
        let var_plus_eps = fill_bf16_add(
            &mut row_wb,
            &lc.row_var_eps_add,
            t,
            var_bf,
            if active { BF16_LN_EPS_BITS } else { 0 },
            active,
        )?;
        let inv_std = fill_rsqrt(&mut row_wb, &lc.row_inv_std, t, var_plus_eps, active)?;
        inv_stds[t] = inv_std;
    }
    copy_bf16_wire(
        &row_wb,
        lc.row_inv_std.round.out,
        &mut cell_wb,
        lc.cell_inv_std_high,
        padded_rows,
    );

    let mut out_bits = Vec::with_capacity(spec.real_rows * spec.real_d);
    for t in 0..padded_rows {
        let row_act = t >= spec.row_offset && t < row_hi;
        let mu = if row_act {
            mus[t - spec.row_offset]
        } else {
            0
        };
        let q = qs[t];
        let inv_std = inv_stds[t];
        for j in 0..padded_d {
            let idx = (t << spec.d_vars) | j;
            let active = row_act && j < spec.real_d;
            let z: i64 = if active {
                i64::from(aligned[(t - spec.row_offset) * spec.real_d + j]) - q
            } else {
                0
            };
            let z_sq: i128 = i128::from(z) * i128::from(z);
            cell_wb.set(lc.cell_z, idx, Fp::from_signed_i64(z)?);
            cell_wb.set(lc.cell_z_sq, idx, Fp::from_signed_i128(z_sq)?);

            let z_bf = fill_round_rne(
                &mut cell_wb,
                &lc.cell_z_round,
                idx,
                i128::from(z),
                i32::from(mu) - 150,
                active,
            )?;
            let x_hat = fill_bf16_mul(&mut cell_wb, &lc.cell_x_hat, idx, z_bf, inv_std, active)?;
            let gv = if j < spec.real_d { gamma[j] } else { 0 };
            let bv = if j < spec.real_d { beta[j] } else { 0 };
            let scaled = fill_bf16_mul(&mut cell_wb, &lc.cell_scaled, idx, x_hat, gv, active)?;
            let out = fill_bf16_add(&mut cell_wb, &lc.cell_out, idx, scaled, bv, active)?;
            if active {
                out_bits.push(out);
            }
        }
    }

    let row_cols = row_wb.finish()?;
    let col_cols = col_wb.finish()?;
    let cell_cols = cell_wb.finish()?;
    let commitments = DualDomainCommitments {
        row_cols: row_cols.iter().map(MleFp::digest).collect(),
        col_cols: Some(col_cols.iter().map(MleFp::digest).collect()),
        cell_cols: cell_cols.iter().map(MleFp::digest).collect(),
    };
    let (proof, aux) = prove_dual_domain(
        &lc.dual,
        &row_cols,
        Some(&col_cols),
        &cell_cols,
        &commitments,
        statement_binding,
        transcript,
    )?;
    Ok((
        proof,
        LayerNormWitness {
            row_cols,
            col_cols,
            cell_cols,
            aux,
            out_bits,
        },
    ))
}

/// Verifies a `LayerNorm` proof directly against witness columns and auxiliary witnesses.
pub fn verify_layernorm_against_witnesses(
    spec: &LayerNormSpec,
    proof: &DualDomainProof,
    witness: &LayerNormWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<DualDomainOracleClaims, IopError> {
    let lc = build_layernorm_circuit(spec)?;
    verify_dual_domain_against_witnesses(
        &lc.dual,
        proof,
        DualDomainWitnessRef {
            row_cols: &witness.row_cols,
            col_cols: Some(&witness.col_cols),
            cell_cols: &witness.cell_cols,
            aux: &witness.aux,
        },
        statement_binding,
        transcript,
    )
}

// ============================================================================
// Causal Softmax + P_q16 (`E06`)
// ============================================================================

/// Specification for causal attention Softmax + `P_q16` over `[active_len, active_len]` inside
/// `[2^t_vars, 2^t_vars]` (`1 <= active_len <= min(1024, 2^t_vars)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CausalSoftmaxSpec {
    /// Active sequence length (`s <= t < active_len` is active; `<= 1024` for `denom_int <= 2^33`).
    pub active_len: usize,
    /// Padded sequence variables (`2^t_vars >= active_len`).
    pub t_vars: usize,
}

impl CausalSoftmaxSpec {
    /// Validates shape and denominator overflow bound (`active_len <= 1024`).
    pub fn validate(&self) -> Result<(), IopError> {
        let total = self
            .t_vars
            .checked_mul(2)
            .ok_or(IopError::InvalidLength(usize::MAX))?;
        if total > MAX_MLE_VARS {
            return Err(IopError::InvalidLength(total));
        }
        if self.active_len == 0
            || self.active_len > 1024
            || self.active_len > (1usize << self.t_vars)
        {
            return Err(IopError::DimensionMismatch(
                "CausalSoftmaxSpec active_len outside 1..=min(1024, 2^t_vars)".into(),
            ));
        }
        Ok(())
    }
}

/// Deterministic causal Softmax + `P_q16` circuit handles (`E06`).
#[derive(Debug, Clone)]
pub struct CausalSoftmaxCircuit {
    /// Coupled row + cell dual-domain circuit spec.
    pub dual: DualDomainSpec,
    /// Row-domain canonical `row_max[t]` (with `ord_key`).
    pub row_max: Bf16DecompWire,
    /// Row-domain integer denominator `denom_int[t] = sum_{s <= t} e_tilde[t, s]`.
    pub row_denom_int: ColId,
    /// `denom_bf = round_rne(denom_int, -23, B = 2^33)`.
    pub row_denom_round: RoundRneWire,
    /// `inv_denom = recip(denom_bf)`.
    pub row_inv_denom: RecipWire,
    /// Cell-domain `High`-wired `row_max` and `ord(row_max)`.
    pub cell_row_max_high: Bf16Wire,
    /// Cell-domain `High`-wired `ord(row_max)`.
    pub cell_row_max_ord_high: ColId,
    /// Cell-domain `High`-wired `inv_denom`.
    pub cell_inv_denom_high: Bf16Wire,
    /// Cell-domain canonical scores `S[t, s]` (with `ord_key`, zero off-triangle).
    pub cell_scores: Bf16DecompWire,
    /// Cell-domain causal max attainment selector `sel[t, s]` (zero off-triangle).
    pub cell_sel: ColId,
    /// `ord_diff = I_causal * (ord(row_max) - ord(S))` in `[0, 65535]`.
    pub cell_ord_diff: ColId,
    /// 16-bit range check for `ord_diff`.
    pub cell_ord_diff_bits: UBitsWire,
    /// `d = bf16_sub(S, row_max)` gated by `I_causal`.
    pub cell_sub: Bf16AddWire,
    /// `e_bf = exp_nonpos(d)` gated by `I_causal`.
    pub cell_exp: ExpNonposWire,
    /// `e_tilde = align(e_bf, 127)` gated by `I_causal` (zero off-triangle).
    pub cell_e_tilde: AlignElemWire,
    /// `P = bf16_mul(e_bf, inv_denom)` gated by `I_causal` (zero off-triangle).
    pub cell_prob: Bf16MulWire,
    /// `I_causal * (0x3F80 - P.bits)` in `[0, 65535]` proving `P <= 1.0`.
    pub cell_p_le_one: ColId,
    /// 16-bit range check for `p_le_one`.
    pub cell_p_le_one_bits: UBitsWire,
    /// `p_m24 = align(P, 127)` gated by `I_causal`.
    pub cell_p_align: AlignElemWire,
    /// Fixed `Q16` probability `p_q16 = p_m24 >> 7 in [0, 65536]` (zero off-triangle!).
    pub cell_p_q16: ColId,
    /// Range check `p_q16 in [0, 65536]`.
    pub cell_p_q16_bound: LeBoundWire,
    /// Remainder `p_rem7 = p_m24 & 127 in [0, 128)`.
    pub cell_p_rem7: ColId,
    /// Range check `p_rem7 in [0, 128)`.
    pub cell_p_rem7_bits: UBitsWire,
}

/// Builds the deterministic causal Softmax + `P_q16` circuit (`E06`), enforcing explicit
/// `(1 - I_causal) * w == 0` closure on ALL FOUR of `P`, `P_q16`, `e_tilde`, and `sel`.
pub fn build_causal_softmax_circuit(
    spec: &CausalSoftmaxSpec,
) -> Result<CausalSoftmaxCircuit, IopError> {
    spec.validate()?;
    let mut row_cs = CircuitSpec::new(spec.t_vars, 0)?;
    let mut cell_cs = CircuitSpec::new(spec.t_vars, spec.t_vars)?;

    let row_act = row_cs.add_pub(PubColSpec::ColRange {
        lo: 0,
        hi: spec.active_len,
    });
    let causal_pub = cell_cs.add_pub(PubColSpec::CausalTriangle {
        active_len: spec.active_len,
    });

    // Row circuit: row_max (canonical BF16 + ord), denom_int, denom_bf, inv_denom.
    let rm_bits = row_cs.alloc_full();
    let row_max = add_bf16_canonical(&mut row_cs, rm_bits, Some(row_act), true)?;
    let row_denom_int = row_cs.alloc_full();
    row_cs.add_constraint(
        PolyExpr::pub_col(row_act.0)
            .one_minus()
            .mul(&PolyExpr::fp(row_denom_int.0)),
    );
    let row_denom_round = add_round_rne(
        &mut row_cs,
        &PolyExpr::fp(row_denom_int.0),
        &PolyExpr::const_i64(-23),
        1u64 << 33,
        Some(row_act),
        false,
    )?;
    let row_inv_denom = add_recip(&mut row_cs, row_denom_round.out, Some(row_act))?;

    let mut dual = DualDomainSpec {
        row_circuit: row_cs,
        col_circuit: None,
        cell_circuit: cell_cs,
        high_wires: Vec::new(),
        low_wires: Vec::new(),
        row_sums: Vec::new(),
    };

    // Wire row_max, ord(row_max), and inv_denom into cell_circuit as High columns.
    let cell_row_max_high = wire_bf16_high(&mut dual, row_max.wire);
    let cell_row_max_ord_high = dual.cell_circuit.alloc_high();
    dual.high_wires.push(CrossDomainWire {
        cell_col: cell_row_max_ord_high,
        source_col: row_max.ord.unwrap(),
    });
    let cell_inv_denom_high = wire_bf16_high(&mut dual, row_inv_denom.round.out);

    // Cell circuit: S[t, s], sel[t, s], ord_diff, d = S - row_max, exp_nonpos, e_tilde, P, P_q16.
    let s_bits = dual.cell_circuit.alloc_full();
    let cell_scores =
        add_bf16_canonical(&mut dual.cell_circuit, s_bits, Some(causal_pub), true)?;

    let ic = PolyExpr::pub_col(causal_pub.0);
    let not_ic = ic.one_minus();

    let cell_sel = dual.cell_circuit.alloc_full();
    dual.cell_circuit.add_bool(cell_sel);
    // Off-triangle closure #1: (1 - I_causal) * sel == 0.
    dual.cell_circuit
        .add_constraint(not_ic.mul(&PolyExpr::fp(cell_sel.0)));
    // Causal attainment: sel * (row_max - S) == 0.
    dual.cell_circuit.add_constraint(
        PolyExpr::fp(cell_sel.0).mul(
            &PolyExpr::fp(cell_row_max_high.bits.0).sub(&PolyExpr::fp(cell_scores.wire.bits.0)),
        ),
    );
    // Causal upper bound: ord_diff = I_causal * (ord(row_max) - ord(S)) in [0, 65535].
    let cell_ord_diff = dual.cell_circuit.alloc_full();
    dual.cell_circuit.add_constraint(
        PolyExpr::fp(cell_ord_diff.0).sub(
            &ic.mul(
                &PolyExpr::fp(cell_row_max_ord_high.0)
                    .sub(&PolyExpr::fp(cell_scores.ord.unwrap().0)),
            ),
        ),
    );
    let cell_ord_diff_bits =
        add_u_bits_check(&mut dual.cell_circuit, &PolyExpr::fp(cell_ord_diff.0), 16)?;

    // d = S - row_max (gated by I_causal), e_bf = exp_nonpos(d) (gated by I_causal).
    let cell_sub = add_bf16_add(
        &mut dual.cell_circuit,
        cell_scores.wire,
        cell_row_max_high,
        true,
        Some(causal_pub),
    )?;
    let cell_exp = add_exp_nonpos(&mut dual.cell_circuit, cell_sub.round.out, Some(causal_pub))?;

    // e_tilde = align(e_bf, 127) gated by I_causal; off-triangle closure #2: (1 - I_causal) * e_tilde == 0.
    let cell_e_tilde = add_align_elem(
        &mut dual.cell_circuit,
        cell_exp.out,
        &PolyExpr::const_u64(127),
        Some(causal_pub),
    )?;
    dual.cell_circuit
        .add_constraint(not_ic.mul(&PolyExpr::fp(cell_e_tilde.aligned.0)));

    // P = bf16_mul(e_bf, inv_denom) gated by I_causal; off-triangle closure #3: (1 - I_causal) * P == 0.
    let cell_prob = add_bf16_mul(
        &mut dual.cell_circuit,
        cell_exp.out,
        cell_inv_denom_high,
        Some(causal_pub),
    )?;
    dual.cell_circuit
        .add_constraint(not_ic.mul(&PolyExpr::fp(cell_prob.round.out.bits.0)));

    // Bound 0 <= P <= 1.0 on I_causal.
    dual.cell_circuit
        .add_constraint(ic.mul(&PolyExpr::fp(cell_prob.round.out.sign.0)));
    let cell_p_le_one = dual.cell_circuit.alloc_full();
    dual.cell_circuit.add_constraint(
        PolyExpr::fp(cell_p_le_one.0).sub(
            &ic.mul(
                &PolyExpr::const_u64(u64::from(BF16_ONE_BITS))
                    .sub(&PolyExpr::fp(cell_prob.round.out.bits.0)),
            ),
        ),
    );
    let cell_p_le_one_bits =
        add_u_bits_check(&mut dual.cell_circuit, &PolyExpr::fp(cell_p_le_one.0), 16)?;

    // P_q16 = align(P, 127) >> 7; off-triangle closure #4: (1 - I_causal) * P_q16 == 0.
    let cell_p_align = add_align_elem(
        &mut dual.cell_circuit,
        cell_prob.round.out,
        &PolyExpr::const_u64(127),
        Some(causal_pub),
    )?;
    let cell_p_q16 = dual.cell_circuit.alloc_full();
    let cell_p_q16_bound =
        add_le_bound_check(&mut dual.cell_circuit, &PolyExpr::fp(cell_p_q16.0), 65_536)?;
    let cell_p_rem7 = dual.cell_circuit.alloc_full();
    let cell_p_rem7_bits =
        add_u_bits_check(&mut dual.cell_circuit, &PolyExpr::fp(cell_p_rem7.0), 7)?;
    dual.cell_circuit.add_constraint(
        PolyExpr::fp(cell_p_align.aligned.0)
            .sub(&PolyExpr::fp(cell_p_q16.0).scale_fp(Fp::from_u64_reduce(128)))
            .sub(&PolyExpr::fp(cell_p_rem7.0)),
    );
    dual.cell_circuit
        .add_constraint(not_ic.mul(&PolyExpr::fp(cell_p_q16.0)));

    // Row-sum identities: sum_s sel[t, s] == I_row[t] and sum_s e_tilde[t, s] == denom_int[t].
    dual.row_sums.push(RowSumIdentity {
        cell_col: cell_sel,
        rhs_row_cols: Vec::new(),
        rhs_row_pubs: vec![(
            PubColSpec::ColRange {
                lo: 0,
                hi: spec.active_len,
            },
            Fp::ONE,
        )],
    });
    dual.row_sums.push(RowSumIdentity {
        cell_col: cell_e_tilde.aligned,
        rhs_row_cols: vec![(row_denom_int, Fp::ONE)],
        rhs_row_pubs: Vec::new(),
    });

    Ok(CausalSoftmaxCircuit {
        dual,
        row_max,
        row_denom_int,
        row_denom_round,
        row_inv_denom,
        cell_row_max_high,
        cell_row_max_ord_high,
        cell_inv_denom_high,
        cell_scores,
        cell_sel,
        cell_ord_diff,
        cell_ord_diff_bits,
        cell_sub,
        cell_exp,
        cell_e_tilde,
        cell_prob,
        cell_p_le_one,
        cell_p_le_one_bits,
        cell_p_align,
        cell_p_q16,
        cell_p_q16_bound,
        cell_p_rem7,
        cell_p_rem7_bits,
    })
}

/// Witness container for a proved `CausalSoftmax` instance (`E06`).
#[derive(Debug, Clone)]
pub struct CausalSoftmaxWitness {
    /// Row-domain witness columns.
    pub row_cols: Vec<MleFp>,
    /// Cell-domain witness columns.
    pub cell_cols: Vec<MleFp>,
    /// Auxiliary `LogUp` witnesses.
    pub aux: DualDomainAuxWitness,
    /// Full `[active_len, active_len]` probabilities `P` (zero for `s > t`).
    pub probs_bf16: Vec<u16>,
    /// Full `[active_len, active_len]` `P_q16` integers in `[0, 65536]` (zero for `s > t`).
    pub probs_q16: Vec<i64>,
}

/// Proves causal Softmax + `P_q16` (`E06`) over `scores_bf16` (`[active_len * active_len]`,
/// entries for `s > t` ignored and zero-enforced).
pub fn prove_causal_softmax(
    spec: &CausalSoftmaxSpec,
    scores_bf16: &[u16],
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<(DualDomainProof, CausalSoftmaxWitness), IopError> {
    let sc = build_causal_softmax_circuit(spec)?;
    if scores_bf16.len() != spec.active_len * spec.active_len {
        return Err(IopError::DimensionMismatch(
            "prove_causal_softmax scores length mismatch".into(),
        ));
    }

    let padded = 1usize << spec.t_vars;
    let mut row_wb = WitnessBuilder::for_circuit(&sc.dual.row_circuit);
    let mut cell_wb = WitnessBuilder::for_circuit(&sc.dual.cell_circuit);

    // 1) Precompute per-row row_max, sel_idx, denom_int, denom_bf, inv_denom.
    let mut row_maxs = vec![0u16; padded];
    let mut sel_idxs = vec![0usize; padded];
    let mut inv_denoms = vec![0u16; padded];

    for t in 0..padded {
        let active = t < spec.active_len;
        if active {
            let mut best = scores_bf16[t * spec.active_len];
            let mut best_s = 0usize;
            if !bf16_is_canonical(best) {
                return Err(IopError::DimensionMismatch(format!(
                    "non-canonical score at ({t}, 0): 0x{best:04X}"
                )));
            }
            for s in 1..=t {
                let v = scores_bf16[t * spec.active_len + s];
                if !bf16_is_canonical(v) {
                    return Err(IopError::DimensionMismatch(format!(
                        "non-canonical score at ({t}, {s}): 0x{v:04X}"
                    )));
                }
                if bf16_ord_key(v) > bf16_ord_key(best) {
                    best = v;
                    best_s = s;
                }
            }
            row_maxs[t] = best;
            sel_idxs[t] = best_s;
            let mut denom_int: i64 = 0;
            for s in 0..=t {
                let v = scores_bf16[t * spec.active_len + s];
                let d = bf16_sub_bits(v, best)?;
                let eb = eval_exp_nonpos_bf16_bits(d)?;
                denom_int += i64::from(bf16_align_to_mu(eb, 127));
            }
            fill_bf16_canonical(&mut row_wb, &sc.row_max, t, best)?;
            row_wb.set(sc.row_denom_int, t, Fp::from_u64_reduce(denom_int as u64));
            let denom_bf = fill_round_rne(
                &mut row_wb,
                &sc.row_denom_round,
                t,
                i128::from(denom_int),
                -23,
                true,
            )?;
            let inv_d = fill_recip(&mut row_wb, &sc.row_inv_denom, t, denom_bf, true)?;
            inv_denoms[t] = inv_d;
        } else {
            fill_bf16_canonical(&mut row_wb, &sc.row_max, t, 0)?;
            row_wb.set(sc.row_denom_int, t, Fp::ZERO);
            let _ = fill_round_rne(&mut row_wb, &sc.row_denom_round, t, 0, -23, false)?;
            let _ = fill_recip(&mut row_wb, &sc.row_inv_denom, t, 0, false)?;
        }
    }
    copy_bf16_wire(
        &row_wb,
        sc.row_max.wire,
        &mut cell_wb,
        sc.cell_row_max_high,
        padded,
    );
    for t in 0..padded {
        cell_wb.set(
            sc.cell_row_max_ord_high,
            t,
            row_wb.get(sc.row_max.ord.unwrap(), t),
        );
    }
    copy_bf16_wire(
        &row_wb,
        sc.row_inv_denom.round.out,
        &mut cell_wb,
        sc.cell_inv_denom_high,
        padded,
    );

    // 2) Fill cell_circuit over [padded, padded].
    let mut probs_bf16 = vec![0u16; spec.active_len * spec.active_len];
    let mut probs_q16 = vec![0i64; spec.active_len * spec.active_len];
    for t in 0..padded {
        let rm = row_maxs[t];
        let inv_d = inv_denoms[t];
        for s in 0..padded {
            let idx = (t << spec.t_vars) | s;
            let active = t < spec.active_len && s <= t;
            let score = if active {
                scores_bf16[t * spec.active_len + s]
            } else {
                0
            };
            fill_bf16_canonical(&mut cell_wb, &sc.cell_scores, idx, score)?;
            let is_sel = u64::from(active && s == sel_idxs[t]);
            cell_wb.set(sc.cell_sel, idx, Fp::from_u64_reduce(is_sel));

            let ord_diff = if active {
                u64::from(bf16_ord_key(rm) - bf16_ord_key(score))
            } else {
                0
            };
            cell_wb.set(sc.cell_ord_diff, idx, Fp::from_u64_reduce(ord_diff));
            fill_u_bits(&mut cell_wb, &sc.cell_ord_diff_bits, idx, ord_diff)?;

            let d_bits = fill_bf16_add(&mut cell_wb, &sc.cell_sub, idx, score, rm, active)?;
            let e_bits = fill_exp_nonpos(&mut cell_wb, &sc.cell_exp, idx, d_bits, active)?;
            let _ = fill_align_elem(&mut cell_wb, &sc.cell_e_tilde, idx, e_bits, 127, active)?;
            let p_bits = fill_bf16_mul(&mut cell_wb, &sc.cell_prob, idx, e_bits, inv_d, active)?;

            let p_le_one = if active {
                if p_bits > BF16_ONE_BITS || (p_bits & 0x8000) != 0 {
                    return Err(IopError::DimensionMismatch(format!(
                        "softmax prob out of [0, 1]: 0x{p_bits:04X}"
                    )));
                }
                u64::from(BF16_ONE_BITS - p_bits)
            } else {
                0
            };
            cell_wb.set(sc.cell_p_le_one, idx, Fp::from_u64_reduce(p_le_one));
            fill_u_bits(&mut cell_wb, &sc.cell_p_le_one_bits, idx, p_le_one)?;

            let p_m24 = fill_align_elem(&mut cell_wb, &sc.cell_p_align, idx, p_bits, 127, active)?;
            let pq = (p_m24 >> 7) as u64;
            let pr = (p_m24 & 0x7F) as u64;
            cell_wb.set(sc.cell_p_q16, idx, Fp::from_u64_reduce(pq));
            fill_le_bound(&mut cell_wb, &sc.cell_p_q16_bound, idx, pq)?;
            cell_wb.set(sc.cell_p_rem7, idx, Fp::from_u64_reduce(pr));
            fill_u_bits(&mut cell_wb, &sc.cell_p_rem7_bits, idx, pr)?;

            if active {
                probs_bf16[t * spec.active_len + s] = p_bits;
                probs_q16[t * spec.active_len + s] = pq as i64;
            }
        }
    }

    let row_cols = row_wb.finish()?;
    let cell_cols = cell_wb.finish()?;
    let commitments = DualDomainCommitments {
        row_cols: row_cols.iter().map(MleFp::digest).collect(),
        col_cols: None,
        cell_cols: cell_cols.iter().map(MleFp::digest).collect(),
    };
    let (proof, aux) = prove_dual_domain(
        &sc.dual,
        &row_cols,
        None,
        &cell_cols,
        &commitments,
        statement_binding,
        transcript,
    )?;
    Ok((
        proof,
        CausalSoftmaxWitness {
            row_cols,
            cell_cols,
            aux,
            probs_bf16,
            probs_q16,
        },
    ))
}

/// Verifies a `CausalSoftmax` proof directly against witness columns and auxiliary witnesses.
pub fn verify_causal_softmax_against_witnesses(
    spec: &CausalSoftmaxSpec,
    proof: &DualDomainProof,
    witness: &CausalSoftmaxWitness,
    statement_binding: &[u8],
    transcript: &mut impl Transcript,
) -> Result<DualDomainOracleClaims, IopError> {
    let sc = build_causal_softmax_circuit(spec)?;
    verify_dual_domain_against_witnesses(
        &sc.dual,
        proof,
        DualDomainWitnessRef {
            row_cols: &witness.row_cols,
            col_cols: None,
            cell_cols: &witness.cell_cols,
            aux: &witness.aux,
        },
        statement_binding,
        transcript,
    )
}

/// Reference exact `LayerNorm` on one row (pure integer, matching `gpt2-model::layernorm_row`).
pub fn eval_layernorm_row_bits(
    x: &[u16],
    gamma: &[u16],
    beta: &[u16],
) -> Result<Vec<u16>, IopError> {
    let d = x.len();
    if d == 0 || d > 8_191 || gamma.len() != d || beta.len() != d {
        return Err(IopError::DimensionMismatch("invalid layernorm row dims".into()));
    }
    for (j, &b) in x.iter().enumerate() {
        if !bf16_is_canonical(b) {
            return Err(IopError::DimensionMismatch(format!(
                "eval_layernorm_row_bits non-canonical x[{j}]: 0x{b:04X}"
            )));
        }
    }
    for (j, &b) in gamma.iter().enumerate() {
        if !bf16_is_canonical(b) {
            return Err(IopError::DimensionMismatch(format!(
                "eval_layernorm_row_bits non-canonical gamma[{j}]: 0x{b:04X}"
            )));
        }
    }
    for (j, &b) in beta.iter().enumerate() {
        if !bf16_is_canonical(b) {
            return Err(IopError::DimensionMismatch(format!(
                "eval_layernorm_row_bits non-canonical beta[{j}]: 0x{b:04X}"
            )));
        }
    }
    let mu = x.iter().map(|&b| ((b >> 7) & 0xFF) as u8).max().unwrap_or(0);
    let m: Vec<i32> = x.iter().map(|&b| bf16_align_to_mu(b, mu)).collect();
    let sum_m: i64 = m.iter().map(|&v| i64::from(v)).sum();
    let q = sum_m.div_euclid(d as i64);
    let mut z = Vec::with_capacity(d);
    let mut sum_sq: i128 = 0;
    for &mj in &m {
        let zj = i64::from(mj) - q;
        z.push(zj);
        sum_sq += i128::from(zj) * i128::from(zj);
    }
    let v_int = sum_sq.div_euclid(d as i128);
    let mu_i32 = i32::from(mu);
    let var_bf = if v_int == 0 {
        0
    } else {
        bf16_round_rne_i128(v_int, 2 * (mu_i32 - 150))?
    };
    let var_plus_eps = bf16_add_bits(var_bf, BF16_LN_EPS_BITS)?;
    let inv_std = eval_rsqrt_bf16_bits(var_plus_eps)?;
    let mut out = Vec::with_capacity(d);
    for j in 0..d {
        let z_bf = if z[j] == 0 {
            0
        } else {
            bf16_round_rne_i128(i128::from(z[j]), mu_i32 - 150)?
        };
        let x_hat = bf16_mul_bits(z_bf, inv_std)?;
        let scaled = bf16_mul_bits(x_hat, gamma[j])?;
        out.push(bf16_add_bits(scaled, beta[j])?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::{
        ZeroCheckCommitments, check_circuit_witness_locally, compute_logup_multiplicities,
        forge_logup_propagating_lie, forge_zerocheck_propagating_lie, prove_circuit,
        prove_zerocheck, verify_circuit_against_witnesses, verify_dual_domain,
        verify_logup_against_oracles, verify_zerocheck_against_witnesses,
    };
    use crate::field::Fp3;
    use crate::sumcheck::Blake3Transcript;

    #[test]
    fn rsqrt_recip_exp_gelu_and_vq20_verify_exact_and_reject_domain_and_table_cheats() {
        let spec = UnaryOpSpec {
            num_vars: 4,
            active_len: 10,
        };

        // 1) rsqrt & recip (including 1.0, 2.0, min normal 0x0080, 2^126 = 0x7E80, max finite 0x7F7F).
        let pos_vals: [u16; 10] = [
            0x3F80, 0x4000, 0x0080, 0x7E80, 0x7F7F, 0x3728, 0x3F81, 0x4049, 0x3E80, 0x453C,
        ];
        let mut pt = Blake3Transcript::new(b"rsqrt");
        let (rp, rcols, raux, rout) = prove_rsqrt(&spec, &pos_vals, b"rsq", &mut pt).unwrap();
        for (i, &x) in pos_vals.iter().enumerate() {
            assert_eq!(rout[i], eval_rsqrt_bf16_bits(x).unwrap());
        }
        let mut vt = Blake3Transcript::new(b"rsqrt");
        let _ = verify_rsqrt_against_witnesses(&spec, &rp, &rcols, &raux, b"rsq", &mut vt).unwrap();
        // Confirm documented inactive-lane lookup defaults on padded lane 15:
        // rsqrt_exp row 0 gives is_odd=1 => rsqrt_coeffs segment 8 (c0=189_812_469), output=0!
        let rsq_c = build_rsqrt_circuit(&spec).unwrap();
        assert_eq!(rcols[rsq_c.op.seg.0].evals()[15], Fp::from_u64_reduce(8));
        assert_eq!(rcols[rsq_c.op.coeffs[0].0].evals()[15], Fp::from_u64_reduce(189_812_469));
        assert_eq!(rcols[rsq_c.op.round.out.bits.0].evals()[15], Fp::ZERO);

        let mut pt2 = Blake3Transcript::new(b"recip");
        let (qp, qcols, qaux, qout) = prove_recip(&spec, &pos_vals, b"rec", &mut pt2).unwrap();
        for (i, &x) in pos_vals.iter().enumerate() {
            assert_eq!(qout[i], eval_recip_bf16_bits(x).unwrap());
        }
        assert_eq!(qout[3], 0x0080); // recip(2^126) == 2^-126 exact!
        assert_eq!(qout[2], 0x7E80); // recip(2^-126) == 2^126 exact!
        let mut vt2 = Blake3Transcript::new(b"recip");
        let _ = verify_recip_against_witnesses(&spec, &qp, &qcols, &qaux, b"rec", &mut vt2).unwrap();

        // Domain rejection on <= 0 for rsqrt and recip.
        let mut pt_bad = Blake3Transcript::new(b"rsq-bad");
        assert!(prove_rsqrt(&UnaryOpSpec { num_vars: 1, active_len: 1 }, &[0x0000], b"b", &mut pt_bad).is_err());
        let mut pt_bad2 = Blake3Transcript::new(b"rec-bad");
        assert!(prove_recip(&UnaryOpSpec { num_vars: 1, active_len: 1 }, &[0xBF80], b"b", &mut pt_bad2).is_err());

        // 2) exp_nonpos covering ALL branches: 0.0, tiny |d| < 2^-17 (e < 110), boundary e=110,
        //    in-range (-0.5, -1.0, -10.0, -87.5 = e=133,f=47), cutoff -88.0 (e=133,f=48), huge -1000.0.
        let exp_vals: [u16; 10] = [
            0x0000, // 0 -> 1.0
            0xB680, // e=109 < 110 -> 1.0
            0xB700, // e=110 -> poly
            0xBF00, // -0.5 -> poly
            0xBF80, // -1.0 -> poly
            0xC120, // -10.0 -> poly
            0xC2AF, // -87.5 (e=133, frac=47) -> poly
            0xC2B0, // -88.0 (e=133, frac=48) -> 0.0
            0xC47A, // -1000.0 (e > 133) -> 0.0
            0xFF7F, // -max_finite -> 0.0
        ];
        let mut pt3 = Blake3Transcript::new(b"exp");
        let (ep, ecols, eaux, eout) = prove_exp_nonpos(&spec, &exp_vals, b"exp", &mut pt3).unwrap();
        for (i, &d) in exp_vals.iter().enumerate() {
            assert_eq!(eout[i], eval_exp_nonpos_bf16_bits(d).unwrap(), "exp idx {i}");
        }
        assert_eq!(eout[0], BF16_ONE_BITS);
        assert_eq!(eout[1], BF16_ONE_BITS);
        assert_eq!(eout[7], 0);
        assert_eq!(eout[8], 0);
        let mut vt3 = Blake3Transcript::new(b"exp");
        let _ = verify_exp_nonpos_against_witnesses(&spec, &ep, &ecols, &eaux, b"exp", &mut vt3)
            .unwrap();
        // Positive input rejected:
        let mut pt_ep = Blake3Transcript::new(b"exp-pos");
        assert!(prove_exp_nonpos(&UnaryOpSpec { num_vars: 1, active_len: 1 }, &[0x3F80], b"b", &mut pt_ep).is_err());

        // 3) gelu_new covering ALL branches: 0.0, -4.0, -100.0, +4.0, +100.0, lshift, rshift, tiny -2^-125 (0x8100).
        let gelu_vals: [u16; 10] = [
            0x0000, // 0.0
            0xC080, // -4.0 -> 0.0
            0xC2C8, // -100.0 -> 0.0
            0x4080, // +4.0 -> +4.0
            0x42C8, // +100.0 -> +100.0
            0x3F80, // +1.0 (lshift)
            0xBF80, // -1.0 (lshift)
            0x3D80, // +0.0625 (rshift e=123)
            0xBA80, // -2^-10 (e=117 rshift)
            0x8100, // -2^-125 (e <= 116, exact match with poly.rs = -2^-126 = 0x8080)
        ];
        let mut pt4 = Blake3Transcript::new(b"gelu");
        let (gp, gcols, gaux, gout) = prove_gelu_new(&spec, &gelu_vals, b"gelu", &mut pt4).unwrap();
        for (i, &x) in gelu_vals.iter().enumerate() {
            assert_eq!(gout[i], eval_gelu_new_bf16_bits(x).unwrap(), "gelu idx {i}");
        }
        assert_eq!(gout[9], 0x8080); // matches M1 poly.rs bit-for-bit!
        let mut vt4 = Blake3Transcript::new(b"gelu");
        let _ = verify_gelu_new_against_witnesses(&spec, &gp, &gcols, &gaux, b"gelu", &mut vt4)
            .unwrap();
        // Confirm documented inactive-lane lookup default on padded lane 15:
        // en_poly = 0 => idx = 0, u = 0, c0 = 304_180_661, output = 0!
        let gelu_c = build_gelu_new_circuit(&spec).unwrap();
        assert_eq!(gcols[gelu_c.op.idx.0].evals()[15], Fp::ZERO);
        assert_eq!(gcols[gelu_c.op.u.0].evals()[15], Fp::ZERO);
        assert_eq!(gcols[gelu_c.op.coeffs[0].0].evals()[15], Fp::from_u64_reduce(304_180_661));
        assert_eq!(gcols[gelu_c.op.out.bits.0].evals()[15], Fp::ZERO);

        // 4) V_q20 covering all 3 branches (<= 106, 107..=113, 114..=141) + rejecting e_V = 142!
        let v_vals: [u16; 10] = [
            0x0000, // 0 -> 0
            0x3500, // e=106 -> 0
            0x3580, // e=107 -> rshift >> 7
            0x3880, // e=113 -> rshift >> 1
            0x3900, // e=114 -> lshift << 0
            0x3F80, // 1.0 -> 2^20
            0xBF80, // -1.0 -> -2^20
            0x4680, // e=141, frac=0 (+16384.0) -> max valid exp
            0xC6FF, // e=141, frac=127 (-32640.0) -> max negative valid
            0x46FF, // e=141, frac=127 (+32640.0) -> max positive valid
        ];
        let mut pt5 = Blake3Transcript::new(b"vq20");
        let (vp, vcols, vaux, vout) = prove_v_q20(&spec, &v_vals, b"vq", &mut pt5).unwrap();
        for (i, &v) in v_vals.iter().enumerate() {
            assert_eq!(vout[i], eval_v_q20(v).unwrap(), "vq20 idx {i}");
        }
        let mut vt5 = Blake3Transcript::new(b"vq20");
        let _ = verify_v_q20_against_witnesses(&spec, &vp, &vcols, &vaux, b"vq", &mut vt5).unwrap();

        // e_V = 142 (0x4700 = 32768.0) MUST be rejected!
        let mut pt_vbad = Blake3Transcript::new(b"vq20-bad");
        assert!(prove_v_q20(&UnaryOpSpec { num_vars: 1, active_len: 1 }, &[0x4700], b"vq", &mut pt_vbad).is_err());
    }

    #[test]
    fn layernorm_exact_parity_and_cheating_prover_rejections() {
        // 3 rows x 5 cols inside 4 x 8 hypercube (includes all-zero row, outlier row, negative row).
        let spec = LayerNormSpec {
            row_offset: 0,
            real_rows: 3,
            real_d: 5,
            row_vars: 2,
            d_vars: 3,
            shared_unmasked_input: false,
        };
        let x_rows: Vec<u16> = vec![
            0x453C, 0x3F80, 0xBF80, 0x3D80, 0x0000, // outlier 3008.0 + normal + tiny + 0
            0x0000, 0x0000, 0x0000, 0x0000, 0x0000, // all-zero row (tests modular d*q+r trap!)
            0xC040, 0x3F81, 0xC000, 0x3E80, 0x40A0, // mixed values
        ];
        let gamma: [u16; 5] = [0x3F81, 0x3FA0, 0xBF80, 0x4010, 0x3E99];
        let beta: [u16; 5] = [0x3E00, 0xBE40, 0x0000, 0x3F00, 0xBF10];

        let mut pt = Blake3Transcript::new(b"ln-test");
        let (proof, wit) =
            prove_layernorm(&spec, &x_rows, &gamma, &beta, b"ln-e03", &mut pt).unwrap();
        for t in 0..3 {
            let expected = eval_layernorm_row_bits(&x_rows[t * 5..(t + 1) * 5], &gamma, &beta).unwrap();
            assert_eq!(&wit.out_bits[t * 5..(t + 1) * 5], expected.as_slice(), "row {t}");
        }
        let mut vt = Blake3Transcript::new(b"ln-test");
        let _ = verify_layernorm_against_witnesses(&spec, &proof, &wit, b"ln-e03", &mut vt).unwrap();

        // Cheat 1 (verifier-level, mutation-switch test): modular wraparound on all-zero row 1!
        // Set q = -1/5 mod p (so 5*q + 1 == 0 mod p!), r = 1, AND update row_q_shifted, slack,
        // and ALL byte limbs + top_shift consistently so EVERY ZeroCheck constraint in row_circuit
        // (and RowSum(m) == 5*q + r) PASSES identically!
        // Then confirm:
        //   (a) With LogUp OFF: honest ZeroCheck prover succeeds & verifier ACCEPTS!
        //   (b) With LogUp ON: compute_logup_multiplicities rejects AND forged LogUp proof is
        //       REJECTED by verify_logup_against_oracles with FinalEvalMismatch!
        let lc = build_layernorm_circuit(&spec).unwrap();
        let inv5 = Fp::from_u64_reduce(5).inv().unwrap();
        let fake_q = Fp::ZERO - inv5; // 5 * fake_q + 1 == 0 mod p!
        let max_bfp24 = Fp::from_u64_reduce((1u64 << 24) - 1);
        let fake_q_sh = fake_q + max_bfp24;
        let fake_q_slack = Fp::from_u64_reduce(2 * ((1u64 << 24) - 1)) - fake_q_sh;
        let mut bad_row_cols = wit.row_cols.clone();
        let mut set_row_col = |cid: ColId, val: Fp| {
            let mut ev = bad_row_cols[cid.0].evals().to_vec();
            ev[1] = val;
            bad_row_cols[cid.0] = MleFp::new(ev).unwrap();
        };
        set_row_col(lc.row_q, fake_q);
        set_row_col(lc.row_q_shifted, fake_q_sh);
        set_row_col(lc.row_q_bound.val_bits.limbs[0], fake_q_sh);
        for &limb in &lc.row_q_bound.val_bits.limbs[1..] {
            set_row_col(limb, Fp::ZERO);
        }
        if let Some(ts) = lc.row_q_bound.val_bits.top_shift {
            let rem = lc.row_q_bound.val_bits.width_bits % 8;
            set_row_col(ts, Fp::from_u64_reduce(256 - (1u64 << rem)));
        }
        let q_slack_col = lc.row_q_bound.slack_col.unwrap();
        let q_slack_bits = lc.row_q_bound.slack_bits.as_ref().unwrap();
        set_row_col(q_slack_col, fake_q_slack);
        set_row_col(q_slack_bits.limbs[0], fake_q_slack);
        for &limb in &q_slack_bits.limbs[1..] {
            set_row_col(limb, Fp::ZERO);
        }
        if let Some(ts) = q_slack_bits.top_shift {
            let rem = q_slack_bits.width_bits % 8;
            set_row_col(ts, Fp::from_u64_reduce(256 - (1u64 << rem)));
        }
        // Update r = 1 and its in-range [0, 4] byte bound honestly.
        set_row_col(lc.row_r, Fp::ONE);
        set_row_col(lc.row_r_bound.val_bits.limbs[0], Fp::ONE);
        set_row_col(lc.row_r_bound.slack_col.unwrap(), Fp::from_u64_reduce(1 + (255 - 4)));

        // (a) Mutation switch OFF (ZeroCheck only): passes cleanly!
        let r_zc_spec = lc.dual.row_circuit.zerocheck_spec();
        let r_zc_com = ZeroCheckCommitments::from_witnesses(&bad_row_cols, &[]);
        let mut zpt = Blake3Transcript::new(b"ln-wrap-zc-pass");
        let zproof = prove_zerocheck(&r_zc_spec, &bad_row_cols, &[], &r_zc_com, b"wrap", &mut zpt).unwrap();
        let mut zvt = Blake3Transcript::new(b"ln-wrap-zc-pass");
        let _ = verify_zerocheck_against_witnesses(&r_zc_spec, &zproof, &bad_row_cols, &[], b"wrap", &mut zvt)
            .unwrap();
        // Also verify RowSum(m) == 5*q + r holds identically on row 1!
        assert_eq!(Fp::from_u64_reduce(5) * fake_q + Fp::ONE, Fp::ZERO);

        // (b) Mutation switch ON (byte-table LogUp enabled): rejects both honest multiplicities
        //     and a forged LogUp proof honestly committed to bad_row_cols!
        let (_, byte_lu_spec, byte_q_ids) = lc
            .dual
            .row_circuit
            .logup_groups()
            .into_iter()
            .find(|(_, lu, _)| lu.table.name == "byte_u8")
            .unwrap();
        let bad_q_mles: Vec<Vec<MleFp>> = byte_q_ids
            .iter()
            .map(|ids| ids.iter().map(|c| bad_row_cols[c.0].clone()).collect())
            .collect();
        assert!(compute_logup_multiplicities(&byte_lu_spec, &bad_q_mles).is_err());
        let fake_m = wit.aux.row_aux.logups[0].multiplicity.clone();
        let mut lpt = Blake3Transcript::new(b"ln-wrap-lu-forge");
        let (lproof, lwit) =
            forge_logup_propagating_lie(&byte_lu_spec, &bad_q_mles, fake_m, b"wrap-lu", &mut lpt);
        let mut lvt = Blake3Transcript::new(b"ln-wrap-lu-forge");
        assert_eq!(
            verify_logup_against_oracles(&byte_lu_spec, &lproof, &bad_q_mles, &lwit, b"wrap-lu", &mut lvt),
            Err(IopError::FinalEvalMismatch)
        );

        // Cheat 2 (verifier-level): tamper output cell (row 2, col 0) by 1 ULP (as if re-associating
        // bf16_mul(z_bf, bf16_mul(inv_std, gamma)) instead of left-to-right)!
        let mut bad_cell_cols = wit.cell_cols.clone();
        let mut out_ev = bad_cell_cols[lc.cell_out.round.out.bits.0].evals().to_vec();
        out_ev[2 << spec.d_vars] += Fp::ONE;
        bad_cell_cols[lc.cell_out.round.out.bits.0] = MleFp::new(out_ev).unwrap();
        let c_zc_spec = lc.dual.cell_circuit.zerocheck_spec();
        let c_zc_com = ZeroCheckCommitments::from_witnesses(&bad_cell_cols, &[]);
        let mut fpt2 = Blake3Transcript::new(b"ln-assoc-cheat");
        let fzc2 = forge_zerocheck_propagating_lie(&c_zc_spec, &bad_cell_cols, &[], &c_zc_com, b"assoc", &mut fpt2);
        let mut fvt2 = Blake3Transcript::new(b"ln-assoc-cheat");
        assert_eq!(
            verify_zerocheck_against_witnesses(&c_zc_spec, &fzc2, &bad_cell_cols, &[], b"assoc", &mut fvt2),
            Err(IopError::FinalEvalMismatch)
        );
    }

    #[test]
    fn cheat_layernorm_drop_col_aux() {
        // Regression test for CRITICAL-SOUNDNESS: dropping aux.col_aux (or substituting an honest
        // col proof under forged col commitments where gamma.sig == 0) MUST be rejected!
        let spec = LayerNormSpec {
            row_offset: 0,
            real_rows: 1,
            real_d: 2,
            row_vars: 1,
            d_vars: 1,
            shared_unmasked_input: false,
        };
        let x_rows = [0x3F80u16, 0x4000u16];
        let gamma = [0x3F80u16, 0x3F80u16];
        let beta = [0x3E00u16, 0xBE00u16];
        let lc = build_layernorm_circuit(&spec).unwrap();
        let mut pt = Blake3Transcript::new(b"ln-drop-col");
        let (_, honest) = prove_layernorm(&spec, &x_rows, &gamma, &beta, b"ln", &mut pt).unwrap();

        // 1) Forge col_cols: zero gamma_col.wire.sig while leaving gamma.bits == 0x3F80 intact!
        let mut forged_col = honest.col_cols.clone();
        forged_col[lc.gamma_col.wire.sig.0] = MleFp::new(vec![Fp::ZERO; 2]).unwrap();

        // 2) Refill cell_cols consistently with gamma.sig = 0 so cell_circuit is 100% satisfied
        //    with forged output `out == beta` instead of `x_hat * gamma + beta`!
        let mut cell_wb = WitnessBuilder::for_circuit(&lc.dual.cell_circuit);
        for (i, mle) in honest.cell_cols.iter().enumerate() {
            cell_wb.set_col(ColId(i), mle.evals().to_vec()).unwrap();
        }
        cell_wb
            .set_col(lc.cell_gamma_low.sig, vec![Fp::ZERO; 2])
            .unwrap();
        for t in 0..2usize {
            for (j, &b_val) in beta.iter().enumerate() {
                let idx = (t << spec.d_vars) | j;
                let active = t == 0;
                // prod_mag = 0, signed_prod = 0, round_rne(0) -> scaled = 0!
                let sa = cell_wb.get(lc.cell_x_hat.round.out.sign, idx).as_canonical_u64();
                let sb = cell_wb.get(lc.cell_gamma_low.sign, j).as_canonical_u64();
                let ea = cell_wb.get(lc.cell_x_hat.round.out.exp, idx).as_canonical_u64() as i32;
                let eb = cell_wb.get(lc.cell_gamma_low.exp, j).as_canonical_u64() as i32;
                cell_wb.set(lc.cell_scaled.sign_p, idx, Fp::from_u64_reduce(sa ^ sb));
                cell_wb.set(lc.cell_scaled.prod_mag, idx, Fp::ZERO);
                cell_wb.set(lc.cell_scaled.signed_prod, idx, Fp::ZERO);
                let scaled = fill_round_rne(&mut cell_wb, &lc.cell_scaled.round, idx, 0, ea + eb - 268, active)
                    .unwrap();
                assert_eq!(scaled, 0);
                let _ = fill_bf16_add(&mut cell_wb, &lc.cell_out, idx, 0, b_val, active).unwrap();
            }
        }
        let forged_cell = cell_wb.finish().unwrap();

        // 3) Construct a forged DualDomainProof running honest row & cell proofs, and running
        //    prove_circuit on HONEST col_cols under FORGED col commitments!
        let row_coms: Vec<[u8; 32]> = honest.row_cols.iter().map(MleFp::digest).collect();
        let forged_col_coms: Vec<[u8; 32]> = forged_col.iter().map(MleFp::digest).collect();
        let forged_cell_coms: Vec<[u8; 32]> = forged_cell.iter().map(MleFp::digest).collect();
        let mut ftr = Blake3Transcript::new(b"ln-drop-col");
        ftr.absorb_bytes(b"dd_domain", b"dual-domain-iop-v1");
        ftr.absorb_bytes(b"dd_spec_digest", &lc.dual.digest());
        ftr.absorb_u64(b"dd_row_vars", lc.dual.row_circuit.low_vars as u64);
        ftr.absorb_u64(b"dd_col_vars", lc.dual.cell_circuit.low_vars as u64);
        ftr.absorb_u64(b"dd_n_row_sums", lc.dual.row_sums.len() as u64);
        ftr.absorb_bytes(b"dd_binding", b"ln");
        for c in &row_coms {
            ftr.absorb_bytes(b"dd_com_row", c);
        }
        for c in &forged_col_coms {
            ftr.absorb_bytes(b"dd_com_col", c);
        }
        for c in &forged_cell_coms {
            ftr.absorb_bytes(b"dd_com_cell", c);
        }
        let (row_proof, row_aux) = prove_circuit(
            &lc.dual.row_circuit,
            &honest.row_cols,
            &row_coms,
            b"dd-row",
            &mut ftr,
        )
        .unwrap();
        let (col_proof, honest_col_aux) = prove_circuit(
            lc.dual.col_circuit.as_ref().unwrap(),
            &honest.col_cols,
            &forged_col_coms,
            b"dd-col",
            &mut ftr,
        )
        .unwrap();
        let (cell_proof, cell_aux) = prove_circuit(
            &lc.dual.cell_circuit,
            &forged_cell,
            &forged_cell_coms,
            b"dd-cell",
            &mut ftr,
        )
        .unwrap();
        let r_row_sum: Vec<Fp3> = (0..lc.dual.row_circuit.low_vars)
            .map(|_| ftr.squeeze_fp3(b"dd_r_row_sum"))
            .collect();
        let half_col = vec![Fp3::from_base(Fp::INV_TWO); lc.dual.cell_circuit.low_vars];
        let mut cell_pt = Vec::new();
        cell_pt.extend_from_slice(&half_col);
        cell_pt.extend_from_slice(&r_row_sum);
        let mut rs_cell = Vec::new();
        let mut rs_rhs = Vec::new();
        for rs in &lc.dual.row_sums {
            let ce = forged_cell[rs.cell_col.0].eval(&cell_pt).unwrap();
            ftr.absorb_fp3(b"dd_rs_cell", ce);
            rs_cell.push(ce);
            let mut re_vec = Vec::new();
            for &(rc, _) in &rs.rhs_row_cols {
                let re = honest.row_cols[rc.0].eval(&r_row_sum).unwrap();
                ftr.absorb_fp3(b"dd_rs_rhs", re);
                re_vec.push(re);
            }
            rs_rhs.push(re_vec);
        }
        let forged_proof = DualDomainProof {
            row_proof,
            col_proof: Some(col_proof),
            cell_proof,
            row_sum_cell_half_evals: rs_cell,
            row_sum_rhs_evals: rs_rhs,
        };

        // Confirm the forged proof genuinely passes bare verify_dual_domain (showing why
        // verify_layernorm_against_witnesses MUST never skip col_aux / col_claims discharge!).
        let forged_coms = DualDomainCommitments {
            row_cols: row_coms,
            col_cols: Some(forged_col_coms),
            cell_cols: forged_cell_coms,
        };
        let mut vt_bare = Blake3Transcript::new(b"ln-drop-col");
        let _ = verify_dual_domain(&lc.dual, &forged_proof, &forged_coms, b"ln", &mut vt_bare)
            .unwrap();

        // Case A: Prover drops col_aux = None -> MUST fail with DimensionMismatch!
        let wit_drop = LayerNormWitness {
            row_cols: honest.row_cols.clone(),
            col_cols: forged_col.clone(),
            cell_cols: forged_cell.clone(),
            aux: DualDomainAuxWitness {
                row_aux: row_aux.clone(),
                col_aux: None,
                cell_aux: cell_aux.clone(),
            },
            out_bits: beta.to_vec(),
        };
        let mut vt_drop = Blake3Transcript::new(b"ln-drop-col");
        assert!(matches!(
            verify_layernorm_against_witnesses(&spec, &forged_proof, &wit_drop, b"ln", &mut vt_drop),
            Err(IopError::DimensionMismatch(_))
        ));

        // Case B: Prover supplies honest_col_aux alongside forged_col -> MUST fail with FinalEvalMismatch!
        let wit_with_aux = LayerNormWitness {
            row_cols: honest.row_cols,
            col_cols: forged_col,
            cell_cols: forged_cell,
            aux: DualDomainAuxWitness {
                row_aux,
                col_aux: Some(honest_col_aux),
                cell_aux,
            },
            out_bits: beta.to_vec(),
        };
        let mut vt_with = Blake3Transcript::new(b"ln-drop-col");
        assert_eq!(
            verify_layernorm_against_witnesses(&spec, &forged_proof, &wit_with_aux, b"ln", &mut vt_with),
            Err(IopError::FinalEvalMismatch)
        );
    }

    #[test]
    fn layernorm_e14_shifted_window_511_to_1022() {
        // Exercises the exact GPT-2 E14 prediction window: row_offset = 511, real_rows = 512
        // inside row_vars = 10 (rows 511..=1022 active; 0..=510 and 1023 strictly zero-padded!).
        let spec = LayerNormSpec {
            row_offset: 511,
            real_rows: 512,
            real_d: 4,
            row_vars: 10,
            d_vars: 2,
            shared_unmasked_input: false,
        };
        let gamma: [u16; 4] = [0x3F81, 0x3FA0, 0xBF80, 0x4010];
        let beta: [u16; 4] = [0x3E00, 0xBE40, 0x0000, 0x3F00];
        let mut x_rows = Vec::with_capacity(512 * 4);
        for r in 0..512usize {
            let base = [0x3F80u16, 0x4000, 0xBF80, 0x3E80];
            for c in 0..4usize {
                x_rows.push(base[(r + c) % 4]);
            }
        }
        let mut pt = Blake3Transcript::new(b"ln-e14-511");
        let (proof, wit) = prove_layernorm(&spec, &x_rows, &gamma, &beta, b"e14", &mut pt).unwrap();
        let lc = build_layernorm_circuit(&spec).unwrap();

        // Check exact bit parity on all 512 rows, including boundaries 511, 512, 1022!
        for r in 0..512usize {
            let exp = eval_layernorm_row_bits(&x_rows[r * 4..(r + 1) * 4], &gamma, &beta).unwrap();
            assert_eq!(&wit.out_bits[r * 4..(r + 1) * 4], exp.as_slice(), "row {}", 511 + r);
        }
        // Check boundary rows 510 (inactive) and 1023 (inactive) are zeroed in payloads & outputs!
        for inactive_row in [0usize, 510, 1023] {
            assert_eq!(wit.row_cols[lc.align.row_mu.0].evals()[inactive_row], Fp::ZERO);
            assert_eq!(wit.row_cols[lc.row_q.0].evals()[inactive_row], Fp::ZERO);
            assert_eq!(wit.row_cols[lc.row_r.0].evals()[inactive_row], Fp::ZERO);
            assert_eq!(wit.row_cols[lc.row_v_int.0].evals()[inactive_row], Fp::ZERO);
            for j in 0..4usize {
                let idx = (inactive_row << spec.d_vars) | j;
                assert_eq!(wit.cell_cols[lc.cell_out.round.out.bits.0].evals()[idx], Fp::ZERO);
                assert_eq!(wit.cell_cols[lc.cell_z.0].evals()[idx], Fp::ZERO);
                assert_eq!(wit.cell_cols[lc.align.is_max.0].evals()[idx], Fp::ZERO);
            }
        }
        // Check active boundary rows 511, 512, 1022 carry exact non-zero mu and output bits!
        for active_row in [511usize, 512, 1022] {
            assert_ne!(wit.row_cols[lc.align.row_mu.0].evals()[active_row], Fp::ZERO);
            let local_r = active_row - 511;
            for j in 0..4usize {
                let idx = (active_row << spec.d_vars) | j;
                assert_eq!(
                    wit.cell_cols[lc.cell_out.round.out.bits.0].evals()[idx],
                    Fp::from_u64_reduce(u64::from(wit.out_bits[local_r * 4 + j]))
                );
            }
        }
        let mut vt = Blake3Transcript::new(b"ln-e14-511");
        let _ = verify_layernorm_against_witnesses(&spec, &proof, &wit, b"e14", &mut vt).unwrap();

        // Tampering inactive boundary row 510 or row 1023 MUST fail verifier ZeroCheck!
        let r_zc_spec = lc.dual.row_circuit.zerocheck_spec();
        for bad_row in [510usize, 1023] {
            let mut bad_rows = wit.row_cols.clone();
            let mut mu_ev = bad_rows[lc.align.row_mu.0].evals().to_vec();
            mu_ev[bad_row] = Fp::from_u64_reduce(127);
            bad_rows[lc.align.row_mu.0] = MleFp::new(mu_ev).unwrap();
            let r_com = ZeroCheckCommitments::from_witnesses(&bad_rows, &[]);
            let mut fpt = Blake3Transcript::new(b"e14-pad-cheat");
            let fzc = forge_zerocheck_propagating_lie(&r_zc_spec, &bad_rows, &[], &r_com, b"pad", &mut fpt);
            let mut fvt = Blake3Transcript::new(b"e14-pad-cheat");
            assert_eq!(
                verify_zerocheck_against_witnesses(&r_zc_spec, &fzc, &bad_rows, &[], b"pad", &mut fvt),
                Err(IopError::FinalEvalMismatch)
            );
        }
    }

    #[test]
    fn layernorm_reference_rejects_non_canonical_constant_rows() {
        let valid_g = [0x3F80u16; 4];
        let valid_b = [0x0000u16; 4];
        for bad in [0x7F80u16, 0xFF80, 0x7FC0, 0x8000, 0x0001, 0x8001] {
            assert!(
                eval_layernorm_row_bits(&[bad; 4], &valid_g, &valid_b).is_err(),
                "eval_layernorm_row_bits accepted constant non-canonical x=0x{bad:04X}"
            );
            assert!(
                eval_layernorm_row_bits(&[0x3F80; 4], &[bad; 4], &valid_b).is_err(),
                "eval_layernorm_row_bits accepted non-canonical gamma=0x{bad:04X}"
            );
            assert!(
                eval_layernorm_row_bits(&[0x3F80; 4], &valid_g, &[bad; 4]).is_err(),
                "eval_layernorm_row_bits accepted non-canonical beta=0x{bad:04X}"
            );
        }
    }

    #[test]
    fn cheat_softmax_active_len_swap() {
        // E16 regression: swapping active_len with identical arbitrary statement_binding MUST
        // change DualDomainSpec::digest(), diverge the very first squeezed challenge, and reject!
        let spec4 = CausalSoftmaxSpec {
            active_len: 4,
            t_vars: 3,
        };
        let spec5 = CausalSoftmaxSpec {
            active_len: 5,
            t_vars: 3,
        };
        let sc4 = build_causal_softmax_circuit(&spec4).unwrap();
        let sc5 = build_causal_softmax_circuit(&spec5).unwrap();
        assert_ne!(sc4.dual.digest(), sc5.dual.digest());

        let scores4 = vec![0x3F80u16; 16];
        let mut pt = Blake3Transcript::new(b"e16-swap");
        let (proof4, wit4) = prove_causal_softmax(&spec4, &scores4, b"same-binding", &mut pt).unwrap();

        // Direct witness verification under swapped active_len = 5 MUST fail (divergent challenges)!
        let mut vt5 = Blake3Transcript::new(b"e16-swap");
        assert!(verify_causal_softmax_against_witnesses(&spec5, &proof4, &wit4, b"same-binding", &mut vt5).is_err());

        // Confirm the very first challenge squeezed under spec4 vs spec5 differs even with
        // IDENTICAL commitments and IDENTICAL statement_binding!
        let coms = DualDomainCommitments {
            row_cols: wit4.row_cols.iter().map(MleFp::digest).collect(),
            col_cols: None,
            cell_cols: wit4.cell_cols.iter().map(MleFp::digest).collect(),
        };
        let mut vt4 = Blake3Transcript::new(b"e16-swap");
        let claims4 = verify_dual_domain(&sc4.dual, &proof4, &coms, b"same-binding", &mut vt4).unwrap();
        let mut vt5_iop = Blake3Transcript::new(b"e16-swap");
        let res5 = verify_dual_domain(&sc5.dual, &proof4, &coms, b"same-binding", &mut vt5_iop);
        assert!(res5.is_err());
        let _ = claims4;
    }

    #[test]
    fn exhaustive_all_162562_nonlinear_circuit_witnesses_satisfy_constraints_and_logups() {
        // Exercises the ACTUAL M3 nonlinear circuits (ZeroCheck polynomials + every LogUp table!)
        // across ALL 162,562 valid canonical BF16 inputs:
        //   32,512 rsqrt + 32,512 recip + 32,513 exp_nonpos + 65,025 gelu_new = 162,562!
        const BATCH: usize = 4096;
        const NUM_VARS: usize = 12;

        let mut pos_inputs = Vec::with_capacity(32_512);
        let mut nonpos_inputs = Vec::with_capacity(32_513);
        let mut all_inputs = Vec::with_capacity(65_025);
        for bits in 0u16..=u16::MAX {
            if !bf16_is_canonical(bits) {
                continue;
            }
            all_inputs.push(bits);
            if bits != 0 && (bits >> 15) == 0 {
                pos_inputs.push(bits);
            }
            if bits == 0 || (bits >> 15) != 0 {
                nonpos_inputs.push(bits);
            }
        }
        assert_eq!(pos_inputs.len(), 32_512);
        assert_eq!(nonpos_inputs.len(), 32_513);
        assert_eq!(all_inputs.len(), 65_025);

        let mut total_checked = 0usize;

        // 1) rsqrt (32,512 inputs)
        for chunk in pos_inputs.chunks(BATCH) {
            let spec = UnaryOpSpec {
                num_vars: NUM_VARS,
                active_len: chunk.len(),
            };
            let rc = build_rsqrt_circuit(&spec).unwrap();
            let mut wb = WitnessBuilder::for_circuit(&rc.circuit);
            for idx in 0..BATCH {
                let active = idx < chunk.len();
                let x = if active { chunk[idx] } else { 0 };
                fill_bf16_canonical(&mut wb, &rc.input, idx, x).unwrap();
                let out = fill_rsqrt(&mut wb, &rc.op, idx, x, active).unwrap();
                if active {
                    assert_eq!(out, eval_rsqrt_bf16_bits(x).unwrap());
                } else {
                    assert_eq!(out, 0);
                }
            }
            let cols = wb.finish().unwrap();
            for (idx, &x) in chunk.iter().enumerate() {
                assert_eq!(
                    cols[rc.op.round.out.bits.0].evals()[idx],
                    Fp::from_u64_reduce(u64::from(eval_rsqrt_bf16_bits(x).unwrap()))
                );
            }
            check_circuit_witness_locally(&rc.circuit, &cols).unwrap();
            total_checked += chunk.len();
        }

        // 2) recip (32,512 inputs)
        for chunk in pos_inputs.chunks(BATCH) {
            let spec = UnaryOpSpec {
                num_vars: NUM_VARS,
                active_len: chunk.len(),
            };
            let rc = build_recip_circuit(&spec).unwrap();
            let mut wb = WitnessBuilder::for_circuit(&rc.circuit);
            for idx in 0..BATCH {
                let active = idx < chunk.len();
                let x = if active { chunk[idx] } else { 0 };
                fill_bf16_canonical(&mut wb, &rc.input, idx, x).unwrap();
                let out = fill_recip(&mut wb, &rc.op, idx, x, active).unwrap();
                if active {
                    assert_eq!(out, eval_recip_bf16_bits(x).unwrap());
                } else {
                    assert_eq!(out, 0);
                }
            }
            let cols = wb.finish().unwrap();
            for (idx, &x) in chunk.iter().enumerate() {
                assert_eq!(
                    cols[rc.op.round.out.bits.0].evals()[idx],
                    Fp::from_u64_reduce(u64::from(eval_recip_bf16_bits(x).unwrap()))
                );
            }
            check_circuit_witness_locally(&rc.circuit, &cols).unwrap();
            total_checked += chunk.len();
        }

        // 3) exp_nonpos (32,513 inputs)
        for chunk in nonpos_inputs.chunks(BATCH) {
            let spec = UnaryOpSpec {
                num_vars: NUM_VARS,
                active_len: chunk.len(),
            };
            let ec = build_exp_nonpos_circuit(&spec).unwrap();
            let mut wb = WitnessBuilder::for_circuit(&ec.circuit);
            for idx in 0..BATCH {
                let active = idx < chunk.len();
                let x = if active { chunk[idx] } else { 0 };
                fill_bf16_canonical(&mut wb, &ec.input, idx, x).unwrap();
                let out = fill_exp_nonpos(&mut wb, &ec.op, idx, x, active).unwrap();
                if active {
                    assert_eq!(out, eval_exp_nonpos_bf16_bits(x).unwrap());
                } else {
                    assert_eq!(out, 0);
                }
            }
            let cols = wb.finish().unwrap();
            for (idx, &x) in chunk.iter().enumerate() {
                assert_eq!(
                    cols[ec.op.out.bits.0].evals()[idx],
                    Fp::from_u64_reduce(u64::from(eval_exp_nonpos_bf16_bits(x).unwrap()))
                );
            }
            check_circuit_witness_locally(&ec.circuit, &cols).unwrap();
            total_checked += chunk.len();
        }

        // 4) gelu_new (65,025 inputs)
        for chunk in all_inputs.chunks(BATCH) {
            let spec = UnaryOpSpec {
                num_vars: NUM_VARS,
                active_len: chunk.len(),
            };
            let gc = build_gelu_new_circuit(&spec).unwrap();
            let mut wb = WitnessBuilder::for_circuit(&gc.circuit);
            for idx in 0..BATCH {
                let active = idx < chunk.len();
                let x = if active { chunk[idx] } else { 0 };
                fill_bf16_canonical(&mut wb, &gc.input, idx, x).unwrap();
                let out = fill_gelu_new(&mut wb, &gc.op, idx, x, active).unwrap();
                if active {
                    assert_eq!(out, eval_gelu_new_bf16_bits(x).unwrap());
                } else {
                    assert_eq!(out, 0);
                }
            }
            let cols = wb.finish().unwrap();
            for (idx, &x) in chunk.iter().enumerate() {
                assert_eq!(
                    cols[gc.op.out.bits.0].evals()[idx],
                    Fp::from_u64_reduce(u64::from(eval_gelu_new_bf16_bits(x).unwrap()))
                );
            }
            check_circuit_witness_locally(&gc.circuit, &cols).unwrap();
            total_checked += chunk.len();
        }

        assert_eq!(total_checked, 162_562);
    }

    #[test]
    fn layernorm_e14_direct_shared_x12_input_zeroes_outputs_and_preserves_commitment() {
        // E14 direct-sharing contract: Layer 11's full residual X^(12) is genuinely non-zero on
        // rows 0..511 and active on rows 511..1023 (zero-padded at t=1023). With
        // `shared_unmasked_input: true`, ln_f directly shares ONE commitment with X^(12) without
        // masking X^(12), while strictly zeroing EVERY LayerNorm intermediate and output outside
        // [511, 1023)!
        let spec = LayerNormSpec {
            row_offset: 511,
            real_rows: 512,
            real_d: 4,
            row_vars: 10,
            d_vars: 2,
            shared_unmasked_input: true,
        };
        let gamma: [u16; 4] = [0x3F81, 0x3FA0, 0xBF80, 0x4010];
        let beta: [u16; 4] = [0x3E00, 0xBE40, 0x0000, 0x3F00];
        let mut x12_full = vec![0u16; 1024 * 4];
        for t in 0..1023usize {
            let pat = [0x4000u16, 0x3F80, 0xBF80, 0x3E80];
            for j in 0..4usize {
                x12_full[t * 4 + j] = pat[(t + j) % 4];
            }
        }
        assert_ne!(x12_full[510 * 4], 0);
        assert_eq!(x12_full[1023 * 4], 0);

        let lc = build_layernorm_circuit(&spec).unwrap();
        let mut pt = Blake3Transcript::new(b"e14-shared-x12");
        let (proof, wit) = prove_layernorm_with_shared_input(
            &spec,
            &x12_full,
            &gamma,
            &beta,
            b"e14-shared",
            &mut pt,
        )
        .unwrap();

        let x12_mle = MleFp::new(
            x12_full
                .iter()
                .map(|&v| Fp::from_u64_reduce(u64::from(v)))
                .collect(),
        )
        .unwrap();
        assert_eq!(wit.cell_cols[lc.align.x.wire.bits.0].digest(), x12_mle.digest());

        for r in 0..512usize {
            let t = 511 + r;
            let exp = eval_layernorm_row_bits(&x12_full[t * 4..(t + 1) * 4], &gamma, &beta).unwrap();
            assert_eq!(&wit.out_bits[r * 4..(r + 1) * 4], exp.as_slice());
        }
        for off_row in [0usize, 510, 1023] {
            assert_eq!(wit.row_cols[lc.align.row_mu.0].evals()[off_row], Fp::ZERO);
            assert_eq!(wit.row_cols[lc.row_q.0].evals()[off_row], Fp::ZERO);
            for j in 0..4usize {
                let idx = (off_row << 2) | j;
                assert_eq!(wit.cell_cols[lc.align.align.aligned.0].evals()[idx], Fp::ZERO);
                assert_eq!(wit.cell_cols[lc.cell_z.0].evals()[idx], Fp::ZERO);
                assert_eq!(wit.cell_cols[lc.cell_out.round.out.bits.0].evals()[idx], Fp::ZERO);
            }
        }
        let mut vt = Blake3Transcript::new(b"e14-shared-x12");
        let _ = verify_layernorm_against_witnesses(&spec, &proof, &wit, b"e14-shared", &mut vt)
            .unwrap();

        // Tampering output at off-window row 510 (where X^(12) is non-zero!) MUST still fail!
        let mut bad_cells = wit.cell_cols.clone();
        let mut out_ev = bad_cells[lc.cell_out.round.out.bits.0].evals().to_vec();
        out_ev[510 << 2] = Fp::from_u64_reduce(0x3F80);
        bad_cells[lc.cell_out.round.out.bits.0] = MleFp::new(out_ev).unwrap();
        let c_zc = lc.dual.cell_circuit.zerocheck_spec();
        let c_com = ZeroCheckCommitments::from_witnesses(&bad_cells, &[]);
        let mut fpt = Blake3Transcript::new(b"e14-shared-cheat");
        let fzc = forge_zerocheck_propagating_lie(&c_zc, &bad_cells, &[], &c_com, b"ch", &mut fpt);
        let mut fvt = Blake3Transcript::new(b"e14-shared-cheat");
        assert_eq!(
            verify_zerocheck_against_witnesses(&c_zc, &fzc, &bad_cells, &[], b"ch", &mut fvt),
            Err(IopError::FinalEvalMismatch)
        );
    }

    #[test]
    fn causal_softmax_exact_parity_and_cheat_future_p_q16_mass() {
        // 5 active tokens inside 8x8 hypercube (row 0 has 1 key, row 4 has 5 keys, rows 5..8 padded).
        let spec = CausalSoftmaxSpec {
            active_len: 5,
            t_vars: 3,
        };
        // Intentionally put HUGE positive scores in future positions s > t to ensure they are
        // completely ignored and zeroed!
        let mut scores = vec![0x7F00u16; 25];
        let causal_vals: [[u16; 5]; 5] = [
            [0xC000, 0, 0, 0, 0],                   // row 0: single negative score -2.0 -> P = [1.0]
            [0xBF80, 0xBF80, 0, 0, 0],              // row 1: tie (-1.0, -1.0) -> P = [0.5, 0.5]
            [0xC2C8, 0x3F80, 0x4000, 0, 0],         // row 2: -100.0 (exp->0), 1.0, 2.0
            [0x0000, 0x0000, 0x0000, 0x0000, 0],    // row 3: all zeros -> uniform 0.25
            [0x4120, 0x4120, 0xC120, 0x3F80, 0xBF80], // row 4: tie max +10.0, +10.0, -10.0, 1.0, -1.0
        ];
        for t in 0..5 {
            for s in 0..=t {
                scores[t * 5 + s] = causal_vals[t][s];
            }
        }

        let mut pt = Blake3Transcript::new(b"sm-test");
        let (proof, wit) = prove_causal_softmax(&spec, &scores, b"sm-e06", &mut pt).unwrap();
        // Check row 0: P[0, 0] = 1.0 (0x3F80), P_q16[0, 0] = 65536, future P_q16[0, s>0] == 0!
        assert_eq!(wit.probs_bf16[0], BF16_ONE_BITS);
        assert_eq!(wit.probs_q16[0], 65_536);
        for s in 1..5 {
            assert_eq!(wit.probs_bf16[s], 0);
            assert_eq!(wit.probs_q16[s], 0);
        }
        // Check row 1: P[1, 0] = P[1, 1] = 0.5 (0x3F00), P_q16 = 32768!
        assert_eq!(wit.probs_bf16[5], 0x3F00);
        assert_eq!(wit.probs_bf16[6], 0x3F00);
        assert_eq!(wit.probs_q16[5], 32_768);
        assert_eq!(wit.probs_q16[6], 32_768);

        let mut vt = Blake3Transcript::new(b"sm-test");
        let _ = verify_causal_softmax_against_witnesses(&spec, &proof, &wit, b"sm-e06", &mut vt)
            .unwrap();

        // Mandatory E06/E17 cheat test with mutation switch: `cheat_future_p_q16_mass`!
        // Put non-zero probability mass `P_q16[0, 1] = 1` in future position (t=0, s=1 > t)
        // AND update ALL coupled `cell_p_q16_bound` range-check columns honestly (so ZERO byte
        // LogUp / range-check constraints trip!).
        let sc = build_causal_softmax_circuit(&spec).unwrap();
        let mut cell_wb = WitnessBuilder::for_circuit(&sc.dual.cell_circuit);
        for (i, mle) in wit.cell_cols.iter().enumerate() {
            cell_wb.set_col(ColId(i), mle.evals().to_vec()).unwrap();
        }
        cell_wb.set(sc.cell_p_q16, 1, Fp::ONE); // (t=0, s=1) is strictly off-triangle!
        fill_le_bound(&mut cell_wb, &sc.cell_p_q16_bound, 1, 1).unwrap();
        let bad_cells = cell_wb.finish().unwrap();

        // 1) Full circuit: genuine propagating-lie ZeroCheck forge MUST be rejected!
        let c_zc_spec = sc.dual.cell_circuit.zerocheck_spec();
        let c_zc_com = ZeroCheckCommitments::from_witnesses(&bad_cells, &[]);
        let mut fpt = Blake3Transcript::new(b"sm-future-mass");
        let fzc = forge_zerocheck_propagating_lie(&c_zc_spec, &bad_cells, &[], &c_zc_com, b"future", &mut fpt);
        let mut fvt = Blake3Transcript::new(b"sm-future-mass");
        assert_eq!(
            verify_zerocheck_against_witnesses(&c_zc_spec, &fzc, &bad_cells, &[], b"future", &mut fvt),
            Err(IopError::FinalEvalMismatch)
        );

        // 2) Defense-in-depth mutation switch: removing ONLY the explicit `(1 - I_causal) * P_q16 == 0`
        //    constraint still catches the lie via `p_align.aligned - 128 * P_q16 - p_rem7 == 0`;
        //    removing BOTH final P_q16 causal-binding constraints lets the EXACT same forged witness
        //    PASS full `prove_circuit` + `verify_circuit_against_witnesses` (proving NO other
        //    constraint or LogUp was accidentally causing the rejection!).
        let mut mut_circ = sc.dual.cell_circuit.clone();
        mut_circ.constraints.pop(); // drop `(1 - I_causal) * P_q16 == 0`
        let m1_zc = mut_circ.zerocheck_spec();
        let mut fpt_m1 = Blake3Transcript::new(b"sm-future-m1");
        let fzc_m1 = forge_zerocheck_propagating_lie(&m1_zc, &bad_cells, &[], &c_zc_com, b"m1", &mut fpt_m1);
        let mut fvt_m1 = Blake3Transcript::new(b"sm-future-m1");
        assert_eq!(
            verify_zerocheck_against_witnesses(&m1_zc, &fzc_m1, &bad_cells, &[], b"m1", &mut fvt_m1),
            Err(IopError::FinalEvalMismatch)
        );
        mut_circ.constraints.pop(); // also drop `p_align.aligned - 128 * P_q16 - p_rem7 == 0`
        let bad_cell_coms: Vec<[u8; 32]> = bad_cells.iter().map(MleFp::digest).collect();
        let mut m2_pt = Blake3Transcript::new(b"sm-future-m2");
        let (m2_proof, m2_aux) =
            prove_circuit(&mut_circ, &bad_cells, &bad_cell_coms, b"m2", &mut m2_pt).unwrap();
        let mut m2_vt = Blake3Transcript::new(b"sm-future-m2");
        let _ = verify_circuit_against_witnesses(&mut_circ, &m2_proof, &bad_cells, &m2_aux, b"m2", &mut m2_vt)
            .unwrap();
    }
}

