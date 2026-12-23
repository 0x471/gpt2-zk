//! Pure-integer bit-sliced degree-3 Chebyshev piecewise polynomial evaluators for
//! `rsqrt`, `recip`, `exp`, and `gelu_new`.
//!
//! Zero floating-point arithmetic is used inside these evaluators so that M3's Goldilocks
//! sumcheck constraints match this reference engine bit-for-bit.

use crate::bf16::{Bf16, NumericError, round_scaled_i128_to_bf16};

const Q_MANT: i32 = 28;
const Q_EXP: i32 = 46;
const Q_GELU: i32 = 44;

/// `round(ln(2) * 2^24)` for pure-integer `exp` range reduction.
pub const LN2_Q24: u32 = 11_629_080;

/// 8-interval degree-3 Chebyshev coefficients for `1 / sqrt(m)` on `m in [1, 2)` (`Q = 28`).
/// Segment 0 pins `c0 = 2^28` so `rsqrt(2^(2k)) = 2^(-k)` is exact with `msb(p(0)) = 28`.
const RSQRT_EVEN_COEFFS: [[i64; 4]; 8] = [
    [268_435_456, -1_048_431, 6_086, -33],
    [253_083_322, -878_648, 4_538, -22],
    [240_095_937, -750_228, 3_493, -16],
    [228_922_504, -650_301, 2_755, -11],
    [219_176_617, -570_740, 2_219, -8],
    [210_578_086, -506_174, 1_818, -6],
    [202_918_124, -452_926, 1_511, -5],
    [196_037_534, -408_399, 1_272, -4],
];

/// 8-interval degree-3 Chebyshev coefficients for `1 / sqrt(2*m)` on `2*m in [2, 4)` (`Q = 28`).
const RSQRT_ODD_COEFFS: [[i64; 4]; 8] = [
    [189_812_469, -741_322, 4_299, -23],
    [178_956_933, -621_298, 3_209, -16],
    [169_773_465, -530_491, 2_470, -11],
    [161_872_655, -459_832, 1_948, -8],
    [154_981_272, -403_574, 1_569, -6],
    [148_901_193, -357_919, 1_285, -5],
    [143_484_781, -320_267, 1_068, -4],
    [138_619_469, -288_782, 900, -3],
];

/// 8-interval degree-3 Chebyshev coefficients for `1 / m` on `m in [1, 2)` (`Q = 28`).
/// Segment 0 pins `c0 = 2^28` so `recip(2^126) = 2^-126` (`0x0080`) never flushes to zero.
const RECIP_COEFFS: [[i64; 4]; 8] = [
    [268_435_456, -2_096_632, 16_176, -103],
    [238_609_115, -1_656_625, 11_377, -65],
    [214_748_257, -1_341_946, 8_310, -44],
    [195_225_718, -1_109_092, 6_253, -30],
    [178_956_926, -931_972, 4_822, -22],
    [165_191_020, -794_123, 3_796, -16],
    [153_391_668, -684_739, 3_042, -12],
    [143_165_561, -596_491, 2_475, -9],
];

/// 3-interval degree-3 Chebyshev coefficients for `exp(-r)` on `r in [0, 3*1024/4096)` (`Q = 46`).
const EXP_NEG_COEFFS: [[i64; 4]; 3] = [
    [70_368_663_463_571, -17_177_340_396, 2_084_686, -151],
    [54_803_170_209_118, -13_377_726_152, 1_623_555, -117],
    [42_680_751_873_656, -10_418_583_603, 1_264_426, -91],
];

/// 16-interval degree-3 Chebyshev coefficients for `g(x) = gelu_new(x) / x` on `[-4.0, 4.0)`
/// (`Q = 44`). Strictly positive (`min = 304_180_661 > 0`) on every integer input `u in 0..512`.
const GELU_G_COEFFS: [[i64; 4]; 16] = [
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
const fn eval_deg3(coeffs: [i64; 4], u: i64) -> i128 {
    let u128 = u as i128;
    let u2 = u128 * u128;
    let u3 = u2 * u128;
    (coeffs[0] as i128)
        + (coeffs[1] as i128) * u128
        + (coeffs[2] as i128) * u2
        + (coeffs[3] as i128) * u3
}

/// Evaluates `1 / sqrt(x)` for strictly positive canonical `Bf16` (`x > 0`).
pub const fn rsqrt_bf16(x: Bf16) -> Result<Bf16, NumericError> {
    if x.is_zero() || x.sign() != 0 {
        return Err(NumericError::DomainError);
    }
    let e_unbiased = (x.exp() as i32) - 127;
    let k = e_unbiased.div_euclid(2);
    let odd = e_unbiased.rem_euclid(2) != 0;
    let f = x.frac() as usize;
    let idx = f >> 4;
    let u = (f & 0x0F) as i64;
    let coeffs = if odd {
        RSQRT_ODD_COEFFS[idx]
    } else {
        RSQRT_EVEN_COEFFS[idx]
    };
    let p = eval_deg3(coeffs, u);
    round_scaled_i128_to_bf16(p, -Q_MANT - k)
}

/// Evaluates `1 / x` for strictly positive canonical `Bf16` (`x > 0`).
pub const fn recip_bf16(x: Bf16) -> Result<Bf16, NumericError> {
    if x.is_zero() || x.sign() != 0 {
        return Err(NumericError::DomainError);
    }
    let e_unbiased = (x.exp() as i32) - 127;
    let f = x.frac() as usize;
    let idx = f >> 4;
    let u = (f & 0x0F) as i64;
    let p = eval_deg3(RECIP_COEFFS[idx], u);
    round_scaled_i128_to_bf16(p, -Q_MANT - e_unbiased)
}

/// Evaluates `exp(d)` for non-positive canonical `Bf16` (`d <= 0`).
///
/// Uses pure-integer range reduction `|d|_q24 = q * LN2_Q24 + rem_q24` and a 3-interval
/// degree-3 Chebyshev polynomial on `[0, ln 2)`.
pub const fn exp_nonpos_bf16(d: Bf16) -> Result<Bf16, NumericError> {
    if d.is_zero() {
        return Ok(Bf16::ONE);
    }
    if d.sign() == 0 {
        return Err(NumericError::DomainError);
    }
    let e = d.exp();
    // |d| < 2^-17 => exp(d) rounds identically to 1.0 in BF16.
    if e < 110 {
        return Ok(Bf16::ONE);
    }
    // -88.0 in BF16 is 0xC2B0 (e = 133, f = 48). Any |d| >= 88.0 flushes to 0 in BF16.
    if e > 133 || (e == 133 && d.frac() >= 48) {
        return Ok(Bf16::ZERO);
    }
    let sig = d.significand() as u32;
    let mag_q24 = sig << (e - 110);
    let q = (mag_q24 / LN2_Q24) as i32;
    let rem_q24 = mag_q24 % LN2_Q24;
    let u12 = (rem_q24 >> 12) as usize;
    let idx = u12 >> 10;
    let u = (u12 & 0x3FF) as i64;
    let p = eval_deg3(EXP_NEG_COEFFS[idx], u);
    round_scaled_i128_to_bf16(p, -Q_EXP - q)
}

/// Evaluates factored `gelu_new(x) = x * g(x)` for any canonical `Bf16`.
///
/// - For `x <= -4.0`: returns `0.0`.
/// - For `x >= 4.0`: returns `x` (bit-exact in `BF16`).
/// - For `x in (-4.0, 4.0)`: converts `x` to fixed-point `x_q10`, slices top 4 bits as
///   interval index `idx in 0..16` and low 9 bits as local coordinate `u in 0..512`,
///   evaluates degree-3 `g(x)` at scale `2^-44`, and rounds the single product `x * g(x)`
///   directly via RNE to canonical `Bf16`.
pub const fn gelu_new_bf16(x: Bf16) -> Result<Bf16, NumericError> {
    if x.is_zero() {
        return Ok(Bf16::ZERO);
    }
    // 4.0 is 0x4080 (e = 129, f = 0); -4.0 is 0xC080.
    let e = x.exp();
    if e >= 129 {
        return if x.sign() != 0 {
            Ok(Bf16::ZERO)
        } else {
            Ok(x)
        };
    }

    let sig = x.significand() as i32;
    let shift = (e as i32) - 124;
    let mag_q10 = if shift >= 0 {
        sig << shift
    } else if -shift >= 8 {
        0
    } else {
        sig >> (-shift)
    };
    let x_q10 = if x.sign() != 0 { -mag_q10 } else { mag_q10 };
    let x_sh = x_q10 + 4096;
    if x_sh < 0 {
        return Ok(Bf16::ZERO);
    }
    if x_sh >= 8192 {
        return Ok(x);
    }

    let idx = (x_sh >> 9) as usize;
    let u = (x_sh & 0x1FF) as i64;
    let p = eval_deg3(GELU_G_COEFFS[idx], u);
    // Single-round product: x * g(x) = (-1)^s * sig * 2^(e - 134) * p * 2^(-Q_GELU).
    // Max magnitude: 255 * 2^44 < 2^52 << GOLDILOCKS_HALF.
    let signed_sig = if x.sign() != 0 {
        -(sig as i128)
    } else {
        sig as i128
    };
    round_scaled_i128_to_bf16(signed_sig * p, (e as i32) - 134 - Q_GELU)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gelu_new_f64(x: f64) -> f64 {
        let c = (2.0f64 / std::f64::consts::PI).sqrt();
        0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
    }

    #[test]
    fn rsqrt_and_recip_are_100_percent_bit_exact_over_all_32512_positive_bf16() {
        let mut count = 0usize;
        for exp in 1u8..=254 {
            for frac in 0u8..128 {
                let x = Bf16::from_bits_canonical(((exp as u16) << 7) | (frac as u16)).unwrap();
                let xf = f64::from(x.to_f32());

                let rsq = rsqrt_bf16(x).unwrap();
                let expected_rsq = Bf16::from_f32_rne((1.0 / xf.sqrt()) as f32).unwrap();
                assert_eq!(rsq, expected_rsq, "rsqrt mismatch at exp={exp} frac={frac}");

                let rec = recip_bf16(x).unwrap();
                let rec_f64 = 1.0 / xf;
                let expected_rec = if rec_f64 < f64::from(f32::MIN_POSITIVE) {
                    Bf16::ZERO
                } else {
                    Bf16::from_f32_rne(rec_f64 as f32).unwrap()
                };
                assert_eq!(rec, expected_rec, "recip mismatch at exp={exp} frac={frac}");
                count += 1;
            }
        }
        assert_eq!(count, 32_512);
        // Explicit regression check for recip(2^126) == 2^-126 (exact involution).
        let p126 = Bf16::from_bits_canonical(0x7E80).unwrap();
        let m126 = Bf16::from_bits_canonical(0x0080).unwrap();
        assert_eq!(recip_bf16(p126).unwrap(), m126);
        assert_eq!(recip_bf16(m126).unwrap(), p126);

        assert!(rsqrt_bf16(Bf16::ZERO).is_err());
        assert!(rsqrt_bf16(Bf16::ONE.neg()).is_err());
        assert!(recip_bf16(Bf16::ZERO).is_err());
        assert!(recip_bf16(Bf16::ONE.neg()).is_err());
    }

    #[test]
    fn exp_nonpos_is_within_1_ulp_over_all_32513_nonpos_bf16_values() {
        let mut exact = 0usize;
        let mut total = 0usize;
        for bits in 0u16..=u16::MAX {
            let Ok(d) = Bf16::from_bits_canonical(bits) else {
                continue;
            };
            if !d.is_zero() && d.sign() == 0 {
                assert!(exp_nonpos_bf16(d).is_err());
                continue;
            }
            total += 1;
            let got = exp_nonpos_bf16(d).unwrap();
            let df = f64::from(d.to_f32());
            let expected = if df < -100.0 {
                Bf16::ZERO
            } else {
                Bf16::from_f32_rne(df.exp() as f32).unwrap()
            };
            let ulp = got.ord_key().abs_diff(expected.ord_key());
            assert!(ulp <= 1, "exp ulp={ulp} at d={df} ({bits:#06x})");
            if ulp == 0 {
                exact += 1;
            }
        }
        assert_eq!(total, 32_513);
        assert!(exact > 32_400, "exact count too low: {exact}/{total}");
    }

    #[test]
    fn gelu_new_is_strictly_positive_in_poly_and_within_1_ulp_above_minus_3_5() {
        for bits in 0u16..=u16::MAX {
            let Ok(x) = Bf16::from_bits_canonical(bits) else {
                continue;
            };
            let got = gelu_new_bf16(x).unwrap();
            let xf = f64::from(x.to_f32());
            let expected = Bf16::from_f32_rne(gelu_new_f64(xf) as f32).unwrap();
            if xf >= -3.5 {
                let ulp = got.ord_key().abs_diff(expected.ord_key());
                assert!(ulp <= 1, "gelu ulp={ulp} at x={xf} ({bits:#06x})");
            } else {
                // Below -3.5, true |gelu_new(x)| <= 8.2e-4
                assert!((f64::from(got.to_f32()) - gelu_new_f64(xf)).abs() < 1e-3);
            }
        }
    }
}
