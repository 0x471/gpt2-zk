//! Canonical finite IEEE-754 `BF16` arithmetic with exact integer rounding.
//!
//! Canonical invariants:
//! - Exponent `255` (`Inf`/`NaN`) is rejected.
//! - Subnormals (`exp == 0`) flush to `+0.0` (`0x0000`).
//! - Negative zero (`0x8000`) canonicalizes to `+0.0` (`0x0000`).

use std::fmt;

/// Error returned when a non-finite value or overflow occurs in `BF16` / `BFP24` arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericError {
    /// Input or result was `NaN` or `Inf` (`exp == 255`).
    NonFinite,
    /// Rounded result exceeded the maximum finite `BF16` exponent (`254`).
    Overflow,
    /// Non-canonical `BF16` bit pattern (subnormal or `-0.0`).
    NonCanonicalBits(u16),
    /// Domain violation (for example, `rsqrt` or `recip` on `<= 0`, or `exp` on `> 0`).
    DomainError,
    /// Fixed-point range exceeded (for example, attention value `|V| >= 32_768` or out-of-range `BFP24` operand).
    FixedPointRangeExceeded,
}

impl fmt::Display for NumericError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => write!(f, "non-finite floating-point value (Inf/NaN)"),
            Self::Overflow => write!(f, "BF16 exponent overflow (> 254)"),
            Self::NonCanonicalBits(b) => write!(f, "non-canonical BF16 bits: 0x{b:04X}"),
            Self::DomainError => write!(f, "nonlinearity domain error"),
            Self::FixedPointRangeExceeded => write!(f, "fixed-point operand range exceeded"),
        }
    }
}

impl std::error::Error for NumericError {}

/// Canonical finite `BF16` value (`0x0000`, or normal with `exp in 1..=254`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bf16(u16);

impl Bf16 {
    /// Canonical `+0.0` (`0x0000`).
    pub const ZERO: Self = Self(0x0000);
    /// Canonical `+1.0` (`0x3F80`).
    pub const ONE: Self = Self(0x3F80);
    /// LayerNorm epsilon `bf16(1e-5)` (`0x3728`, exact `1.001358e-5`).
    pub const LN_EPS: Self = Self(0x3728);

    /// Constructs a `Bf16` strictly from canonical raw bits, rejecting `Inf`/`NaN`,
    /// subnormals, and `-0.0`.
    pub const fn from_bits_canonical(bits: u16) -> Result<Self, NumericError> {
        let exp = (bits >> 7) & 0xFF;
        if exp == 255 {
            return Err(NumericError::NonFinite);
        }
        if exp == 0 && bits != 0 {
            return Err(NumericError::NonCanonicalBits(bits));
        }
        Ok(Self(bits))
    }

    /// Rounds a finite `f32` via exact IEEE-754 Round-to-Nearest-Even (RNE) into canonical `Bf16`.
    /// Uses the exact same scaled-integer rounder as `round_scaled_i128_to_bf16` so there is zero
    /// discrepancy at subnormal or overflow boundaries.
    pub fn from_f32_rne(x: f32) -> Result<Self, NumericError> {
        let bits = x.to_bits();
        let exp = ((bits >> 23) & 0xFF) as i32;
        if exp == 255 {
            return Err(NumericError::NonFinite);
        }
        if exp == 0 {
            return Ok(Self::ZERO);
        }
        let neg = (bits >> 31) != 0;
        let sig = i128::from((1u32 << 23) | (bits & 0x007F_FFFF));
        let signed_sig = if neg { -sig } else { sig };
        round_scaled_i128_to_bf16(signed_sig, exp - 150)
    }

    /// Raw 16-bit representation.
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Exact lossless widening to `f32`.
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }

    /// Sign bit (`0` for non-negative, `1` for negative).
    #[must_use]
    pub const fn sign(self) -> u8 {
        (self.0 >> 15) as u8
    }

    /// Biased exponent (`0` for zero, `1..=254` for normal numbers).
    #[must_use]
    pub const fn exp(self) -> u8 {
        ((self.0 >> 7) & 0xFF) as u8
    }

    /// 7-bit mantissa fraction (`0..=127`).
    #[must_use]
    pub const fn frac(self) -> u8 {
        (self.0 & 0x7F) as u8
    }

    /// 8-bit significand (`0` if zero, `128 + frac` otherwise).
    #[must_use]
    pub const fn significand(self) -> u8 {
        if self.0 == 0 {
            0
        } else {
            128 + self.frac()
        }
    }

    /// Returns `true` iff this value is canonical zero (`0x0000`).
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Negates a canonical `Bf16` (preserving canonical `+0.0`).
    #[must_use]
    pub const fn neg(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(self.0 ^ 0x8000)
        }
    }

    /// Strictly monotonic unsigned order key (`ord(a) < ord(b) <=> a < b`).
    #[must_use]
    pub const fn ord_key(self) -> u16 {
        if (self.0 & 0x8000) == 0 {
            self.0 ^ 0x8000
        } else {
            !self.0
        }
    }
}

/// Rounds the exact dyadic rational `val * 2^(exp2)` once via IEEE-754 Round-to-Nearest-Even
/// (RNE) into canonical `Bf16`.
///
/// Subnormal results (`biased_e <= 0`) flush to `Bf16::ZERO`. Overflow (`biased_e >= 255`)
/// returns `Err(NumericError::Overflow)`.
pub const fn round_scaled_i128_to_bf16(val: i128, exp2: i32) -> Result<Bf16, NumericError> {
    if val == 0 {
        return Ok(Bf16::ZERO);
    }
    let neg = val < 0;
    let mag = val.unsigned_abs();
    let msb = 127 - (mag.leading_zeros() as i32);
    let mut biased_e: i64 = (msb as i64) + (exp2 as i64) + 127;

    if biased_e <= 0 {
        return Ok(Bf16::ZERO);
    }
    if biased_e >= 255 {
        return Err(NumericError::Overflow);
    }

    let shift = msb - 7;
    let mut q: u128 = if shift <= 0 {
        mag << (-shift)
    } else {
        let shift_u = shift as u32;
        let base = mag >> shift_u;
        let rem = mag & ((1u128 << shift_u) - 1);
        let half = 1u128 << (shift_u - 1);
        if rem > half || (rem == half && (base & 1) == 1) {
            base + 1
        } else {
            base
        }
    };

    if q == 256 {
        q = 128;
        biased_e += 1;
        if biased_e >= 255 {
            return Err(NumericError::Overflow);
        }
    }

    let sign_bit = if neg { 0x8000u16 } else { 0x0000u16 };
    let exp_bits = (biased_e as u16) << 7;
    let frac_bits = (q - 128) as u16;
    Ok(Bf16(sign_bit | exp_bits | frac_bits))
}

/// Aligns a single canonical `Bf16` value onto a shared 24-bit integer grid anchored at `mu`.
///
/// Precondition: `mu >= x.exp()`. Returns `m` with `|m| <= 16_711_680 < 2^24` such that
/// `x ~ m * 2^(mu - 150)`.
#[must_use]
pub const fn align_bf16_to_mu(x: Bf16, mu: u8) -> i32 {
    if x.is_zero() {
        return 0;
    }
    assert!(mu >= x.exp(), "align_bf16_to_mu requires mu >= x.exp()");
    let delta = mu - x.exp();
    if delta >= 24 {
        return 0;
    }
    let sig = x.significand() as i32;
    let mag = if delta <= 16 {
        sig << (16 - delta)
    } else {
        sig >> (delta - 16)
    };
    if x.sign() != 0 { -mag } else { mag }
}

/// Exact canonical `BF16` addition (`bf16_add`) aligned onto the shared 24-bit grid.
///
/// For any pair `(a, b)`, `delta <= 16` preserves all bits with zero truncation, and
/// `delta >= 17` implies `|smaller| < 2^-16 * |larger| << 0.5 ULP`. Subject to this
/// protocol's canonical rules - pre-round flush-to-zero (`+0.0`) whenever the exact sum
/// has magnitude `< 2^-126` (no subnormals), and `Err(NumericError::Overflow)` whenever
/// the rounded exponent reaches `255` (no infinities) - this matches exact IEEE-754 RNE
/// `BF16` addition on every in-range canonical pair.
pub const fn bf16_add(a: Bf16, b: Bf16) -> Result<Bf16, NumericError> {
    if a.is_zero() {
        return Ok(b);
    }
    if b.is_zero() {
        return Ok(a);
    }
    let e_max = if a.exp() >= b.exp() { a.exp() } else { b.exp() };
    let ma = align_bf16_to_mu(a, e_max) as i128;
    let mb = align_bf16_to_mu(b, e_max) as i128;
    round_scaled_i128_to_bf16(ma + mb, (e_max as i32) - 150)
}

/// Exact canonical `BF16` subtraction `a - b`.
pub const fn bf16_sub(a: Bf16, b: Bf16) -> Result<Bf16, NumericError> {
    bf16_add(a, b.neg())
}

/// Exact canonical `BF16` multiplication `a * b`.
pub const fn bf16_mul(a: Bf16, b: Bf16) -> Result<Bf16, NumericError> {
    if a.is_zero() || b.is_zero() {
        return Ok(Bf16::ZERO);
    }
    let prod = (a.significand() as i128) * (b.significand() as i128);
    let signed = if (a.sign() ^ b.sign()) != 0 {
        -prod
    } else {
        prod
    };
    round_scaled_i128_to_bf16(signed, (a.exp() as i32) + (b.exp() as i32) - 268)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ord_key_is_strictly_monotonic_over_all_canonical_bf16() {
        let mut canon = Vec::new();
        for bits in 0u16..=u16::MAX {
            if let Ok(v) = Bf16::from_bits_canonical(bits) {
                canon.push(v);
            }
        }
        // 1 (zero) + 2 signs * 254 exponents * 128 mantissas = 65_025
        assert_eq!(canon.len(), 65_025);

        canon.sort_by(|a, b| a.to_f32().total_cmp(&b.to_f32()));
        for pair in canon.windows(2) {
            assert!(pair[0].to_f32() < pair[1].to_f32());
            assert!(pair[0].ord_key() < pair[1].ord_key());
        }
    }

    #[test]
    fn from_f32_rne_rejects_non_finite_and_canonicalizes_zeros() {
        assert_eq!(Bf16::from_f32_rne(0.0).unwrap(), Bf16::ZERO);
        assert_eq!(Bf16::from_f32_rne(-0.0).unwrap(), Bf16::ZERO);
        assert_eq!(Bf16::from_f32_rne(1e-42).unwrap(), Bf16::ZERO);
        assert_eq!(Bf16::from_f32_rne(-1e-42).unwrap(), Bf16::ZERO);
        assert!(Bf16::from_f32_rne(f32::NAN).is_err());
        assert!(Bf16::from_f32_rne(f32::INFINITY).is_err());
        assert!(Bf16::from_f32_rne(f32::NEG_INFINITY).is_err());
        assert_eq!(Bf16::from_f32_rne(1e-5).unwrap(), Bf16::LN_EPS);
    }

    #[test]
    fn bf16_add_and_mul_match_exact_f64_rne_across_edge_cases() {
        let samples: [u16; 14] = [
            0x0000, // +0.0
            0x0080, // min positive normal
            0x8080, // min magnitude negative normal
            0x3F80, // 1.0
            0xBF80, // -1.0
            0x3F81, // 1.0 + 1 ULP
            0x3B80, // 2^-8 (half ULP at 1.0)
            0xBB80, // -2^-8
            0x3B00, // 2^-9 (half ULP below 1.0)
            0xBB00, // -2^-9
            0x3780, // 2^-16
            0x3700, // 2^-17
            0x453B, // ~3000.0 (outlier)
            0xC53B, // ~-3000.0
        ];
        for &ab in &samples {
            let a = Bf16::from_bits_canonical(ab).unwrap();
            for &bb in &samples {
                let b = Bf16::from_bits_canonical(bb).unwrap();
                let sum = bf16_add(a, b).unwrap();
                let expected_sum = Bf16::from_f32_rne((f64::from(a.to_f32()) + f64::from(b.to_f32())) as f32).unwrap();
                assert_eq!(sum, expected_sum, "add mismatch for {ab:#06x} + {bb:#06x}");

                let prod = bf16_mul(a, b).unwrap();
                let expected_prod = Bf16::from_f32_rne((f64::from(a.to_f32()) * f64::from(b.to_f32())) as f32).unwrap();
                assert_eq!(prod, expected_prod, "mul mismatch for {ab:#06x} * {bb:#06x}");
            }
        }
    }

    #[test]
    fn rne_tie_to_even_behavior_is_exact() {
        // 1.0 + 0.5 ULP (even LSB = 0) -> rounds to 1.0 (0x3F80)
        let half_ulp = Bf16::from_f32_rne(1.0 / 256.0).unwrap();
        assert_eq!(bf16_add(Bf16::ONE, half_ulp).unwrap(), Bf16::ONE);

        // (1.0 + 1 ULP) + 0.5 ULP (odd LSB = 1) -> rounds up to 1.0 + 2 ULP (0x3F82)
        let one_plus_1 = Bf16::from_bits_canonical(0x3F81).unwrap();
        assert_eq!(bf16_add(one_plus_1, half_ulp).unwrap().to_bits(), 0x3F82);

        // Exact carry across binade boundary: 255.5 -> 256 -> exponent + 1, frac = 0
        let carry = round_scaled_i128_to_bf16(511, -1).unwrap();
        assert_eq!(carry, Bf16::from_f32_rne(256.0).unwrap());

        // Overflow boundary: max finite BF16 + max finite BF16 must overflow.
        let max_bf = Bf16::from_bits_canonical(0x7F7F).unwrap();
        assert_eq!(bf16_add(max_bf, max_bf), Err(NumericError::Overflow));
        assert_eq!(bf16_mul(max_bf, Bf16::from_f32_rne(2.0).unwrap()), Err(NumericError::Overflow));

        // Subnormal cancellation: (1 + 1/128)*2^-126 - 1.0*2^-126 = 2^-133 flushes to +0.0.
        let min_plus_1 = Bf16::from_bits_canonical(0x0081).unwrap();
        let neg_min = Bf16::from_bits_canonical(0x8080).unwrap();
        assert_eq!(bf16_add(min_plus_1, neg_min).unwrap(), Bf16::ZERO);

        // Extreme i32 exp2 inputs must not wrap biased_e.
        assert_eq!(round_scaled_i128_to_bf16(1, i32::MAX), Err(NumericError::Overflow));
        assert_eq!(round_scaled_i128_to_bf16(1, i32::MIN).unwrap(), Bf16::ZERO);
    }

    #[test]
    fn bf16_add_matches_exact_f64_across_all_exponent_deltas_around_unit() {
        // Test all 128 mantissas at e=127 against deltas 0..=26 (covering exact, truncation,
        // and half-ULP tie boundaries for both signs).
        for frac_a in 0u8..128 {
            let a = Bf16::from_bits_canonical((127u16 << 7) | u16::from(frac_a)).unwrap();
            for delta in 0u8..=26 {
                let eb = 127 - delta;
                for &sign_b in &[0u16, 0x8000u16] {
                    for &frac_b in &[0u8, 1, 63, 64, 65, 127] {
                        let b = Bf16::from_bits_canonical(sign_b | (u16::from(eb) << 7) | u16::from(frac_b)).unwrap();
                        let got = bf16_add(a, b).unwrap();
                        let exact = f64::from(a.to_f32()) + f64::from(b.to_f32());
                        let expected = Bf16::from_f32_rne(exact as f32).unwrap();
                        assert_eq!(got, expected, "a={:#06x} b={:#06x}", a.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }
}
