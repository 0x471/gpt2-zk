//! Goldilocks base field `Fp` (`p = 2^64 - 2^32 + 1`) and cubic trinomial extension
//! `Fp3 = Fp[u] / (u^3 - u - 1)` matching `p3-goldilocks 0.8.0` (`CubicTrinomialExtensionField`).
//!
//! Every `Fp` stores a canonical `u64` strictly in `[0, p)`. Non-canonical inputs (`>= p`)
//! are rejected at deserialization and canonical constructor boundaries.

use std::fmt;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::{GOLDILOCKS_HALF, GOLDILOCKS_MODULUS};

/// `2^64 mod p = 2^32 - 1`.
const GOLDILOCKS_EPSILON: u64 = 0xFFFF_FFFF;

/// Errors returned when constructing or inverting field elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldError {
    /// Raw `u64` value was `>= GOLDILOCKS_MODULUS`.
    NonCanonical(u64),
    /// Signed integer exceeded `[-GOLDILOCKS_HALF, +GOLDILOCKS_HALF]`.
    SignedOutOfRange,
    /// Attempted to invert zero.
    DivisionByZero,
}

impl fmt::Display for FieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonCanonical(v) => {
                write!(f, "non-canonical Goldilocks value: {v} >= {GOLDILOCKS_MODULUS}")
            }
            Self::SignedOutOfRange => {
                write!(f, "signed integer outside [-GOLDILOCKS_HALF, +GOLDILOCKS_HALF]")
            }
            Self::DivisionByZero => write!(f, "field division by zero"),
        }
    }
}

impl std::error::Error for FieldError {}

/// Canonical Goldilocks base field element (`0 <= val < p`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Fp(u64);

impl Fp {
    /// Additive identity `0`.
    pub const ZERO: Self = Self(0);
    /// Multiplicative identity `1`.
    pub const ONE: Self = Self(1);
    /// Constant `2`.
    pub const TWO: Self = Self(2);
    /// Multiplicative inverse of `2` modulo `p`: `(p + 1) / 2`.
    pub const INV_TWO: Self = Self(GOLDILOCKS_MODULUS.div_ceil(2));

    /// Constructs a canonical `Fp`, rejecting any `v >= GOLDILOCKS_MODULUS`.
    pub const fn from_canonical_u64(v: u64) -> Result<Self, FieldError> {
        if v < GOLDILOCKS_MODULUS {
            Ok(Self(v))
        } else {
            Err(FieldError::NonCanonical(v))
        }
    }

    /// Reduces an arbitrary `u64` into canonical `[0, p)` (at most one subtraction since `2p > 2^64`).
    #[inline]
    #[must_use]
    pub const fn from_u64_reduce(v: u64) -> Self {
        if v >= GOLDILOCKS_MODULUS {
            Self(v - GOLDILOCKS_MODULUS)
        } else {
            Self(v)
        }
    }

    /// Reduces an arbitrary `u128` into canonical `[0, p)` using `2^64 == 2^32 - 1 (mod p)`
    /// and `2^96 == -1 (mod p)`.
    #[inline]
    #[must_use]
    pub const fn reduce_u128(x: u128) -> Self {
        let x_lo = x as u64;
        let x_mid = ((x >> 64) as u64) & 0xFFFF_FFFF;
        let x_hi = (x >> 96) as u64;

        let (diff, borrow) = x_lo.overflowing_sub(x_hi);
        let t0 = if borrow {
            // diff = x_lo - x_hi + 2^64; subtracting EPSILON = 2^64 mod p yields exact mod p
            // strictly in (0, p - 1].
            diff - GOLDILOCKS_EPSILON
        } else if diff >= GOLDILOCKS_MODULUS {
            diff - GOLDILOCKS_MODULUS
        } else {
            diff
        };
        // x_mid <= 2^32 - 1 => t1 = x_mid * (2^32 - 1) <= 2^64 - 2^33 + 1 < p.
        let t1 = (x_mid << 32) - x_mid;
        Self(t0).add_const(Self(t1))
    }

    /// Embeds a signed integer strictly inside `[-GOLDILOCKS_HALF, +GOLDILOCKS_HALF]`.
    pub const fn from_signed_i64(x: i64) -> Result<Self, FieldError> {
        let mag = x.unsigned_abs();
        if mag > GOLDILOCKS_HALF {
            return Err(FieldError::SignedOutOfRange);
        }
        if x >= 0 {
            Ok(Self(mag))
        } else {
            Ok(Self(GOLDILOCKS_MODULUS - mag))
        }
    }

    /// Embeds a signed `i128` strictly inside `[-GOLDILOCKS_HALF, +GOLDILOCKS_HALF]`.
    pub const fn from_signed_i128(x: i128) -> Result<Self, FieldError> {
        let mag = x.unsigned_abs();
        if mag > GOLDILOCKS_HALF as u128 {
            return Err(FieldError::SignedOutOfRange);
        }
        let mag_u64 = mag as u64;
        if x >= 0 {
            Ok(Self(mag_u64))
        } else {
            Ok(Self(GOLDILOCKS_MODULUS - mag_u64))
        }
    }

    /// Decodes a canonical `Fp` back to its unique signed representative in
    /// `[-GOLDILOCKS_HALF, +GOLDILOCKS_HALF]`.
    #[inline]
    #[must_use]
    pub const fn to_signed_i64(self) -> i64 {
        if self.0 <= GOLDILOCKS_HALF {
            self.0 as i64
        } else {
            -((GOLDILOCKS_MODULUS - self.0) as i64)
        }
    }

    /// Returns the canonical representative in `[0, p)`.
    #[inline]
    #[must_use]
    pub const fn as_canonical_u64(self) -> u64 {
        self.0
    }

    /// Serializes the canonical representative in little-endian byte order.
    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }

    /// Deserializes a canonical little-endian Goldilocks element, rejecting `>= p`.
    pub const fn from_canonical_le_bytes(bytes: [u8; 8]) -> Result<Self, FieldError> {
        Self::from_canonical_u64(u64::from_le_bytes(bytes))
    }

    /// Returns `true` iff this element is zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Const-compatible canonical addition `(self + rhs) mod p`.
    #[inline]
    #[must_use]
    pub const fn add_const(self, rhs: Self) -> Self {
        let (sum, carry) = self.0.overflowing_add(rhs.0);
        if carry {
            // sum = self + rhs - 2^64 <= 2p - 2 - 2^64 = p - 2^32 - 1; adding EPSILON stays < p.
            Self(sum + GOLDILOCKS_EPSILON)
        } else if sum >= GOLDILOCKS_MODULUS {
            Self(sum - GOLDILOCKS_MODULUS)
        } else {
            Self(sum)
        }
    }

    /// Const-compatible canonical subtraction `(self - rhs) mod p`.
    #[inline]
    #[must_use]
    pub const fn sub_const(self, rhs: Self) -> Self {
        if self.0 >= rhs.0 {
            Self(self.0 - rhs.0)
        } else {
            Self(GOLDILOCKS_MODULUS - (rhs.0 - self.0))
        }
    }

    /// Const-compatible canonical negation `(-self) mod p`.
    #[inline]
    #[must_use]
    pub const fn neg_const(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(GOLDILOCKS_MODULUS - self.0)
        }
    }

    /// Const-compatible canonical multiplication `(self * rhs) mod p`.
    #[inline]
    #[must_use]
    pub const fn mul_const(self, rhs: Self) -> Self {
        Self::reduce_u128((self.0 as u128) * (rhs.0 as u128))
    }

    /// Computes `self^2 mod p`.
    #[inline]
    #[must_use]
    pub const fn square(self) -> Self {
        self.mul_const(self)
    }

    /// Computes `self^exp mod p` via binary exponentiation.
    #[must_use]
    pub const fn pow(self, mut exp: u64) -> Self {
        let mut res = Self::ONE;
        let mut base = self;
        while exp > 0 {
            if (exp & 1) == 1 {
                res = res.mul_const(base);
            }
            base = base.square();
            exp >>= 1;
        }
        res
    }

    /// Computes multiplicative inverse `self^-1 mod p`, returning `None` for `0`.
    ///
    /// Uses an exact addition chain for `p - 2 = 0xFFFF_FFFE_FFFF_FFFF = (2^31 - 1)*2^33 + ...`.
    #[must_use]
    pub const fn inv(self) -> Option<Self> {
        if self.0 == 0 {
            return None;
        }
        // p - 2 = 0xFFFF_FFFE_FFFF_FFFF = (2^31 - 1) << 33 | 0 << 32 | (2^32 - 1)
        // Compute x^(2^k - 1) chain:
        let t2 = self.square().mul_const(self); // 2^2 - 1
        let t3 = t2.square().mul_const(self); // 2^3 - 1
        let t6 = sq_n(t3, 3).mul_const(t3); // 2^6 - 1
        let t12 = sq_n(t6, 6).mul_const(t6); // 2^12 - 1
        let t24 = sq_n(t12, 12).mul_const(t12); // 2^24 - 1
        let t30 = sq_n(t24, 6).mul_const(t6); // 2^30 - 1
        let t31 = t30.square().mul_const(self); // 2^31 - 1
        let t32 = t31.square().mul_const(self); // 2^32 - 1
        // Shift t31 left by 33 bits (bit 32 is 0) and multiply by t32.
        let hi = sq_n(t31, 33);
        Some(hi.mul_const(t32))
    }

    /// Checked division `self / rhs`, returning `Err(FieldError::DivisionByZero)` if `rhs == 0`.
    pub const fn div_checked(self, rhs: Self) -> Result<Self, FieldError> {
        match rhs.inv() {
            Some(inv) => Ok(self.mul_const(inv)),
            None => Err(FieldError::DivisionByZero),
        }
    }
}

#[inline]
const fn sq_n(mut x: Fp, mut n: u32) -> Fp {
    while n > 0 {
        x = x.square();
        n -= 1;
    }
    x
}

impl Add for Fp {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for Fp {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for Fp {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for Fp {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for Fp {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for Fp {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for Fp {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

/// Cubic trinomial extension field `Fp3 = Fp[u] / (u^3 - u - 1)` (`|Fp3| = p^3 ~ 2^192`).
///
/// Exact match with `p3-goldilocks 0.8.0`'s `CubicTrinomialExtensionField<Goldilocks>`, where
/// `u^3 = u + 1` and `g = 2 + u` is a multiplicative generator of order `p^3 - 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Fp3([Fp; 3]);

impl Fp3 {
    /// Additive identity `0`.
    pub const ZERO: Self = Self([Fp::ZERO, Fp::ZERO, Fp::ZERO]);
    /// Multiplicative identity `1`.
    pub const ONE: Self = Self([Fp::ONE, Fp::ZERO, Fp::ZERO]);
    /// Multiplicative generator `g = 2 + u` of `Fp3^*` (order `p^3 - 1`).
    pub const EXT_GENERATOR: Self = Self([Fp::TWO, Fp::ONE, Fp::ZERO]);

    /// Constructs `c0 + c1*u + c2*u^2`.
    #[inline]
    #[must_use]
    pub const fn new(c0: Fp, c1: Fp, c2: Fp) -> Self {
        Self([c0, c1, c2])
    }

    /// Embeds a base field element `c0` into `Fp3`.
    #[inline]
    #[must_use]
    pub const fn from_base(c0: Fp) -> Self {
        Self([c0, Fp::ZERO, Fp::ZERO])
    }

    /// Returns the 3 canonical base-field coefficients `[c0, c1, c2]`.
    #[inline]
    #[must_use]
    pub const fn coeffs(self) -> [Fp; 3] {
        self.0
    }

    /// Returns `true` iff all 3 coefficients are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0[0].is_zero() && self.0[1].is_zero() && self.0[2].is_zero()
    }

    /// Serializes `[c0, c1, c2]` in canonical little-endian order (24 bytes).
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..8].copy_from_slice(&self.0[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.0[1].to_le_bytes());
        out[16..24].copy_from_slice(&self.0[2].to_le_bytes());
        out
    }

    /// Deserializes 24 little-endian bytes, rejecting any coefficient `>= p`.
    pub fn from_canonical_le_bytes(bytes: [u8; 24]) -> Result<Self, FieldError> {
        let c0 = Fp::from_canonical_le_bytes(bytes[0..8].try_into().unwrap())?;
        let c1 = Fp::from_canonical_le_bytes(bytes[8..16].try_into().unwrap())?;
        let c2 = Fp::from_canonical_le_bytes(bytes[16..24].try_into().unwrap())?;
        Ok(Self([c0, c1, c2]))
    }

    /// Scales an `Fp3` element by a base-field scalar `s in Fp` (3 base-field multiplications).
    #[inline]
    #[must_use]
    pub const fn mul_base(self, s: Fp) -> Self {
        Self([
            self.0[0].mul_const(s),
            self.0[1].mul_const(s),
            self.0[2].mul_const(s),
        ])
    }

    /// Const-compatible addition in `Fp3`.
    #[inline]
    #[must_use]
    pub const fn add_const(self, rhs: Self) -> Self {
        Self([
            self.0[0].add_const(rhs.0[0]),
            self.0[1].add_const(rhs.0[1]),
            self.0[2].add_const(rhs.0[2]),
        ])
    }

    /// Const-compatible subtraction in `Fp3`.
    #[inline]
    #[must_use]
    pub const fn sub_const(self, rhs: Self) -> Self {
        Self([
            self.0[0].sub_const(rhs.0[0]),
            self.0[1].sub_const(rhs.0[1]),
            self.0[2].sub_const(rhs.0[2]),
        ])
    }

    /// Const-compatible negation in `Fp3`.
    #[inline]
    #[must_use]
    pub const fn neg_const(self) -> Self {
        Self([
            self.0[0].neg_const(),
            self.0[1].neg_const(),
            self.0[2].neg_const(),
        ])
    }

    /// Karatsuba multiplication modulo `u^3 - u - 1` (6 base-field multiplications).
    #[inline]
    #[must_use]
    pub const fn mul_const(self, rhs: Self) -> Self {
        let [a0, a1, a2] = self.0;
        let [b0, b1, b2] = rhs.0;

        let v0 = a0.mul_const(b0);
        let v1 = a1.mul_const(b1);
        let v2 = a2.mul_const(b2);

        let d1 = a0
            .add_const(a1)
            .mul_const(b0.add_const(b1))
            .sub_const(v0)
            .sub_const(v1);
        let d3 = a1
            .add_const(a2)
            .mul_const(b1.add_const(b2))
            .sub_const(v1)
            .sub_const(v2);
        let d2 = a0
            .add_const(a2)
            .mul_const(b0.add_const(b2))
            .sub_const(v0)
            .sub_const(v2)
            .add_const(v1);

        // u^3 = u + 1, u^4 = u^2 + u
        let c0 = v0.add_const(d3);
        let c1 = d1.add_const(d3).add_const(v2);
        let c2 = d2.add_const(v2);
        Self([c0, c1, c2])
    }

    /// Computes `self^2` in `Fp3`.
    #[inline]
    #[must_use]
    pub const fn square(self) -> Self {
        self.mul_const(self)
    }

    /// Computes `self^exp` via binary exponentiation.
    #[must_use]
    pub const fn pow(self, mut exp: u128) -> Self {
        let mut res = Self::ONE;
        let mut base = self;
        while exp > 0 {
            if (exp & 1) == 1 {
                res = res.mul_const(base);
            }
            base = base.square();
            exp >>= 1;
        }
        res
    }

    /// Computes the exact multiplicative inverse in `Fp[u] / (u^3 - u - 1)` via the adjugate
    /// and norm `N(a) in Fp` (one base-field inversion). Returns `None` iff `self == 0`.
    #[must_use]
    pub const fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let [a0, a1, a2] = self.0;
        let a0_p_a2 = a0.add_const(a2);
        let a1_p_a2 = a1.add_const(a2);

        let s0 = a0_p_a2.square().sub_const(a1.mul_const(a1_p_a2));
        let s1 = a2.square().sub_const(a0.mul_const(a1));
        let s2 = a1.square().sub_const(a2.mul_const(a0_p_a2));

        let norm = a0
            .mul_const(s0)
            .add_const(a2.mul_const(s1))
            .add_const(a1.mul_const(s2));
        match norm.inv() {
            Some(inv_norm) => Some(Self([
                s0.mul_const(inv_norm),
                s1.mul_const(inv_norm),
                s2.mul_const(inv_norm),
            ])),
            None => None,
        }
    }

    /// Checked division `self / rhs`, returning `Err(FieldError::DivisionByZero)` if `rhs == 0`.
    pub const fn div_checked(self, rhs: Self) -> Result<Self, FieldError> {
        match rhs.inv() {
            Some(inv) => Ok(self.mul_const(inv)),
            None => Err(FieldError::DivisionByZero),
        }
    }
}

impl From<Fp> for Fp3 {
    #[inline]
    fn from(x: Fp) -> Self {
        Self::from_base(x)
    }
}

impl Add for Fp3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_const(rhs)
    }
}

impl AddAssign for Fp3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = self.add_const(rhs);
    }
}

impl Sub for Fp3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.sub_const(rhs)
    }
}

impl SubAssign for Fp3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = self.sub_const(rhs);
    }
}

impl Neg for Fp3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.neg_const()
    }
}

impl Mul for Fp3 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_const(rhs)
    }
}

impl MulAssign for Fp3 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = self.mul_const(rhs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp_canonical_bounds_and_signed_roundtrip() {
        assert_eq!(
            Fp::from_canonical_u64(GOLDILOCKS_MODULUS),
            Err(FieldError::NonCanonical(GOLDILOCKS_MODULUS))
        );
        assert_eq!(
            Fp::from_canonical_u64(u64::MAX),
            Err(FieldError::NonCanonical(u64::MAX))
        );
        assert_eq!(Fp::from_u64_reduce(GOLDILOCKS_MODULUS), Fp::ZERO);
        assert_eq!(Fp::from_u64_reduce(u64::MAX).as_canonical_u64(), (1u64 << 32) - 2);

        let h = GOLDILOCKS_HALF as i64;
        for &v in &[0i64, 1, -1, 42, -42, h, -h] {
            let f = Fp::from_signed_i64(v).unwrap();
            assert_eq!(f.to_signed_i64(), v);
        }
        assert_eq!(Fp::from_signed_i64(h + 1), Err(FieldError::SignedOutOfRange));
        assert_eq!(Fp::from_signed_i64(-h - 1), Err(FieldError::SignedOutOfRange));
        assert_eq!(Fp::from_signed_i64(i64::MIN), Err(FieldError::SignedOutOfRange));
    }

    #[test]
    fn fp_arithmetic_matches_exact_u128_mod_p_on_edges_and_fuzz() {
        let p = u128::from(GOLDILOCKS_MODULUS);
        let edges: [u64; 12] = [
            0,
            1,
            2,
            (1 << 32) - 2,
            (1 << 32) - 1,
            1 << 32,
            (1 << 32) + 1,
            GOLDILOCKS_HALF,
            GOLDILOCKS_HALF + 1,
            GOLDILOCKS_MODULUS - 3,
            GOLDILOCKS_MODULUS - 2,
            GOLDILOCKS_MODULUS - 1,
        ];
        for &a in &edges {
            let fa = Fp::from_canonical_u64(a).unwrap();
            for &b in &edges {
                let fb = Fp::from_canonical_u64(b).unwrap();
                assert_eq!((fa + fb).as_canonical_u64() as u128, (u128::from(a) + u128::from(b)) % p);
                assert_eq!((fa - fb).as_canonical_u64() as u128, (u128::from(a) + p - u128::from(b)) % p);
                assert_eq!((fa * fb).as_canonical_u64() as u128, (u128::from(a) * u128::from(b)) % p);
            }
            if a == 0 {
                assert_eq!(fa.inv(), None);
            } else {
                let inv = fa.inv().unwrap();
                assert_eq!(fa * inv, Fp::ONE);
                assert_eq!(inv, fa.pow(GOLDILOCKS_MODULUS - 2));
            }
        }

        // Also fuzz reduce_u128 across full u128 range (including u128::MAX).
        let mut s = 0x1234_5678_9ABC_DEF0u128;
        for &x in &[0u128, 1, p - 1, p, p + 1, u128::from(u64::MAX), u128::MAX - 1, u128::MAX] {
            assert_eq!(Fp::reduce_u128(x).as_canonical_u64() as u128, x % p);
        }
        for _ in 0..50_000 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let x = s ^ (s.rotate_left(61));
            assert_eq!(Fp::reduce_u128(x).as_canonical_u64() as u128, x % p);
        }
    }

    #[test]
    fn fp3_field_axioms_and_p3_goldilocks_frobenius_match() {
        // u = (0, 1, 0) satisfies u^3 = u + 1.
        let u = Fp3::new(Fp::ZERO, Fp::ONE, Fp::ZERO);
        assert_eq!(u * u * u, u + Fp3::ONE);

        // u^p must match p3-goldilocks 0.8.0 CubicTrinomialExtendable::FROBENIUS_MATRIX col 1.
        let u_p = u.pow(u128::from(GOLDILOCKS_MODULUS));
        assert_eq!(
            u_p,
            Fp3::new(
                Fp::from_canonical_u64(10_615_703_402_128_488_253).unwrap(),
                Fp::from_canonical_u64(10_050_274_602_728_160_328).unwrap(),
                Fp::from_canonical_u64(11_746_561_000_929_144_102).unwrap(),
            )
        );
        // u^(p^3) == u via repeated Frobenius.
        let u_p2 = u_p.pow(u128::from(GOLDILOCKS_MODULUS));
        let u_p3 = u_p2.pow(u128::from(GOLDILOCKS_MODULUS));
        assert_eq!(u_p3, u);

        // Non-canonical deserialization must be rejected on every limb of Fp3.
        let good = Fp3::new(Fp::ONE, Fp::TWO, Fp::from_canonical_u64(42).unwrap()).to_le_bytes();
        for limb in 0..3 {
            let mut bad = good;
            bad[limb * 8..(limb + 1) * 8].copy_from_slice(&GOLDILOCKS_MODULUS.to_le_bytes());
            assert_eq!(
                Fp3::from_canonical_le_bytes(bad),
                Err(FieldError::NonCanonical(GOLDILOCKS_MODULUS))
            );
        }

        // Verify EXT_GENERATOR = 2 + u satisfies g^(p^3 - 1) == 1 via Frobenius:
        // g^(p^3) = g and g^p != g.
        let g = Fp3::EXT_GENERATOR;
        let g_p = g.pow(u128::from(GOLDILOCKS_MODULUS));
        assert_ne!(g_p, g);
        let g_p2 = g_p.pow(u128::from(GOLDILOCKS_MODULUS));
        let g_p3 = g_p2.pow(u128::from(GOLDILOCKS_MODULUS));
        assert_eq!(g_p3, g);

        // Field axioms and exact inversion across deterministic pseudorandom elements.
        assert_eq!(Fp3::ZERO.inv(), None);
        let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut next_fp = || -> Fp {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Fp::from_u64_reduce(state)
        };
        for _ in 0..2_000 {
            let a = Fp3::new(next_fp(), next_fp(), next_fp());
            let b = Fp3::new(next_fp(), next_fp(), next_fp());
            let c = Fp3::new(next_fp(), next_fp(), next_fp());
            assert_eq!(a * b, b * a);
            assert_eq!((a * b) * c, a * (b * c));
            assert_eq!((a + b) * c, a * c + b * c);
            if !a.is_zero() {
                let inv = a.inv().unwrap();
                assert_eq!(a * inv, Fp3::ONE);
            }
            let bytes = a.to_le_bytes();
            assert_eq!(Fp3::from_canonical_le_bytes(bytes).unwrap(), a);
        }
    }
}
