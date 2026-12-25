//! General degree-`d` multilinear sumcheck prover and verifier over `Fp3`, plus a
//! domain-separated `BLAKE3` Fiat-Shamir transcript with exact rejection sampling.
//!
//! Transcript ownership boundary:
//! - Low-level sumcheck (`prove_sumcheck_product`, `prove_sumcheck_general`, `verify_sumcheck`)
//!   owns ONLY the sumcheck header (`num_vars`, `max_degree`, `claimed_sum`), round polynomials
//!   `g_0..g_{n-1}`, and round challenges `r_0..r_{n-1}`. Returned `eval_f`/`eval_g`/`final_evals`
//!   are local prover outputs, NOT transcript messages.
//! - The enclosing protocol layer (`matmul`, `sparse_wte_lookup`, and M3-M6 protocols) owns
//!   absorbing oracle commitments before the first squeeze and absorbing final evaluation claims
//!   (or masked/committed evaluation objects in M6 ZK mode) after sumcheck completes.

use crate::GOLDILOCKS_MODULUS;
use crate::field::{Fp, Fp3};
use crate::mle::{IopError, MleFp3};

/// Maximum univariate round-polynomial degree supported by the general sumcheck prover/verifier.
pub const MAX_SUMCHECK_DEGREE: usize = 16;

/// Trait abstracting Fiat-Shamir transcripts (or interactive challenge streams) for sumcheck
/// and higher-level IOP protocols.
pub trait Transcript {
    /// Absorbs a labeled byte slice with explicit length delimiting.
    fn absorb_bytes(&mut self, label: &'static [u8], data: &[u8]);

    /// Absorbs a labeled `u64` in canonical little-endian byte order.
    fn absorb_u64(&mut self, label: &'static [u8], val: u64) {
        self.absorb_bytes(label, &val.to_le_bytes());
    }

    /// Absorbs a labeled canonical base-field element `Fp`.
    fn absorb_fp(&mut self, label: &'static [u8], x: Fp) {
        self.absorb_bytes(label, &x.to_le_bytes());
    }

    /// Absorbs a labeled canonical extension-field element `Fp3`.
    fn absorb_fp3(&mut self, label: &'static [u8], x: Fp3) {
        self.absorb_bytes(label, &x.to_le_bytes());
    }

    /// Absorbs a labeled slice of `u32` values in canonical little-endian byte order with
    /// length prefix `(vals.len() * 4) as u64`. Implementations may stream without allocating.
    fn absorb_u32_slice(&mut self, label: &'static [u8], vals: &[u32]) {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.absorb_bytes(label, &buf);
    }

    /// Squeezes a uniform random challenge in `Fp3` bound to all previously absorbed messages.
    fn squeeze_fp3(&mut self, label: &'static [u8]) -> Fp3;
}

/// Domain-separated `BLAKE3` Fiat-Shamir transcript with exact rejection sampling into `Fp3`.
///
/// Framing:
/// - Init: `b"gpt2-zk-transcript-v1" || len_le(tag) || tag`
/// - Absorb: `0x01 || len_le(label) || label || len_le(data) || data`
/// - Squeeze: `0x02 || len_le(label) || label` -> XOF rejection-sampled `[c0, c1, c2]` ->
///   feedback `0x03 || c0 || c1 || c2` so sequential squeezes are strictly chained.
#[derive(Clone)]
pub struct Blake3Transcript {
    hasher: blake3::Hasher,
}

impl Blake3Transcript {
    /// Initializes a new transcript with a protocol-specific domain tag.
    #[must_use]
    pub fn new(protocol_tag: &[u8]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gpt2-zk-transcript-v1");
        hasher.update(&(protocol_tag.len() as u64).to_le_bytes());
        hasher.update(protocol_tag);
        Self { hasher }
    }
}

fn sample_fp3_rejection(mut next_u64: impl FnMut() -> u64) -> Fp3 {
    let mut coords = [Fp::ZERO; 3];
    for slot in &mut coords {
        loop {
            let v = next_u64();
            if v < GOLDILOCKS_MODULUS {
                *slot = Fp::from_canonical_u64(v).unwrap();
                break;
            }
        }
    }
    Fp3::new(coords[0], coords[1], coords[2])
}

impl Transcript for Blake3Transcript {
    fn absorb_bytes(&mut self, label: &'static [u8], data: &[u8]) {
        self.hasher.update(&[0x01u8]);
        self.hasher.update(&(label.len() as u64).to_le_bytes());
        self.hasher.update(label);
        self.hasher.update(&(data.len() as u64).to_le_bytes());
        self.hasher.update(data);
    }

    fn absorb_u32_slice(&mut self, label: &'static [u8], vals: &[u32]) {
        self.hasher.update(&[0x01u8]);
        self.hasher.update(&(label.len() as u64).to_le_bytes());
        self.hasher.update(label);
        self.hasher.update(&((vals.len() as u64) * 4).to_le_bytes());
        for &v in vals {
            self.hasher.update(&v.to_le_bytes());
        }
    }

    fn squeeze_fp3(&mut self, label: &'static [u8]) -> Fp3 {
        self.hasher.update(&[0x02u8]);
        self.hasher.update(&(label.len() as u64).to_le_bytes());
        self.hasher.update(label);

        let mut reader = self.hasher.finalize_xof();
        let mut buf = [0u8; 8];
        let out = sample_fp3_rejection(|| {
            reader.fill(&mut buf);
            u64::from_le_bytes(buf)
        });
        // Chain squeezed output back into state so consecutive squeezes cannot alias.
        self.hasher.update(&[0x03u8]);
        self.hasher.update(&out.to_le_bytes());
        out
    }
}

/// Univariate polynomial over `Fp3` in monomial basis: `sum_{i=0}^d coeffs[i] * X^i`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnivariatePoly {
    /// Monomial coefficients `[c_0, c_1, ..., c_d]`.
    pub coeffs: Vec<Fp3>,
}

impl UnivariatePoly {
    /// Evaluates the polynomial at `x` via Horner's method.
    #[must_use]
    pub fn eval(&self, x: Fp3) -> Fp3 {
        let mut acc = Fp3::ZERO;
        for &c in self.coeffs.iter().rev() {
            acc = acc * x + c;
        }
        acc
    }

    /// Interpolates the unique degree-`<= d` polynomial passing through `(0, ys[0]), ..., (d, ys[d])`.
    pub fn interpolate_from_consecutive_evals(ys: &[Fp3]) -> Result<Self, IopError> {
        let len = ys.len();
        if len == 0 || len > MAX_SUMCHECK_DEGREE + 1 {
            return Err(IopError::InvalidDegree(len));
        }
        if len == 1 {
            return Ok(Self {
                coeffs: vec![ys[0]],
            });
        }
        if len == 3 {
            // Fast path for degree-2 product sumcheck.
            let y0 = ys[0];
            let y1 = ys[1];
            let y2 = ys[2];
            let c2 = (y2 - y1 - y1 + y0).mul_base(Fp::INV_TWO);
            let c1 = y1 - y0 - c2;
            return Ok(Self {
                coeffs: vec![y0, c1, c2],
            });
        }

        // Exact Lagrange interpolation on nodes 0, 1, ..., d (d <= 16 < p).
        let mut coeffs = vec![Fp3::ZERO; len];
        let mut basis = vec![Fp::ZERO; len];
        for (i, &yi) in ys.iter().enumerate() {
            basis.fill(Fp::ZERO);
            basis[0] = Fp::ONE;
            let mut cur_deg = 0usize;
            let mut denom = Fp::ONE;
            let fi = Fp::from_u64_reduce(i as u64);

            for j in 0..len {
                if j == i {
                    continue;
                }
                let fj = Fp::from_u64_reduce(j as u64);
                denom *= fi - fj;
                // Multiply basis(X) by (X - j)
                for k in (1..=cur_deg + 1).rev() {
                    basis[k] = basis[k - 1] - basis[k] * fj;
                }
                basis[0] = Fp::ZERO - basis[0] * fj;
                cur_deg += 1;
            }
            let inv_denom = denom.inv().expect("distinct nodes mod Goldilocks");
            let scale = yi.mul_base(inv_denom);
            for k in 0..len {
                coeffs[k] += scale.mul_base(basis[k]);
            }
        }
        Ok(Self { coeffs })
    }
}

/// Non-interactive sumcheck proof consisting of one univariate polynomial per variable round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumcheckProof {
    /// Round polynomials `g_0, ..., g_{n-1}` (LSB-first binding order).
    pub round_polys: Vec<UnivariatePoly>,
}

/// Output of `verify_sumcheck`: the random evaluation point `r` and the final reduced claim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SumcheckVerification {
    /// Verifier challenges `r = [r_0, ..., r_{n-1}]` (LSB-first order).
    pub challenges: Vec<Fp3>,
    /// Final reduced claim `g_{n-1}(r_{n-1})` (or `claimed_sum` when `num_vars == 0`).
    pub final_claim: Fp3,
}

/// Output of `prove_sumcheck_product`: claimed sum, proof, challenges, and final `f(r), g(r)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProductSumcheckOutput {
    /// Exact hypercube sum `sum_{x in {0,1}^n} f(x) * g(x)`.
    pub claimed_sum: Fp3,
    /// Sumcheck proof (`n` degree-2 round polynomials).
    pub proof: SumcheckProof,
    /// Challenge vector `r = [r_0, ..., r_{n-1}]` (LSB-first).
    pub challenges: Vec<Fp3>,
    /// Final evaluation `f(r)`.
    pub eval_f: Fp3,
    /// Final evaluation `g(r)`.
    pub eval_g: Fp3,
}

/// Fast degree-2 sumcheck prover for `sum_{x in {0,1}^n} f(x) * g(x)`.
///
/// Binds variables in LSB-first order (`x_0, ..., x_{n-1}`), absorbing `num_vars`, `max_degree`,
/// `claimed_sum`, and every round polynomial strictly before squeezing the next challenge.
pub fn prove_sumcheck_product(
    mut f: MleFp3,
    mut g: MleFp3,
    transcript: &mut impl Transcript,
) -> Result<ProductSumcheckOutput, IopError> {
    if f.num_vars() != g.num_vars() {
        return Err(IopError::DimensionMismatch(format!(
            "product sumcheck vars mismatch: {} vs {}",
            f.num_vars(),
            g.num_vars()
        )));
    }
    let num_vars = f.num_vars();
    let max_degree = 2usize;

    let mut claimed_sum = Fp3::ZERO;
    for (&fv, &gv) in f.evals().iter().zip(g.evals().iter()) {
        claimed_sum += fv * gv;
    }

    absorb_sumcheck_header(transcript, num_vars, max_degree, claimed_sum);

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);

    for _round in 0..num_vars {
        let f_ev = f.evals();
        let g_ev = g.evals();
        let half = f_ev.len() / 2;
        let mut y0 = Fp3::ZERO;
        let mut y1 = Fp3::ZERO;
        let mut y2 = Fp3::ZERO;
        for m in 0..half {
            let f0 = f_ev[2 * m];
            let f1 = f_ev[2 * m + 1];
            let g0 = g_ev[2 * m];
            let g1 = g_ev[2 * m + 1];
            y0 += f0 * g0;
            y1 += f1 * g1;
            // Linear extrapolation at X = 2: f(2) = 2*f1 - f0
            let f2 = f1 + f1 - f0;
            let g2 = g1 + g1 - g0;
            y2 += f2 * g2;
        }
        let poly = UnivariatePoly::interpolate_from_consecutive_evals(&[y0, y1, y2])?;
        absorb_round_poly(transcript, &poly);
        let r = transcript.squeeze_fp3(b"sc_r");
        f.bind_lsb_in_place(r)?;
        g.bind_lsb_in_place(r)?;
        round_polys.push(poly);
        challenges.push(r);
    }

    let eval_f = f.constant_value()?;
    let eval_g = g.constant_value()?;
    Ok(ProductSumcheckOutput {
        claimed_sum,
        proof: SumcheckProof { round_polys },
        challenges,
        eval_f,
        eval_g,
    })
}

/// Output of `prove_sumcheck_general`: claimed sum, proof, challenges, and final MLE evaluations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralSumcheckOutput {
    /// Exact hypercube sum `sum_{x in {0,1}^n} combine(p_0(x), ..., p_{m-1}(x))`.
    pub claimed_sum: Fp3,
    /// Sumcheck proof (`n` degree-`max_degree` round polynomials).
    pub proof: SumcheckProof,
    /// Challenge vector `r = [r_0, ..., r_{n-1}]` (LSB-first).
    pub challenges: Vec<Fp3>,
    /// Final evaluations `[p_0(r), ..., p_{m-1}(r)]`.
    pub final_evals: Vec<Fp3>,
}

/// General degree-`max_degree` multilinear sumcheck prover for any polynomial combination
/// `combine(&[p_0(x), ..., p_{m-1}(x)])` of total degree `<= max_degree`.
pub fn prove_sumcheck_general<F>(
    num_vars: usize,
    max_degree: usize,
    mut polys: Vec<MleFp3>,
    combine: F,
    transcript: &mut impl Transcript,
) -> Result<GeneralSumcheckOutput, IopError>
where
    F: Fn(&[Fp3]) -> Fp3,
{
    if polys.is_empty() {
        return Err(IopError::EmptyBatch);
    }
    if max_degree > MAX_SUMCHECK_DEGREE || (num_vars > 0 && max_degree == 0) {
        return Err(IopError::InvalidDegree(max_degree));
    }
    for p in &polys {
        if p.num_vars() != num_vars {
            return Err(IopError::DimensionMismatch(format!(
                "general sumcheck MLE has {} vars, expected {num_vars}",
                p.num_vars()
            )));
        }
    }

    let n_polys = polys.len();
    let domain_len = 1usize << num_vars;
    let mut point_vals = vec![Fp3::ZERO; n_polys];
    let mut claimed_sum = Fp3::ZERO;
    for idx in 0..domain_len {
        for (p_idx, p) in polys.iter().enumerate() {
            point_vals[p_idx] = p.evals()[idx];
        }
        claimed_sum += combine(&point_vals);
    }

    absorb_sumcheck_header(transcript, num_vars, max_degree, claimed_sum);

    let mut round_polys = Vec::with_capacity(num_vars);
    let mut challenges = Vec::with_capacity(num_vars);
    let mut ys = vec![Fp3::ZERO; max_degree + 1];
    let mut p_cur = vec![Fp3::ZERO; n_polys];
    let mut p_step = vec![Fp3::ZERO; n_polys];
    let mut current_claim = claimed_sum;

    for round in 0..num_vars {
        ys.fill(Fp3::ZERO);
        let half = polys[0].evals().len() / 2;
        for m in 0..half {
            for (p_idx, p) in polys.iter().enumerate() {
                let ev = p.evals();
                let v0 = ev[2 * m];
                let v1 = ev[2 * m + 1];
                p_cur[p_idx] = v0;
                p_step[p_idx] = v1 - v0;
            }
            // Evaluate at X = 0, 1, ..., max_degree incrementally using p(k+1) = p(k) + step.
            for y_slot in &mut ys {
                *y_slot += combine(&p_cur);
                for p_idx in 0..n_polys {
                    p_cur[p_idx] += p_step[p_idx];
                }
            }
        }
        if ys[0] + ys[1] != current_claim {
            return Err(IopError::RoundSumMismatch { round });
        }
        let poly = UnivariatePoly::interpolate_from_consecutive_evals(&ys)?;
        absorb_round_poly(transcript, &poly);
        let r = transcript.squeeze_fp3(b"sc_r");
        current_claim = poly.eval(r);
        for p in &mut polys {
            p.bind_lsb_in_place(r)?;
        }
        round_polys.push(poly);
        challenges.push(r);
    }

    let mut final_evals = Vec::with_capacity(n_polys);
    for p in &polys {
        final_evals.push(p.constant_value()?);
    }
    if combine(&final_evals) != current_claim {
        return Err(IopError::FinalEvalMismatch);
    }
    Ok(GeneralSumcheckOutput {
        claimed_sum,
        proof: SumcheckProof { round_polys },
        challenges,
        final_evals,
    })
}

/// Verifies a multilinear sumcheck proof over `Fp3`.
///
/// Enforces exact round count, exact degree bound (`coeffs.len() == max_degree + 1`),
/// `g_i(0) + g_i(1) == current_claim` in every round, and strict absorb-before-squeeze
/// transcript ordering. Caller MUST verify `final_claim == oracle_eval(&challenges)`.
pub fn verify_sumcheck(
    claimed_sum: Fp3,
    num_vars: usize,
    max_degree: usize,
    proof: &SumcheckProof,
    transcript: &mut impl Transcript,
) -> Result<SumcheckVerification, IopError> {
    if max_degree > MAX_SUMCHECK_DEGREE || (num_vars > 0 && max_degree == 0) {
        return Err(IopError::InvalidDegree(max_degree));
    }
    if proof.round_polys.len() != num_vars {
        return Err(IopError::RoundCountMismatch {
            expected: num_vars,
            actual: proof.round_polys.len(),
        });
    }

    absorb_sumcheck_header(transcript, num_vars, max_degree, claimed_sum);

    let mut current_claim = claimed_sum;
    let mut challenges = Vec::with_capacity(num_vars);
    let expected_len = max_degree + 1;

    for (round, poly) in proof.round_polys.iter().enumerate() {
        if poly.coeffs.len() != expected_len {
            return Err(IopError::RoundPolyDegreeMismatch {
                round,
                expected: expected_len,
                actual: poly.coeffs.len(),
            });
        }
        let sum_01 = poly.eval(Fp3::ZERO) + poly.eval(Fp3::ONE);
        if sum_01 != current_claim {
            return Err(IopError::RoundSumMismatch { round });
        }
        absorb_round_poly(transcript, poly);
        let r = transcript.squeeze_fp3(b"sc_r");
        current_claim = poly.eval(r);
        challenges.push(r);
    }

    Ok(SumcheckVerification {
        challenges,
        final_claim: current_claim,
    })
}

pub(crate) fn absorb_sumcheck_header(
    transcript: &mut impl Transcript,
    num_vars: usize,
    max_degree: usize,
    claimed_sum: Fp3,
) {
    transcript.absorb_u64(b"sc_num_vars", num_vars as u64);
    transcript.absorb_u64(b"sc_max_deg", max_degree as u64);
    transcript.absorb_fp3(b"sc_claim", claimed_sum);
}

pub(crate) fn absorb_round_poly(transcript: &mut impl Transcript, poly: &UnivariatePoly) {
    transcript.absorb_u64(b"sc_poly_len", poly.coeffs.len() as u64);
    for &c in &poly.coeffs {
        transcript.absorb_fp3(b"sc_c", c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_mle(n: usize, seed: u64) -> MleFp3 {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_fp = || -> Fp {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            Fp::from_u64_reduce(s)
        };
        let evals = (0..(1usize << n))
            .map(|_| Fp3::new(next_fp(), next_fp(), next_fp()))
            .collect();
        MleFp3::new(evals).unwrap()
    }

    #[test]
    fn transcript_domain_separation_prevents_label_boundary_collisions() {
        let mut t1 = Blake3Transcript::new(b"test");
        t1.absorb_bytes(b"ab", b"c");
        let c1 = t1.squeeze_fp3(b"r");

        let mut t2 = Blake3Transcript::new(b"test");
        t2.absorb_bytes(b"a", b"bc");
        let c2 = t2.squeeze_fp3(b"r");
        assert_ne!(c1, c2);

        // Consecutive squeezes with identical label must produce distinct challenges.
        let c3 = t1.squeeze_fp3(b"r");
        assert_ne!(c1, c3);

        // Rejection sampling skips any u64 >= GOLDILOCKS_MODULUS without modulo bias.
        let mut draws = [
            GOLDILOCKS_MODULUS,
            u64::MAX,
            5,
            GOLDILOCKS_MODULUS + 17,
            7,
            9,
        ]
        .into_iter();
        let sampled = sample_fp3_rejection(|| draws.next().unwrap());
        assert_eq!(
            sampled,
            Fp3::new(
                Fp::from_canonical_u64(5).unwrap(),
                Fp::from_canonical_u64(7).unwrap(),
                Fp::from_canonical_u64(9).unwrap(),
            )
        );

        // Cross-check crate blake3 against the exact multi-chunk test vectors pinned in the Python oracle.
        let vec_2048: Vec<u8> = (0..2048).map(|i| (i % 251) as u8).collect();
        let vec_4096: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            blake3::hash(&vec_2048).to_hex().as_str(),
            "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"
        );
        assert_eq!(
            blake3::hash(&vec_4096).to_hex().as_str(),
            "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"
        );
    }

    #[test]
    fn univariate_interpolation_matches_exact_polynomials_across_degrees() {
        for deg in [0usize, 1, 2, 3, 4, 8, 16] {
            let coeffs: Vec<Fp3> = (0..=deg)
                .map(|k| {
                    Fp3::new(
                        Fp::from_u64_reduce(k as u64 * 13 + 1),
                        Fp::from_u64_reduce(k as u64 * 29 + 3),
                        Fp::from_u64_reduce(k as u64 * 53 + 7),
                    )
                })
                .collect();
            let orig = UnivariatePoly { coeffs };
            let ys: Vec<Fp3> = (0..=deg)
                .map(|k| orig.eval(Fp3::from_base(Fp::from_u64_reduce(k as u64))))
                .collect();
            let interp = UnivariatePoly::interpolate_from_consecutive_evals(&ys).unwrap();
            assert_eq!(interp, orig);
        }
    }

    #[test]
    fn product_and_general_sumcheck_verify_and_reject_cheating_provers() {
        let f = sample_mle(5, 11);
        let g = sample_mle(5, 22);
        let h = sample_mle(5, 33);

        // 1) Honest degree-2 product sumcheck.
        let mut pt = Blake3Transcript::new(b"prod-test");
        let out = prove_sumcheck_product(f.clone(), g.clone(), &mut pt).unwrap();
        let mut vt = Blake3Transcript::new(b"prod-test");
        let ver = verify_sumcheck(out.claimed_sum, 5, 2, &out.proof, &mut vt).unwrap();
        assert_eq!(ver.challenges, out.challenges);
        assert_eq!(ver.final_claim, f.eval(&ver.challenges).unwrap() * g.eval(&ver.challenges).unwrap());

        // 2) Cheat: tamper with round 2 polynomial constant term -> RoundSumMismatch.
        let mut bad_sum = out.proof.clone();
        bad_sum.round_polys[2].coeffs[0] += Fp3::ONE;
        let mut vt_bad = Blake3Transcript::new(b"prod-test");
        assert_eq!(
            verify_sumcheck(out.claimed_sum, 5, 2, &bad_sum, &mut vt_bad),
            Err(IopError::RoundSumMismatch { round: 2 })
        );

        // 3) Cheat: wrong degree (extra coeff) -> RoundPolyDegreeMismatch.
        let mut bad_deg = out.proof.clone();
        bad_deg.round_polys[1].coeffs.push(Fp3::ZERO);
        let mut vt_deg = Blake3Transcript::new(b"prod-test");
        assert_eq!(
            verify_sumcheck(out.claimed_sum, 5, 2, &bad_deg, &mut vt_deg),
            Err(IopError::RoundPolyDegreeMismatch {
                round: 1,
                expected: 3,
                actual: 4
            })
        );

        // 4) Cheat: truncated rounds -> RoundCountMismatch.
        let mut trunc = out.proof.clone();
        trunc.round_polys.pop();
        let mut vt_tr = Blake3Transcript::new(b"prod-test");
        assert_eq!(
            verify_sumcheck(out.claimed_sum, 5, 2, &trunc, &mut vt_tr),
            Err(IopError::RoundCountMismatch {
                expected: 5,
                actual: 4
            })
        );

        // 5) Honest degree-3 general sumcheck: sum_x f(x) * g(x) * h(x) + f(x)^3.
        let combine = |v: &[Fp3]| v[0] * v[1] * v[2] + v[0] * v[0] * v[0];
        let mut pt3 = Blake3Transcript::new(b"gen-deg3");
        let out3 = prove_sumcheck_general(5, 3, vec![f.clone(), g.clone(), h.clone()], combine, &mut pt3).unwrap();
        let mut vt3 = Blake3Transcript::new(b"gen-deg3");
        let ver3 = verify_sumcheck(out3.claimed_sum, 5, 3, &out3.proof, &mut vt3).unwrap();
        let expected_final = combine(&[
            f.eval(&ver3.challenges).unwrap(),
            g.eval(&ver3.challenges).unwrap(),
            h.eval(&ver3.challenges).unwrap(),
        ]);
        assert_eq!(ver3.final_claim, expected_final);

        // 6) Zero-variable sumcheck base case.
        let f0 = MleFp3::new(vec![Fp3::from_base(Fp::from_u64_reduce(7))]).unwrap();
        let g0 = MleFp3::new(vec![Fp3::from_base(Fp::from_u64_reduce(9))]).unwrap();
        let mut pt0 = Blake3Transcript::new(b"zero-vars");
        let out0 = prove_sumcheck_product(f0, g0, &mut pt0).unwrap();
        let mut vt0 = Blake3Transcript::new(b"zero-vars");
        let ver0 = verify_sumcheck(out0.claimed_sum, 0, 2, &out0.proof, &mut vt0).unwrap();
        assert!(ver0.challenges.is_empty());
        assert_eq!(ver0.final_claim, Fp3::from_base(Fp::from_u64_reduce(63)));

        // 7) Caller passing combine of degree > max_degree is caught immediately by prover self-check.
        let mut pt_bad_deg = Blake3Transcript::new(b"gen-bad-deg");
        assert!(prove_sumcheck_general(5, 2, vec![f, g, h], combine, &mut pt_bad_deg).is_err());
    }
}
