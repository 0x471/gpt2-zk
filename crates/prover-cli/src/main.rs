//! `prover-cli` - model checking, commitment, proving, perturbation, and scoring CLI.

use std::env;
use std::process;
use std::time::Instant;

use field_iop::{
    ArgmaxProof, ArgmaxSpec, ArgmaxWitness, BatchedMatMulCommitments, BatchedMatMulProof,
    Blake3Transcript, CausalSoftmaxSpec, CircuitAuxWitness, CircuitProof, CircuitSpec, ColScope,
    DualDomainAuxWitness, DualDomainProof, DualDomainSpec, Fp, Fp3, GOLDILOCKS_MODULUS,
    LayerNormSpec, LogUpProof, LogUpTable, LogUpWitness, MAX_ROUND_RNE_BOUND, MatMulCommitments,
    MatMulProof, MatMulSpec, MatrixFp, MleFp, MleFp3, PolyExpr, PubColSpec, RoundRneSpec,
    RowAlignmentSpec, SparseLookupCommitments, SparseLookupOracles, SparseLookupProof,
    SparseLookupSpec, SumcheckProof, Transcript, UnaryOpSpec, VarRef, ZeroCheckProof,
    argmax_below_eval, bf16_add_bits, bf16_align_to_mu, bf16_mul_bits, bf16_ord_key,
    build_argmax_circuit, build_bf16_add_circuit, build_bf16_mul_circuit,
    build_causal_softmax_circuit, build_exp_nonpos_circuit, build_gelu_new_circuit,
    build_layernorm_circuit, build_recip_circuit, build_round_rne_circuit,
    build_row_alignment_circuit, build_rsqrt_circuit, build_v_q20_circuit,
    build_wte_lookup_outputs, causal_indicator_eval, eval_exp_nonpos_bf16_bits,
    eval_gelu_new_bf16_bits, eval_layernorm_row_bits, eval_recip_bf16_bits, eval_rsqrt_bf16_bits,
    eval_strict_lowest_argmax, matmul_fp, prefix_lt_eval, prove_argmax, prove_batched_matmul,
    prove_bf16_add, prove_bf16_mul, prove_causal_softmax, prove_exp_nonpos, prove_gelu_new,
    prove_layernorm, prove_matmul, prove_recip, prove_round_rne, prove_row_alignment, prove_rsqrt,
    prove_sparse_wte_lookup, prove_sumcheck_general, prove_v_q20, verify_argmax,
    verify_argmax_against_witnesses, verify_batched_matmul_against_matrices,
    verify_causal_softmax_against_witnesses, verify_gelu_new_against_witnesses,
    verify_layernorm_against_witnesses, verify_matmul_against_matrices,
    verify_sparse_wte_lookup_against_oracles, verify_v_q20_against_witnesses,
};
use gpt2_model::bf16::{align_bf16_to_mu, round_scaled_i128_to_bf16};
use gpt2_model::poly::{exp_nonpos_bf16, gelu_new_bf16, recip_bf16, rsqrt_bf16};
use gpt2_model::{
    Bf16, Gpt2Config, Gpt2Model, Gpt2Weights, LayerNormWeights, align_bf16_row, argmax_bf16,
    bf16_add, bf16_mul, layernorm_row,
};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        let cfg = Gpt2Config::gpt2_small();
        println!(
            "gpt2-zk prover-cli: L={}, d={}, V={}, Goldilocks p={}",
            cfg.n_layers, cfg.d_model, cfg.vocab_size, GOLDILOCKS_MODULUS
        );
        println!("usage: prover-cli generate <model.safetensors> <comma_separated_prompt_ids> <n_reply>");
        println!("       prover-cli teacher-forced <model.safetensors> <comma_separated_seq_ids> <logit_start> [logit_end]");
        println!("       prover-cli m2-oracle-dump");
        println!("       prover-cli m2-gpt2-check <model.safetensors>");
        println!("       prover-cli m3-oracle-dump");
        println!("       prover-cli m3-gpt2-check <model.safetensors>");
        return;
    }

    let res = match args[1].as_str() {
        "generate" => cmd_generate(&args[2..]),
        "teacher-forced" => cmd_teacher_forced(&args[2..]),
        "m2-oracle-dump" => cmd_m2_oracle_dump(),
        "m2-gpt2-check" => cmd_m2_gpt2_check(&args[2..]),
        "m3-oracle-dump" => cmd_m3_oracle_dump(),
        "m3-gpt2-check" => cmd_m3_gpt2_check(&args[2..]),
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn parse_ids(csv: &str) -> Result<Vec<u32>, String> {
    if csv.trim().is_empty() {
        return Err("empty token id list".into());
    }
    csv.split(',')
        .map(|s| s.trim().parse::<u32>().map_err(|e| format!("bad token id '{s}': {e}")))
        .collect()
}

fn cmd_generate(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("usage: generate <model.safetensors> <prompt_ids_csv> <n_reply>".into());
    }
    let prompt = parse_ids(&args[1])?;
    let n_reply: usize = args[2]
        .parse()
        .map_err(|e| format!("bad n_reply '{}': {e}", args[2]))?;

    let weights = Gpt2Weights::from_safetensors_file(&args[0], Gpt2Config::gpt2_small())
        .map_err(|e| e.to_string())?;
    let model = Gpt2Model::new(weights).map_err(|e| e.to_string())?;
    let (reply, top_logits) = model
        .generate_greedy_kv_with_logits(&prompt, n_reply)
        .map_err(|e| e.to_string())?;

    let joined: Vec<String> = reply.iter().map(ToString::to_string).collect();
    let top_bits: Vec<String> = top_logits
        .iter()
        .map(|b| format!("{:04x}", b.to_bits()))
        .collect();
    println!("reply={}", joined.join(","));
    println!("top_bits={}", top_bits.join(","));
    Ok(())
}

fn cmd_teacher_forced(args: &[String]) -> Result<(), String> {
    if args.len() != 3 && args.len() != 4 {
        return Err("usage: teacher-forced <model.safetensors> <seq_ids_csv> <logit_start> [logit_end]".into());
    }
    let seq = parse_ids(&args[1])?;
    let logit_start: usize = args[2]
        .parse()
        .map_err(|e| format!("bad logit_start '{}': {e}", args[2]))?;
    let logit_end: usize = if args.len() == 4 {
        args[3]
            .parse()
            .map_err(|e| format!("bad logit_end '{}': {e}", args[3]))?
    } else {
        seq.len()
    };

    let weights = Gpt2Weights::from_safetensors_file(&args[0], Gpt2Config::gpt2_small())
        .map_err(|e| e.to_string())?;
    let model = Gpt2Model::new(weights).map_err(|e| e.to_string())?;
    let out = model
        .forward_teacher_forced_range(&seq, logit_start, logit_end, false)
        .map_err(|e| e.to_string())?;

    let joined: Vec<String> = out.top_tokens.iter().map(ToString::to_string).collect();
    println!("top={}", joined.join(","));
    let v = Gpt2Config::gpt2_small().vocab_size;
    let top_logits: Vec<String> = out
        .top_tokens
        .iter()
        .enumerate()
        .map(|(p, &tok)| format!("{:.6}", out.logits[p * v + tok as usize].to_f32()))
        .collect();
    let top_bits: Vec<String> = out
        .top_tokens
        .iter()
        .enumerate()
        .map(|(p, &tok)| format!("{:04x}", out.logits[p * v + tok as usize].to_bits()))
        .collect();
    println!("top_logits={}", top_logits.join(","));
    println!("top_bits={}", top_bits.join(","));
    Ok(())
}

fn json_fp3(x: Fp3) -> String {
    let [c0, c1, c2] = x.coeffs();
    format!(
        "[{},{},{}]",
        c0.as_canonical_u64(),
        c1.as_canonical_u64(),
        c2.as_canonical_u64()
    )
}

fn json_fp_slice(xs: &[Fp]) -> String {
    let items: Vec<String> = xs.iter().map(|x| x.as_canonical_u64().to_string()).collect();
    format!("[{}]", items.join(","))
}

fn json_fp3_slice(xs: &[Fp3]) -> String {
    let items: Vec<String> = xs.iter().map(|&x| json_fp3(x)).collect();
    format!("[{}]", items.join(","))
}

fn json_sumcheck(proof: &SumcheckProof) -> String {
    let polys: Vec<String> = proof
        .round_polys
        .iter()
        .map(|p| json_fp3_slice(&p.coeffs))
        .collect();
    format!("[{}]", polys.join(","))
}

fn json_matmul_spec(spec: &MatMulSpec) -> String {
    format!(
        "{{\"real_m\":{},\"real_k\":{},\"real_n\":{},\"row_vars\":{},\"k_vars\":{},\"col_vars\":{},\"right_transposed\":{}}}",
        spec.real_m,
        spec.real_k,
        spec.real_n,
        spec.row_vars,
        spec.k_vars,
        spec.col_vars,
        spec.right_transposed
    )
}

fn json_matmul_proof(proof: &MatMulProof) -> String {
    format!(
        "{{\"claimed_c\":{},\"round_polys\":{},\"eval_a\":{},\"eval_b\":{}}}",
        json_fp3(proof.claimed_c),
        json_sumcheck(&proof.sumcheck),
        json_fp3(proof.eval_a),
        json_fp3(proof.eval_b)
    )
}

fn json_batched_proof(proof: &BatchedMatMulProof) -> String {
    format!(
        "{{\"claimed_cs\":{},\"round_polys\":{},\"eval_as\":{},\"eval_bs\":{}}}",
        json_fp3_slice(&proof.claimed_cs),
        json_sumcheck(&proof.sumcheck),
        json_fp3_slice(&proof.eval_as),
        json_fp3_slice(&proof.eval_bs)
    )
}

fn json_sparse_proof(proof: &SparseLookupProof) -> String {
    format!(
        "{{\"claimed_e\":{},\"claimed_nu\":{},\"round_polys\":{},\"eval_w_emb\":{},\"eval_nu_v\":{}}}",
        json_fp3(proof.claimed_e),
        json_fp3(proof.claimed_nu),
        json_sumcheck(&proof.sumcheck),
        json_fp3(proof.eval_w_emb),
        json_fp3(proof.eval_nu_v)
    )
}

fn det_matrix(rows: usize, cols: usize, seed: u64) -> MatrixFp {
    let max_abs: i64 = (1i64 << 24) - 1;
    let span: u64 = (2 * max_abs + 1) as u64;
    let mut s = seed ^ 0xA076_1D64_78BD_642F;
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = ((s % span) as i64) - max_abs;
        data.push(Fp::from_signed_i64(v).unwrap());
    }
    if data.len() >= 2 {
        data[0] = Fp::from_signed_i64(max_abs).unwrap();
        data[1] = Fp::from_signed_i64(-max_abs).unwrap();
    }
    MatrixFp::from_dense_row_major(rows, cols, &data).unwrap()
}

fn det_mle_fp3(num_vars: usize, seed: u64) -> MleFp3 {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_fp = || -> Fp {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        Fp::from_u64_reduce(s)
    };
    let evals = (0..(1usize << num_vars))
        .map(|_| Fp3::new(next_fp(), next_fp(), next_fp()))
        .collect();
    MleFp3::new(evals).unwrap()
}

fn cmd_m2_oracle_dump() -> Result<(), String> {
    // 1) Fp3 reference vectors (including Frobenius u^p and inversion).
    let a3 = Fp3::new(
        Fp::from_canonical_u64(GOLDILOCKS_MODULUS - 7).unwrap(),
        Fp::from_canonical_u64(1_234_567_890_123_456_789).unwrap(),
        Fp::from_canonical_u64(42).unwrap(),
    );
    let b3 = Fp3::new(
        Fp::from_canonical_u64(9_876_543_210_987_654_321).unwrap(),
        Fp::from_canonical_u64(GOLDILOCKS_MODULUS - 1).unwrap(),
        Fp::from_canonical_u64((1u64 << 32) + 5).unwrap(),
    );
    let u = Fp3::new(Fp::ZERO, Fp::ONE, Fp::ZERO);
    let u_p = u.pow(u128::from(GOLDILOCKS_MODULUS));

    // 2) Degree-3 general sumcheck: sum_x f(x)*g(x)*h(x) + f(x)^3 over 4 vars.
    let sc_f = det_mle_fp3(4, 101);
    let sc_g = det_mle_fp3(4, 202);
    let sc_h = det_mle_fp3(4, 303);
    let mut tr_gen = Blake3Transcript::new(b"oracle-gen-deg3");
    let out_gen = prove_sumcheck_general(
        4,
        3,
        vec![sc_f.clone(), sc_g.clone(), sc_h.clone()],
        |v| v[0] * v[1] * v[2] + v[0] * v[0] * v[0],
        &mut tr_gen,
    )
    .map_err(|e| e.to_string())?;
    let gen_post = tr_gen.squeeze_fp3(b"oracle_post");

    // 3) Standard non-power-of-2 Thaler MatMul: 5x7 * 7x6.
    let mm_a = det_matrix(5, 7, 11);
    let mm_b = det_matrix(7, 6, 22);
    let mm_c = matmul_fp(&mm_a, &mm_b, false).map_err(|e| e.to_string())?;
    let mm_spec = MatMulSpec::new(5, 7, 6, false).map_err(|e| e.to_string())?;
    let mm_com = MatMulCommitments::from_matrices(&mm_a, &mm_b, &mm_c);
    let mut tr_mm = Blake3Transcript::new(b"oracle-mm-std");
    let mm_proof = prove_matmul(&mm_spec, &mm_a, &mm_b, &mm_c, &mm_com, b"vk-std-v1", &mut tr_mm)
        .map_err(|e| e.to_string())?;
    let mm_post = tr_mm.squeeze_fp3(b"oracle_post");

    // 4) Transposed non-power-of-2 Thaler MatMul: 5x7 * (9x7)^T.
    let mmt_b = det_matrix(9, 7, 33);
    let mmt_c = matmul_fp(&mm_a, &mmt_b, true).map_err(|e| e.to_string())?;
    let mmt_spec = MatMulSpec::new(5, 7, 9, true).map_err(|e| e.to_string())?;
    let mmt_com = MatMulCommitments::from_matrices(&mm_a, &mmt_b, &mmt_c);
    let mut tr_mmt = Blake3Transcript::new(b"oracle-mm-trans");
    let mmt_proof = prove_matmul(
        &mmt_spec,
        &mm_a,
        &mmt_b,
        &mmt_c,
        &mmt_com,
        b"vk-trans-v1",
        &mut tr_mmt,
    )
    .map_err(|e| e.to_string())?;
    let mmt_post = tr_mmt.squeeze_fp3(b"oracle_post");

    // 5) 12-head batched Q*K^T (transposed) and P*V (standard).
    let bmm_qkt_spec = MatMulSpec::new(5, 6, 5, true).map_err(|e| e.to_string())?;
    let mut qs = Vec::new();
    let mut ks = Vec::new();
    let mut ss = Vec::new();
    for h in 0..12u64 {
        let q = det_matrix(5, 6, 400 + h);
        let k = det_matrix(5, 6, 500 + h);
        let s = matmul_fp(&q, &k, true).map_err(|e| e.to_string())?;
        qs.push(q);
        ks.push(k);
        ss.push(s);
    }
    let qkt_com = BatchedMatMulCommitments::from_matrices(&qs, &ks, &ss).map_err(|e| e.to_string())?;
    let mut tr_qkt = Blake3Transcript::new(b"oracle-bmm-qkt");
    let qkt_proof = prove_batched_matmul(
        &bmm_qkt_spec,
        &qs,
        &ks,
        &ss,
        &qkt_com,
        b"layer0-e05",
        &mut tr_qkt,
    )
    .map_err(|e| e.to_string())?;
    let qkt_post = tr_qkt.squeeze_fp3(b"oracle_post");

    let bmm_pv_spec = MatMulSpec::new(5, 5, 6, false).map_err(|e| e.to_string())?;
    let mut ps = Vec::new();
    let mut vs = Vec::new();
    let mut os = Vec::new();
    for h in 0..12u64 {
        let p = det_matrix(5, 5, 600 + h);
        let v = det_matrix(5, 6, 700 + h);
        let o = matmul_fp(&p, &v, false).map_err(|e| e.to_string())?;
        ps.push(p);
        vs.push(v);
        os.push(o);
    }
    let pv_com = BatchedMatMulCommitments::from_matrices(&ps, &vs, &os).map_err(|e| e.to_string())?;
    let mut tr_pv = Blake3Transcript::new(b"oracle-bmm-pv");
    let pv_proof = prove_batched_matmul(
        &bmm_pv_spec,
        &ps,
        &vs,
        &os,
        &pv_com,
        b"layer0-e07",
        &mut tr_pv,
    )
    .map_err(|e| e.to_string())?;
    let pv_post = tr_pv.squeeze_fp3(b"oracle_post");

    // 6) Small sparse wte lookup (E01) + tied lm_head (E14) sharing exact W_emb.
    let lu_spec = SparseLookupSpec {
        active_len: 7,
        t_vars: 3,
        vocab_size: 53,
        v_vars: 6,
        d_real: 10,
        d_vars: 4,
    };
    let w_emb = det_matrix(lu_spec.vocab_size, lu_spec.d_real, 808);
    let mut nu_vals = vec![Fp::ZERO; 1 << lu_spec.v_vars];
    for (v, slot) in nu_vals.iter_mut().take(lu_spec.vocab_size).enumerate() {
        *slot = Fp::from_u64_reduce(110 + (v as u64 % 31));
    }
    let nu_v = MleFp::new(nu_vals).map_err(|e| e.to_string())?;
    let seq_in: [u32; 7] = [0, 52, 13, 52, 7, 1, 33];
    let (e_raw, nu_tok) =
        build_wte_lookup_outputs(&lu_spec, &seq_in, &w_emb, &nu_v).map_err(|e| e.to_string())?;
    let lu_oracles = SparseLookupOracles {
        w_emb: &w_emb,
        nu_v: &nu_v,
        e_raw: &e_raw,
        nu_tok: &nu_tok,
    };
    let lu_com = SparseLookupCommitments::from_oracles(lu_oracles);
    let mut tr_lu = Blake3Transcript::new(b"oracle-e01");
    let lu_proof =
        prove_sparse_wte_lookup(&lu_spec, &seq_in, lu_oracles, &lu_com, b"vk-e01-v1", &mut tr_lu)
            .map_err(|e| e.to_string())?;
    let lu_post = tr_lu.squeeze_fp3(b"oracle_post");

    let h_fin = det_matrix(4, lu_spec.d_real, 909);
    let logits = matmul_fp(&h_fin, &w_emb, true).map_err(|e| e.to_string())?;
    let lm_spec = MatMulSpec::new(4, lu_spec.d_real, lu_spec.vocab_size, true)
        .map_err(|e| e.to_string())?;
    let lm_com = MatMulCommitments::from_matrices(&h_fin, &w_emb, &logits);
    let mut tr_lm = Blake3Transcript::new(b"oracle-e14");
    let lm_proof =
        prove_matmul(&lm_spec, &h_fin, &w_emb, &logits, &lm_com, b"vk-e14-v1", &mut tr_lm)
            .map_err(|e| e.to_string())?;
    let lm_post = tr_lm.squeeze_fp3(b"oracle_post");

    // 7) Full 16-round GPT-2 vocab & context sparse wte lookup (V=50257->65536, T_active=1023->1024, d=2).
    let lu16_spec = SparseLookupSpec {
        active_len: 1023,
        t_vars: 10,
        vocab_size: 50_257,
        v_vars: 16,
        d_real: 2,
        d_vars: 1,
    };
    let w16_emb = det_matrix(lu16_spec.vocab_size, lu16_spec.d_real, 1616);
    let mut nu16_vals = vec![Fp::ZERO; 1 << lu16_spec.v_vars];
    for (v, slot) in nu16_vals.iter_mut().take(lu16_spec.vocab_size).enumerate() {
        *slot = Fp::from_u64_reduce(115 + (v as u64 % 29));
    }
    let nu16_v = MleFp::new(nu16_vals).map_err(|e| e.to_string())?;
    let seq16_in: Vec<u32> = (0..1023u32).map(|t| (t * 97 + 13) % 50_257).collect();
    let (e16_raw, nu16_tok) = build_wte_lookup_outputs(&lu16_spec, &seq16_in, &w16_emb, &nu16_v)
        .map_err(|e| e.to_string())?;
    let lu16_oracles = SparseLookupOracles {
        w_emb: &w16_emb,
        nu_v: &nu16_v,
        e_raw: &e16_raw,
        nu_tok: &nu16_tok,
    };
    let lu16_com = SparseLookupCommitments::from_oracles(lu16_oracles);
    let mut tr_lu16 = Blake3Transcript::new(b"oracle-e01-16r");
    let lu16_proof = prove_sparse_wte_lookup(
        &lu16_spec,
        &seq16_in,
        lu16_oracles,
        &lu16_com,
        b"vk-e01-16r",
        &mut tr_lu16,
    )
    .map_err(|e| e.to_string())?;
    let lu16_post = tr_lu16.squeeze_fp3(b"oracle_post");

    let qs_json: Vec<String> = qs.iter().map(|m| json_fp_slice(m.mle().evals())).collect();
    let ks_json: Vec<String> = ks.iter().map(|m| json_fp_slice(m.mle().evals())).collect();
    let ss_json: Vec<String> = ss.iter().map(|m| json_fp_slice(m.mle().evals())).collect();
    let ps_json: Vec<String> = ps.iter().map(|m| json_fp_slice(m.mle().evals())).collect();
    let vs_json: Vec<String> = vs.iter().map(|m| json_fp_slice(m.mle().evals())).collect();
    let os_json: Vec<String> = os.iter().map(|m| json_fp_slice(m.mle().evals())).collect();
    let seq_json: Vec<String> = seq_in.iter().map(ToString::to_string).collect();
    let seq16_json: Vec<String> = seq16_in.iter().map(ToString::to_string).collect();

    println!(
        "{{\
\"modulus\":{GOLDILOCKS_MODULUS},\
\"field_vec\":{{\"a\":{},\"b\":{},\"sum\":{},\"diff\":{},\"prod\":{},\"inv_a\":{},\"u_p\":{}}},\
\"general_sc\":{{\"tag\":\"oracle-gen-deg3\",\"num_vars\":4,\"max_degree\":3,\"f\":{},\"g\":{},\"h\":{},\"claimed_sum\":{},\"round_polys\":{},\"challenges\":{},\"final_evals\":{},\"post_challenge\":{}}},\
\"matmul_std\":{{\"tag\":\"oracle-mm-std\",\"binding\":\"vk-std-v1\",\"spec\":{},\"a\":{},\"b\":{},\"c\":{},\"proof\":{},\"post_challenge\":{}}},\
\"matmul_trans\":{{\"tag\":\"oracle-mm-trans\",\"binding\":\"vk-trans-v1\",\"spec\":{},\"a\":{},\"b\":{},\"c\":{},\"proof\":{},\"post_challenge\":{}}},\
\"batched_qkt\":{{\"tag\":\"oracle-bmm-qkt\",\"binding\":\"layer0-e05\",\"spec\":{},\"as\":[{}],\"bs\":[{}],\"cs\":[{}],\"proof\":{},\"post_challenge\":{}}},\
\"batched_pv\":{{\"tag\":\"oracle-bmm-pv\",\"binding\":\"layer0-e07\",\"spec\":{},\"as\":[{}],\"bs\":[{}],\"cs\":[{}],\"proof\":{},\"post_challenge\":{}}},\
\"sparse_lookup\":{{\"tag\":\"oracle-e01\",\"binding\":\"vk-e01-v1\",\"spec\":{{\"active_len\":{},\"t_vars\":{},\"vocab_size\":{},\"v_vars\":{},\"d_real\":{},\"d_vars\":{}}},\"seq_in\":[{}],\"w_emb\":{},\"nu_v\":{},\"e_raw\":{},\"nu_tok\":{},\"proof\":{},\"post_challenge\":{}}},\
\"sparse_lookup_16r\":{{\"tag\":\"oracle-e01-16r\",\"binding\":\"vk-e01-16r\",\"spec\":{{\"active_len\":{},\"t_vars\":{},\"vocab_size\":{},\"v_vars\":{},\"d_real\":{},\"d_vars\":{}}},\"seq_in\":[{}],\"w_emb\":{},\"nu_v\":{},\"e_raw\":{},\"nu_tok\":{},\"proof\":{},\"post_challenge\":{}}},\
\"tied_lm_head\":{{\"tag\":\"oracle-e14\",\"binding\":\"vk-e14-v1\",\"spec\":{},\"a\":{},\"c\":{},\"proof\":{},\"post_challenge\":{}}}\
}}",
        json_fp3(a3),
        json_fp3(b3),
        json_fp3(a3 + b3),
        json_fp3(a3 - b3),
        json_fp3(a3 * b3),
        json_fp3(a3.inv().unwrap()),
        json_fp3(u_p),
        json_fp3_slice(sc_f.evals()),
        json_fp3_slice(sc_g.evals()),
        json_fp3_slice(sc_h.evals()),
        json_fp3(out_gen.claimed_sum),
        json_sumcheck(&out_gen.proof),
        json_fp3_slice(&out_gen.challenges),
        json_fp3_slice(&out_gen.final_evals),
        json_fp3(gen_post),
        json_matmul_spec(&mm_spec),
        json_fp_slice(mm_a.mle().evals()),
        json_fp_slice(mm_b.mle().evals()),
        json_fp_slice(mm_c.mle().evals()),
        json_matmul_proof(&mm_proof),
        json_fp3(mm_post),
        json_matmul_spec(&mmt_spec),
        json_fp_slice(mm_a.mle().evals()),
        json_fp_slice(mmt_b.mle().evals()),
        json_fp_slice(mmt_c.mle().evals()),
        json_matmul_proof(&mmt_proof),
        json_fp3(mmt_post),
        json_matmul_spec(&bmm_qkt_spec),
        qs_json.join(","),
        ks_json.join(","),
        ss_json.join(","),
        json_batched_proof(&qkt_proof),
        json_fp3(qkt_post),
        json_matmul_spec(&bmm_pv_spec),
        ps_json.join(","),
        vs_json.join(","),
        os_json.join(","),
        json_batched_proof(&pv_proof),
        json_fp3(pv_post),
        lu_spec.active_len,
        lu_spec.t_vars,
        lu_spec.vocab_size,
        lu_spec.v_vars,
        lu_spec.d_real,
        lu_spec.d_vars,
        seq_json.join(","),
        json_fp_slice(w_emb.mle().evals()),
        json_fp_slice(nu_v.evals()),
        json_fp_slice(e_raw.mle().evals()),
        json_fp_slice(nu_tok.evals()),
        json_sparse_proof(&lu_proof),
        json_fp3(lu_post),
        lu16_spec.active_len,
        lu16_spec.t_vars,
        lu16_spec.vocab_size,
        lu16_spec.v_vars,
        lu16_spec.d_real,
        lu16_spec.d_vars,
        seq16_json.join(","),
        json_fp_slice(w16_emb.mle().evals()),
        json_fp_slice(nu16_v.evals()),
        json_fp_slice(e16_raw.mle().evals()),
        json_fp_slice(nu16_tok.evals()),
        json_sparse_proof(&lu16_proof),
        json_fp3(lu16_post),
        json_matmul_spec(&lm_spec),
        json_fp_slice(h_fin.mle().evals()),
        json_fp_slice(logits.mle().evals()),
        json_matmul_proof(&lm_proof),
        json_fp3(lm_post),
    );
    Ok(())
}

fn matmul_i32_to_matrix_fp(
    a_rows: &[i32],
    m: usize,
    k: usize,
    b_rows: &[i32],
    n: usize,
    right_transposed: bool,
) -> Result<MatrixFp, String> {
    let mut out = vec![Fp::ZERO; m * n];
    for i in 0..m {
        let a_row = &a_rows[i * k..(i + 1) * k];
        for j in 0..n {
            let mut acc = 0i64;
            if right_transposed {
                let b_row = &b_rows[j * k..(j + 1) * k];
                for kk in 0..k {
                    acc += i64::from(a_row[kk]) * i64::from(b_row[kk]);
                }
            } else {
                for kk in 0..k {
                    acc += i64::from(a_row[kk]) * i64::from(b_rows[kk * n + j]);
                }
            }
            out[i * n + j] = Fp::from_signed_i64(acc).map_err(|e| e.to_string())?;
        }
    }
    MatrixFp::from_dense_row_major(m, n, &out).map_err(|e| e.to_string())
}

fn cmd_m2_gpt2_check(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("usage: m2-gpt2-check <model.safetensors>".into());
    }
    let cfg = Gpt2Config::gpt2_small();
    let t_load = Instant::now();
    let weights = Gpt2Weights::from_safetensors_file(&args[0], cfg).map_err(|e| e.to_string())?;
    let model = Gpt2Model::new(weights).map_err(|e| e.to_string())?;
    let w = model.weights();
    println!(
        "loaded GPT-2 124M weights in {:.1} ms",
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    // Build a deterministic valid 1023-token GPT-2 sequence (active_len = 1023, padded slot 1023 = 0).
    let seq_in: Vec<u32> = (0..1023u32).map(|t| (t * 131 + 464) % 50_257).collect();

    // 1) FULL-SCALE E01: 16-round sparse wte lookup (V=50257->65536, d=768->1024, T_active=1023->1024).
    let lu_spec = SparseLookupSpec::gpt2_small();
    let w_emb_fp: Vec<Fp> = w
        .wte
        .cols()
        .iter()
        .map(|&v| Fp::from_signed_i64(i64::from(v)).unwrap())
        .collect();
    let w_emb = MatrixFp::from_dense_row_major(cfg.vocab_size, cfg.d_model, &w_emb_fp)
        .map_err(|e| e.to_string())?;
    let mut nu_v_vec = vec![Fp::ZERO; 1 << lu_spec.v_vars];
    for (v, &nu) in w.wte.col_exps().iter().enumerate() {
        nu_v_vec[v] = Fp::from_u64_reduce(u64::from(nu));
    }
    let nu_v = MleFp::new(nu_v_vec).map_err(|e| e.to_string())?;
    let (e_raw, nu_tok) =
        build_wte_lookup_outputs(&lu_spec, &seq_in, &w_emb, &nu_v).map_err(|e| e.to_string())?;
    let oracles = SparseLookupOracles {
        w_emb: &w_emb,
        nu_v: &nu_v,
        e_raw: &e_raw,
        nu_tok: &nu_tok,
    };

    let e01_com = SparseLookupCommitments::from_oracles(oracles);
    let t_e01_p = Instant::now();
    let mut pt_e01 = Blake3Transcript::new(b"gpt2-real-e01");
    let e01_proof =
        prove_sparse_wte_lookup(&lu_spec, &seq_in, oracles, &e01_com, b"gpt2-vk", &mut pt_e01)
            .map_err(|e| e.to_string())?;
    let e01_prove_ms = t_e01_p.elapsed().as_secs_f64() * 1000.0;

    let t_e01_v = Instant::now();
    let mut vt_e01 = Blake3Transcript::new(b"gpt2-real-e01");
    let _ = field_iop::verify_sparse_wte_lookup(
        &lu_spec,
        &seq_in,
        &e01_proof,
        &e01_com,
        b"gpt2-vk",
        &mut vt_e01,
    )
    .map_err(|e| e.to_string())?;
    let e01_verify_iop_ms = t_e01_v.elapsed().as_secs_f64() * 1000.0;

    let mut vt_e01_full = Blake3Transcript::new(b"gpt2-real-e01");
    let _ = verify_sparse_wte_lookup_against_oracles(
        &lu_spec,
        &seq_in,
        &e01_proof,
        oracles,
        b"gpt2-vk",
        &mut vt_e01_full,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "[E01] GPT-2 sparse wte lookup (V=50257->65536, d=768->1024, T=1023, 16 rounds): prove={e01_prove_ms:.1} ms, verify_iop={e01_verify_iop_ms:.2} ms, oracle_check=OK"
    );

    // Run real teacher-forced forward pass on seq_in to capture real Layer 0 + ln_f witnesses.
    // Capture logits for the final 64 reply positions [959..1023] for fast real-data E14 check,
    // while Layer 0 runs on the full 1023-token context!
    let t_fwd = Instant::now();
    let fwd = model
        .forward_teacher_forced_range(&seq_in, 959, 1023, true)
        .map_err(|e| e.to_string())?;
    println!(
        "captured real GPT-2 12-layer witness (T=1023) in {:.1} ms",
        t_fwd.elapsed().as_secs_f64() * 1000.0
    );

    // 2) FULL-SCALE E04: Layer 0 c_attn [1023, 768] x [768, 2816] (permuted QKV layout padded to [1024, 4096]).
    let blk0 = &fwd.blocks[0];
    let mut ln1_i32 = Vec::with_capacity(1023 * 768);
    for t in 0..1023 {
        let (_, aligned) = align_bf16_row(&blk0.ln1_out[t * 768..(t + 1) * 768]);
        ln1_i32.extend_from_slice(&aligned);
    }
    let ln1_fp: Vec<Fp> = ln1_i32
        .iter()
        .map(|&v| Fp::from_signed_i64(i64::from(v)).unwrap())
        .collect();
    let a_e04 = MatrixFp::from_dense_row_major(1023, 768, &ln1_fp).map_err(|e| e.to_string())?;

    // Permute W_qkv columns into lane = sec*1024 + h*64 + i (stored transposed as [2816, 768] -> [4096, 1024]).
    let c_attn_w = &w.blocks[0].c_attn;
    let qkv_real_cols = 2 * 1024 + 12 * 64; // 2816
    let mut w_qkv_t_i32 = vec![0i32; qkv_real_cols * 768];
    for sec in 0..3 {
        for h in 0..12 {
            for i in 0..64 {
                let src_col = sec * 768 + h * 64 + i;
                let dst_lane = sec * 1024 + h * 64 + i;
                w_qkv_t_i32[dst_lane * 768..(dst_lane + 1) * 768]
                    .copy_from_slice(c_attn_w.col(src_col));
            }
        }
    }
    let mut w_qkv_padded = vec![Fp::ZERO; 4096 * 1024];
    for lane in 0..qkv_real_cols {
        for k in 0..768 {
            w_qkv_padded[lane * 1024 + k] =
                Fp::from_signed_i64(i64::from(w_qkv_t_i32[lane * 768 + k])).unwrap();
        }
    }
    let b_e04 = MatrixFp::from_qkv_weights_transposed_checked(768, 10, w_qkv_padded)
        .map_err(|e| e.to_string())?;
    let c_e04_raw = matmul_i32_to_matrix_fp(&ln1_i32, 1023, 768, &w_qkv_t_i32, qkv_real_cols, true)?;
    let c_e04 = MatrixFp::from_qkv_permuted_checked(1023, 10, c_e04_raw.mle().evals().to_vec())
        .map_err(|e| e.to_string())?;
    let e04_spec = MatMulSpec::new(1023, 768, qkv_real_cols, true).map_err(|e| e.to_string())?;
    let e04_com = MatMulCommitments::from_matrices(&a_e04, &b_e04, &c_e04);

    let t_e04_p = Instant::now();
    let mut pt_e04 = Blake3Transcript::new(b"gpt2-real-e04");
    let e04_proof = prove_matmul(
        &e04_spec,
        &a_e04,
        &b_e04,
        &c_e04,
        &e04_com,
        b"gpt2-l0-e04",
        &mut pt_e04,
    )
    .map_err(|e| e.to_string())?;
    let e04_prove_ms = t_e04_p.elapsed().as_secs_f64() * 1000.0;

    let t_e04_v = Instant::now();
    let mut vt_e04 = Blake3Transcript::new(b"gpt2-real-e04");
    let _ = field_iop::verify_matmul(&e04_spec, &e04_proof, &e04_com, b"gpt2-l0-e04", &mut vt_e04)
        .map_err(|e| e.to_string())?;
    let e04_verify_iop_ms = t_e04_v.elapsed().as_secs_f64() * 1000.0;

    let mut vt_e04_full = Blake3Transcript::new(b"gpt2-real-e04");
    let _ = verify_matmul_against_matrices(
        &e04_spec,
        &e04_proof,
        &a_e04,
        &b_e04,
        &c_e04,
        b"gpt2-l0-e04",
        &mut vt_e04_full,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "[E04] GPT-2 L0 permuted c_attn (1023x768 * 2816x768^T, 10 rounds): prove={e04_prove_ms:.1} ms, verify_iop={e04_verify_iop_ms:.2} ms, oracle_check=OK"
    );

    // 3) FULL-SCALE E05: Layer 0 12-head batched Q * K^T (12 heads of 1023x64 * 1023x64^T).
    let mut q_mats = Vec::with_capacity(12);
    let mut k_mats = Vec::with_capacity(12);
    let mut s_mats = Vec::with_capacity(12);
    for h in 0..12 {
        let mut q_i32 = Vec::with_capacity(1023 * 64);
        let mut k_i32 = Vec::with_capacity(1023 * 64);
        for t in 0..1023 {
            let base = t * 2304;
            let (_, qa) = align_bf16_row(&blk0.qkv[base + h * 64..base + (h + 1) * 64]);
            let (_, ka) =
                align_bf16_row(&blk0.qkv[base + 768 + h * 64..base + 768 + (h + 1) * 64]);
            q_i32.extend_from_slice(&qa);
            k_i32.extend_from_slice(&ka);
        }
        let q_fp: Vec<Fp> = q_i32
            .iter()
            .map(|&v| Fp::from_signed_i64(i64::from(v)).unwrap())
            .collect();
        let k_fp: Vec<Fp> = k_i32
            .iter()
            .map(|&v| Fp::from_signed_i64(i64::from(v)).unwrap())
            .collect();
        let q_m = MatrixFp::from_dense_row_major(1023, 64, &q_fp).map_err(|e| e.to_string())?;
        let k_m = MatrixFp::from_dense_row_major(1023, 64, &k_fp).map_err(|e| e.to_string())?;
        let s_m = matmul_i32_to_matrix_fp(&q_i32, 1023, 64, &k_i32, 1023, true)?;
        q_mats.push(q_m);
        k_mats.push(k_m);
        s_mats.push(s_m);
    }
    let e05_spec = MatMulSpec::new(1023, 64, 1023, true).map_err(|e| e.to_string())?;
    let e05_com = BatchedMatMulCommitments::from_matrices(&q_mats, &k_mats, &s_mats)
        .map_err(|e| e.to_string())?;
    let t_e05_p = Instant::now();
    let mut pt_e05 = Blake3Transcript::new(b"gpt2-real-e05");
    let e05_proof = prove_batched_matmul(
        &e05_spec,
        &q_mats,
        &k_mats,
        &s_mats,
        &e05_com,
        b"gpt2-l0-e05",
        &mut pt_e05,
    )
    .map_err(|e| e.to_string())?;
    let e05_prove_ms = t_e05_p.elapsed().as_secs_f64() * 1000.0;

    let t_e05_v = Instant::now();
    let mut vt_e05 = Blake3Transcript::new(b"gpt2-real-e05");
    let _ = field_iop::verify_batched_matmul(
        &e05_spec,
        12,
        &e05_proof,
        &e05_com,
        b"gpt2-l0-e05",
        &mut vt_e05,
    )
    .map_err(|e| e.to_string())?;
    let e05_verify_iop_ms = t_e05_v.elapsed().as_secs_f64() * 1000.0;

    let mut vt_e05_full = Blake3Transcript::new(b"gpt2-real-e05");
    let _ = verify_batched_matmul_against_matrices(
        &e05_spec,
        &e05_proof,
        &q_mats,
        &k_mats,
        &s_mats,
        b"gpt2-l0-e05",
        &mut vt_e05_full,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "[E05] GPT-2 L0 12-head batched Q*K^T (12 x 1023x64 * 1023x64^T, 6 rounds): prove={e05_prove_ms:.1} ms, verify_iop={e05_verify_iop_ms:.2} ms, oracle_check=OK"
    );

    // 4) Tied E14 lm_head reusing the EXACT SAME w_emb MatrixFp as E01 (64 reply rows x 768 * 50257x768^T).
    let n_lm_rows = 64usize;
    let mut lnf_i32 = Vec::with_capacity(n_lm_rows * 768);
    for p in 0..n_lm_rows {
        let (_, aligned) = align_bf16_row(&fwd.ln_f_out[p * 768..(p + 1) * 768]);
        lnf_i32.extend_from_slice(&aligned);
    }
    let lnf_fp: Vec<Fp> = lnf_i32
        .iter()
        .map(|&v| Fp::from_signed_i64(i64::from(v)).unwrap())
        .collect();
    let h_e14 = MatrixFp::from_dense_row_major(n_lm_rows, 768, &lnf_fp).map_err(|e| e.to_string())?;
    let c_e14 = matmul_i32_to_matrix_fp(&lnf_i32, n_lm_rows, 768, w.wte.cols(), cfg.vocab_size, true)?;
    let e14_spec = MatMulSpec::new(n_lm_rows, 768, cfg.vocab_size, true).map_err(|e| e.to_string())?;
    let e14_com = MatMulCommitments::from_matrices(&h_e14, &w_emb, &c_e14);

    let t_e14_p = Instant::now();
    let mut pt_e14 = Blake3Transcript::new(b"gpt2-real-e14");
    let e14_proof = prove_matmul(
        &e14_spec,
        &h_e14,
        &w_emb,
        &c_e14,
        &e14_com,
        b"gpt2-e14",
        &mut pt_e14,
    )
    .map_err(|e| e.to_string())?;
    let e14_prove_ms = t_e14_p.elapsed().as_secs_f64() * 1000.0;

    let t_e14_v = Instant::now();
    let mut vt_e14 = Blake3Transcript::new(b"gpt2-real-e14");
    let _ = field_iop::verify_matmul(&e14_spec, &e14_proof, &e14_com, b"gpt2-e14", &mut vt_e14)
        .map_err(|e| e.to_string())?;
    let e14_verify_iop_ms = t_e14_v.elapsed().as_secs_f64() * 1000.0;

    let mut vt_e14_full = Blake3Transcript::new(b"gpt2-real-e14");
    let _ = verify_matmul_against_matrices(
        &e14_spec,
        &e14_proof,
        &h_e14,
        &w_emb,
        &c_e14,
        b"gpt2-e14",
        &mut vt_e14_full,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "[E14] GPT-2 tied lm_head (64x768 * 50257x768^T reusing E01 W_emb, 10 rounds): prove={e14_prove_ms:.1} ms, verify_iop={e14_verify_iop_ms:.2} ms, oracle_check=OK"
    );

    Ok(())
}

// ============================================================================
// M3 JSON serializers, exhaustive M1<->M3 parity check, oracle dump, GPT-2 check
// ============================================================================

fn json_u16_slice(xs: &[u16]) -> String {
    let items: Vec<String> = xs.iter().map(ToString::to_string).collect();
    format!("[{}]", items.join(","))
}

fn json_i64_slice(xs: &[i64]) -> String {
    let items: Vec<String> = xs.iter().map(ToString::to_string).collect();
    format!("[{}]", items.join(","))
}

fn json_u32_slice(xs: &[u32]) -> String {
    let items: Vec<String> = xs.iter().map(ToString::to_string).collect();
    format!("[{}]", items.join(","))
}

fn json_bytes_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2 + 2);
    s.push('"');
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s.push('"');
    s
}

fn json_scope(sc: ColScope) -> &'static str {
    match sc {
        ColScope::Full => "\"full\"",
        ColScope::High => "\"high\"",
        ColScope::Low => "\"low\"",
    }
}

fn json_pub_col(p: &PubColSpec) -> String {
    match p {
        PubColSpec::One => "{\"kind\":\"one\"}".into(),
        PubColSpec::RowRange { lo, hi } => format!("{{\"kind\":\"row_range\",\"lo\":{lo},\"hi\":{hi}}}"),
        PubColSpec::ColRange { lo, hi } => format!("{{\"kind\":\"col_range\",\"lo\":{lo},\"hi\":{hi}}}"),
        PubColSpec::ActiveRect {
            row_lo,
            row_hi,
            col_lo,
            col_hi,
        } => format!(
            "{{\"kind\":\"active_rect\",\"row_lo\":{row_lo},\"row_hi\":{row_hi},\"col_lo\":{col_lo},\"col_hi\":{col_hi}}}"
        ),
        PubColSpec::CausalTriangle { active_len } => {
            format!("{{\"kind\":\"causal_triangle\",\"active_len\":{active_len}}}")
        }
        PubColSpec::ArgmaxBelow { row_offset, y_star } => format!(
            "{{\"kind\":\"argmax_below\",\"row_offset\":{row_offset},\"y_star\":{}}}",
            json_u32_slice(y_star)
        ),
        PubColSpec::ExplicitTableCol(mle) => {
            format!("{{\"kind\":\"explicit\",\"evals\":{}}}", json_fp_slice(mle.evals()))
        }
    }
}

fn json_poly_expr(expr: &PolyExpr) -> String {
    let terms: Vec<String> = expr
        .terms
        .iter()
        .map(|m| {
            let vars: Vec<String> = m
                .vars
                .iter()
                .map(|v| match v {
                    VarRef::FpCol(i) => format!("[\"fp\",{i}]"),
                    VarRef::Fp3Col(i) => format!("[\"fp3\",{i}]"),
                    VarRef::PubCol(i) => format!("[\"pub\",{i}]"),
                })
                .collect();
            format!("{{\"c\":{},\"v\":[{}]}}", json_fp3(m.coeff), vars.join(","))
        })
        .collect();
    format!("[{}]", terms.join(","))
}

fn json_logup_table(t: &LogUpTable) -> String {
    let cols: Vec<String> = t.cols.iter().map(|c| json_fp_slice(c.evals())).collect();
    format!(
        "{{\"name\":\"{}\",\"table_vars\":{},\"width\":{},\"cols\":[{}]}}",
        t.name,
        t.table_vars,
        t.width,
        cols.join(",")
    )
}

fn json_circuit_spec(cs: &CircuitSpec) -> String {
    let scopes: Vec<&str> = cs.col_scopes.iter().copied().map(json_scope).collect();
    let pubs: Vec<String> = cs.pub_cols.iter().map(json_pub_col).collect();
    let cons: Vec<String> = cs.constraints.iter().map(json_poly_expr).collect();
    let tables: Vec<String> = cs.tables.iter().map(json_logup_table).collect();
    let lookups: Vec<String> = cs
        .lookups
        .iter()
        .map(|q| {
            let cids: Vec<String> = q.cols.iter().map(|c| c.0.to_string()).collect();
            let mask = match &q.active_mask {
                Some(m) => json_pub_col(m),
                None => "null".into(),
            };
            format!(
                "{{\"table\":{},\"cols\":[{}],\"mask\":{mask}}}",
                q.table.0,
                cids.join(",")
            )
        })
        .collect();
    format!(
        "{{\"low_vars\":{},\"high_vars\":{},\"col_scopes\":[{}],\"pub_cols\":[{}],\"constraints\":[{}],\"tables\":[{}],\"lookups\":[{}]}}",
        cs.low_vars,
        cs.high_vars,
        scopes.join(","),
        pubs.join(","),
        cons.join(","),
        tables.join(","),
        lookups.join(",")
    )
}

fn json_zc_proof(p: &ZeroCheckProof) -> String {
    let fp3s: Vec<String> = p
        .fp3_limb_evals
        .iter()
        .map(|limbs| format!("[{},{},{}]", json_fp3(limbs[0]), json_fp3(limbs[1]), json_fp3(limbs[2])))
        .collect();
    format!(
        "{{\"round_polys\":{},\"fp_evals\":{},\"fp3_limb_evals\":[{}]}}",
        json_sumcheck(&p.sumcheck),
        json_fp3_slice(&p.fp_evals),
        fp3s.join(",")
    )
}

fn json_logup_proof(p: &LogUpProof) -> String {
    let hq_coms: Vec<String> = p
        .helper_commitments
        .h_q_limbs
        .iter()
        .map(|l| {
            format!(
                "[{},{},{}]",
                json_bytes_hex(&l[0]),
                json_bytes_hex(&l[1]),
                json_bytes_hex(&l[2])
            )
        })
        .collect();
    let ht_com = format!(
        "[{},{},{}]",
        json_bytes_hex(&p.helper_commitments.h_t_limbs[0]),
        json_bytes_hex(&p.helper_commitments.h_t_limbs[1]),
        json_bytes_hex(&p.helper_commitments.h_t_limbs[2])
    );
    let hq_half: Vec<String> = p
        .h_q_half_limbs
        .iter()
        .map(|l| format!("[{},{},{}]", json_fp3(l[0]), json_fp3(l[1]), json_fp3(l[2])))
        .collect();
    let ht_half = format!(
        "[{},{},{}]",
        json_fp3(p.h_t_half_limbs[0]),
        json_fp3(p.h_t_half_limbs[1]),
        json_fp3(p.h_t_half_limbs[2])
    );
    format!(
        "{{\"h_q_coms\":[{}],\"h_t_com\":{ht_com},\"query_zc\":{},\"table_zc\":{},\"h_q_half\":[{}],\"h_t_half\":{ht_half}}}",
        hq_coms.join(","),
        json_zc_proof(&p.query_zc),
        json_zc_proof(&p.table_zc),
        hq_half.join(",")
    )
}

fn json_logup_witness(w: &LogUpWitness) -> String {
    let hq: Vec<String> = w
        .h_q_limbs
        .iter()
        .map(|l| {
            format!(
                "[{},{},{}]",
                json_fp_slice(l[0].evals()),
                json_fp_slice(l[1].evals()),
                json_fp_slice(l[2].evals())
            )
        })
        .collect();
    let ht = format!(
        "[{},{},{}]",
        json_fp_slice(w.h_t_limbs[0].evals()),
        json_fp_slice(w.h_t_limbs[1].evals()),
        json_fp_slice(w.h_t_limbs[2].evals())
    );
    format!(
        "{{\"m\":{},\"h_q\":[{}],\"h_t\":{ht}}}",
        json_fp_slice(w.multiplicity.evals()),
        hq.join(",")
    )
}

fn json_circuit_proof(p: &CircuitProof) -> String {
    let mc: Vec<String> = p
        .logup_mult_commitments
        .iter()
        .map(|c| json_bytes_hex(c))
        .collect();
    let lus: Vec<String> = p.logups.iter().map(json_logup_proof).collect();
    format!(
        "{{\"mult_coms\":[{}],\"zerocheck\":{},\"logups\":[{}]}}",
        mc.join(","),
        json_zc_proof(&p.zerocheck),
        lus.join(",")
    )
}

fn json_circuit_aux(a: &CircuitAuxWitness) -> String {
    let lus: Vec<String> = a.logups.iter().map(json_logup_witness).collect();
    format!("{{\"logups\":[{}]}}", lus.join(","))
}

fn json_mles(cols: &[MleFp]) -> String {
    let items: Vec<String> = cols.iter().map(|c| json_fp_slice(c.evals())).collect();
    format!("[{}]", items.join(","))
}

fn json_dual_spec(d: &DualDomainSpec) -> String {
    let col_json = match &d.col_circuit {
        Some(c) => json_circuit_spec(c),
        None => "null".into(),
    };
    let hw: Vec<String> = d
        .high_wires
        .iter()
        .map(|w| format!("[{},{}]", w.cell_col.0, w.source_col.0))
        .collect();
    let lw: Vec<String> = d
        .low_wires
        .iter()
        .map(|w| format!("[{},{}]", w.cell_col.0, w.source_col.0))
        .collect();
    let rs: Vec<String> = d
        .row_sums
        .iter()
        .map(|r| {
            let rc: Vec<String> = r
                .rhs_row_cols
                .iter()
                .map(|(cid, c)| format!("[{},{}]", cid.0, c.as_canonical_u64()))
                .collect();
            let rp: Vec<String> = r
                .rhs_row_pubs
                .iter()
                .map(|(p, c)| format!("[{},{}]", json_pub_col(p), c.as_canonical_u64()))
                .collect();
            format!(
                "{{\"cell_col\":{},\"rhs_row_cols\":[{}],\"rhs_row_pubs\":[{}]}}",
                r.cell_col.0,
                rc.join(","),
                rp.join(",")
            )
        })
        .collect();
    format!(
        "{{\"row_circuit\":{},\"col_circuit\":{col_json},\"cell_circuit\":{},\"high_wires\":[{}],\"low_wires\":[{}],\"row_sums\":[{}]}}",
        json_circuit_spec(&d.row_circuit),
        json_circuit_spec(&d.cell_circuit),
        hw.join(","),
        lw.join(","),
        rs.join(",")
    )
}

fn json_dual_proof(p: &DualDomainProof) -> String {
    let cp = match &p.col_proof {
        Some(c) => json_circuit_proof(c),
        None => "null".into(),
    };
    let rhs: Vec<String> = p
        .row_sum_rhs_evals
        .iter()
        .map(|v| json_fp3_slice(v))
        .collect();
    format!(
        "{{\"row_proof\":{},\"col_proof\":{cp},\"cell_proof\":{},\"rs_cell_half\":{},\"rs_rhs\":[{}]}}",
        json_circuit_proof(&p.row_proof),
        json_circuit_proof(&p.cell_proof),
        json_fp3_slice(&p.row_sum_cell_half_evals),
        rhs.join(",")
    )
}

fn json_dual_aux(a: &DualDomainAuxWitness) -> String {
    let ca = match &a.col_aux {
        Some(c) => json_circuit_aux(c),
        None => "null".into(),
    };
    format!(
        "{{\"row_aux\":{},\"col_aux\":{ca},\"cell_aux\":{}}}",
        json_circuit_aux(&a.row_aux),
        json_circuit_aux(&a.cell_aux)
    )
}

fn verify_m1_m3_exhaustive_bit_parity() -> Result<(), String> {
    // Cross-check ALL 65,025 canonical BF16 values across field-iop and gpt2-model so the two
    // decoupled crates can never drift by a single bit!
    for bits in 0u16..=u16::MAX {
        let Ok(bf) = Bf16::from_bits_canonical(bits) else {
            continue;
        };
        if bf16_ord_key(bits) != bf.ord_key() {
            return Err(format!("ord_key drift at 0x{bits:04X}"));
        }
        let g_iop = eval_gelu_new_bf16_bits(bits).map_err(|e| e.to_string())?;
        let g_m1 = gelu_new_bf16(bf).map_err(|e| e.to_string())?.to_bits();
        if g_iop != g_m1 {
            return Err(format!("gelu_new drift at 0x{bits:04X}: {g_iop:#06X} vs {g_m1:#06X}"));
        }
        if !bf.is_zero() && bf.sign() == 0 {
            let r_iop = eval_rsqrt_bf16_bits(bits).map_err(|e| e.to_string())?;
            let r_m1 = rsqrt_bf16(bf).map_err(|e| e.to_string())?.to_bits();
            if r_iop != r_m1 {
                return Err(format!("rsqrt drift at 0x{bits:04X}"));
            }
            let q_iop = eval_recip_bf16_bits(bits).map_err(|e| e.to_string())?;
            let q_m1 = recip_bf16(bf).map_err(|e| e.to_string())?.to_bits();
            if q_iop != q_m1 {
                return Err(format!("recip drift at 0x{bits:04X}"));
            }
        }
        if bf.is_zero() || bf.sign() != 0 {
            let e_iop = eval_exp_nonpos_bf16_bits(bits).map_err(|e| e.to_string())?;
            let e_m1 = exp_nonpos_bf16(bf).map_err(|e| e.to_string())?.to_bits();
            if e_iop != e_m1 {
                return Err(format!("exp_nonpos drift at 0x{bits:04X}"));
            }
        }
    }
    // Cross-check bf16_add, bf16_mul, align_bf16_to_mu, layernorm_row, argmax_bf16.
    let samples: [u16; 8] = [0x0000, 0x0080, 0x8080, 0x3F80, 0x3F81, 0xBF80, 0x453C, 0x3B80];
    for &a in &samples {
        let ba = Bf16::from_bits_canonical(a).unwrap();
        for &b in &samples {
            let bb = Bf16::from_bits_canonical(b).unwrap();
            if bf16_add_bits(a, b).unwrap() != bf16_add(ba, bb).unwrap().to_bits() {
                return Err(format!("bf16_add drift at {a:#06X}, {b:#06X}"));
            }
            if bf16_mul_bits(a, b).unwrap() != bf16_mul(ba, bb).unwrap().to_bits() {
                return Err(format!("bf16_mul drift at {a:#06X}, {b:#06X}"));
            }
        }
        let mu = ((a >> 7) & 0xFF) as u8;
        for delta in [0u8, 1, 16, 17, 23, 24] {
            if let Some(m) = mu.checked_add(delta)
                && m <= 254
                && bf16_align_to_mu(a, m) != align_bf16_to_mu(ba, m)
            {
                return Err(format!("align_bf16_to_mu drift at {a:#06X}, mu={m}"));
            }
        }
    }
    let ln_x: Vec<Bf16> = samples[..5]
        .iter()
        .map(|&b| Bf16::from_bits_canonical(b).unwrap())
        .collect();
    let ln_w = LayerNormWeights {
        gamma: vec![Bf16::from_bits_canonical(0x3F81).unwrap(); 5],
        beta: vec![Bf16::from_bits_canonical(0xBE40).unwrap(); 5],
    };
    let ln_m1: Vec<u16> = layernorm_row(&ln_x, &ln_w)
        .unwrap()
        .into_iter()
        .map(Bf16::to_bits)
        .collect();
    let ln_iop = eval_layernorm_row_bits(&samples[..5], &[0x3F81; 5], &[0xBE40; 5]).unwrap();
    if ln_m1 != ln_iop {
        return Err("layernorm_row drift between M1 and M3".into());
    }
    let am_m1 = argmax_bf16(&ln_x);
    let am_iop = eval_strict_lowest_argmax(&samples[..5]).unwrap();
    if am_m1 != am_iop {
        return Err("argmax drift between M1 and M3".into());
    }
    Ok(())
}

fn cmd_m3_oracle_dump() -> Result<(), String> {
    verify_m1_m3_exhaustive_bit_parity()?;

    // 1) Public indicator reference evals.
    let r_row = [
        Fp3::new(Fp::from_u64_reduce(7), Fp::from_u64_reduce(11), Fp::from_u64_reduce(13)),
        Fp3::new(Fp::from_u64_reduce(17), Fp::from_u64_reduce(19), Fp::from_u64_reduce(23)),
        Fp3::new(Fp::from_u64_reduce(29), Fp::from_u64_reduce(31), Fp::from_u64_reduce(37)),
    ];
    let r_col = [
        Fp3::new(Fp::from_u64_reduce(41), Fp::from_u64_reduce(43), Fp::from_u64_reduce(47)),
        Fp3::new(Fp::from_u64_reduce(53), Fp::from_u64_reduce(59), Fp::from_u64_reduce(61)),
        Fp3::new(Fp::from_u64_reduce(67), Fp::from_u64_reduce(71), Fp::from_u64_reduce(73)),
    ];
    let pref5 = prefix_lt_eval(&r_row, 5).map_err(|e| e.to_string())?;
    let causal5 = causal_indicator_eval(&r_row, &r_col, 5).map_err(|e| e.to_string())?;
    let am_below = argmax_below_eval(&r_row, &r_col, 2, &[1, 5, 0, 7]).map_err(|e| e.to_string())?;

    // 2) Standalone round_rne (B = 2^61 - 1, 8 edge cases).
    let rr_spec = RoundRneSpec {
        num_vars: 3,
        active_len: 7,
        bound: MAX_ROUND_RNE_BOUND,
    };
    let rr_vals: [i128; 7] = [
        0,
        257, // 128.5 tie-to-even -> 128
        259, // 129.5 tie-to-even -> 130
        511, // 255.5 carry -> 256
        -511,
        511, // FTZ at exp2 = -135
        i128::from(MAX_ROUND_RNE_BOUND),
    ];
    let rr_exp2s: [i32; 7] = [0, -1, -1, -1, -1, -135, -36];
    let rr_circ = build_round_rne_circuit(&rr_spec).map_err(|e| e.to_string())?;
    let mut tr_rr = Blake3Transcript::new(b"oracle-m3-round-rne");
    let (rr_proof, rr_cols, rr_aux, rr_out) =
        prove_round_rne(&rr_spec, &rr_vals, &rr_exp2s, b"m3-rr", &mut tr_rr)
            .map_err(|e| e.to_string())?;
    let rr_post = tr_rr.squeeze_fp3(b"oracle_post");

    // 3) bf16_add & bf16_mul.
    let bin_spec = field_iop::Bf16BinOpSpec {
        num_vars: 2,
        active_len: 3,
    };
    let ba_vals: [u16; 3] = [0x3F80, 0x3F81, 0x453C];
    let bb_vals: [u16; 3] = [0x3B80, 0x3B80, 0xC53C];
    let add_circ = build_bf16_add_circuit(&bin_spec, false).map_err(|e| e.to_string())?;
    let mut tr_add = Blake3Transcript::new(b"oracle-m3-add");
    let (add_proof, add_cols, add_aux, add_out) =
        prove_bf16_add(&bin_spec, &ba_vals, &bb_vals, false, b"m3-add", &mut tr_add)
            .map_err(|e| e.to_string())?;
    let add_post = tr_add.squeeze_fp3(b"oracle_post");

    let mul_circ = build_bf16_mul_circuit(&bin_spec).map_err(|e| e.to_string())?;
    let mut tr_mul = Blake3Transcript::new(b"oracle-m3-mul");
    let (mul_proof, mul_cols, mul_aux, mul_out) =
        prove_bf16_mul(&bin_spec, &ba_vals, &bb_vals, b"m3-mul", &mut tr_mul)
            .map_err(|e| e.to_string())?;
    let mul_post = tr_mul.squeeze_fp3(b"oracle_post");

    // 4) 4 nonlinearities + v_q20 (compact 4-lane active_len = 3/4 each).
    let u_spec = UnaryOpSpec {
        num_vars: 2,
        active_len: 4,
    };
    let pos_in: [u16; 4] = [0x3F80, 0x4000, 0x7E80, 0x3728];
    let rsq_c = build_rsqrt_circuit(&u_spec).map_err(|e| e.to_string())?;
    let mut tr_rsq = Blake3Transcript::new(b"oracle-m3-rsqrt");
    let (rsq_p, rsq_cols, rsq_aux, rsq_out) =
        prove_rsqrt(&u_spec, &pos_in, b"m3-rsq", &mut tr_rsq).map_err(|e| e.to_string())?;
    let rsq_post = tr_rsq.squeeze_fp3(b"oracle_post");

    let rec_c = build_recip_circuit(&u_spec).map_err(|e| e.to_string())?;
    let mut tr_rec = Blake3Transcript::new(b"oracle-m3-recip");
    let (rec_p, rec_cols, rec_aux, rec_out) =
        prove_recip(&u_spec, &pos_in, b"m3-rec", &mut tr_rec).map_err(|e| e.to_string())?;
    let rec_post = tr_rec.squeeze_fp3(b"oracle_post");

    let exp_in: [u16; 4] = [0x0000, 0xBF80, 0xC2AF, 0xC2B0];
    let exp_c = build_exp_nonpos_circuit(&u_spec).map_err(|e| e.to_string())?;
    let mut tr_exp = Blake3Transcript::new(b"oracle-m3-exp");
    let (exp_p, exp_cols, exp_aux, exp_out) =
        prove_exp_nonpos(&u_spec, &exp_in, b"m3-exp", &mut tr_exp).map_err(|e| e.to_string())?;
    let exp_post = tr_exp.squeeze_fp3(b"oracle_post");

    let gelu_in: [u16; 4] = [0xC080, 0x4080, 0x3F80, 0x8100];
    let gelu_c = build_gelu_new_circuit(&u_spec).map_err(|e| e.to_string())?;
    let mut tr_gelu = Blake3Transcript::new(b"oracle-m3-gelu");
    let (gelu_p, gelu_cols, gelu_aux, gelu_out) =
        prove_gelu_new(&u_spec, &gelu_in, b"m3-gelu", &mut tr_gelu).map_err(|e| e.to_string())?;
    let gelu_post = tr_gelu.squeeze_fp3(b"oracle_post");

    let vq_in: [u16; 4] = [0x3500, 0x3580, 0x3F80, 0xC6FF];
    let vq_c = build_v_q20_circuit(&u_spec).map_err(|e| e.to_string())?;
    let mut tr_vq = Blake3Transcript::new(b"oracle-m3-vq20");
    let (vq_p, vq_cols, vq_aux, vq_out) =
        prove_v_q20(&u_spec, &vq_in, b"m3-vq", &mut tr_vq).map_err(|e| e.to_string())?;
    let vq_post = tr_vq.squeeze_fp3(b"oracle_post");

    // 5) Row alignment (row_offset = 1, 3 x 9 inside 4 x 16, exercising ALL delta = 0, 16, 17, 23, 24
    //    positive and negative truncating right-shift boundaries at mu = 138!).
    let ra_spec = RowAlignmentSpec {
        row_offset: 1,
        real_rows: 3,
        real_cols: 9,
        row_vars: 2,
        col_vars: 4,
        shared_unmasked_input: false,
    };
    let ra_in: Vec<u16> = vec![
        0x453C, 0x3D7F, 0xBD7F, 0x3CFF, 0xBCFF, 0x39FF, 0xB9FF, 0x397F, 0xB97F,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0xBF80, 0x3F80, 0xC000, 0x3F81, 0x3B80, 0x0080, 0x8080, 0x0000, 0x3F80,
    ];
    let ra_c = build_row_alignment_circuit(&ra_spec).map_err(|e| e.to_string())?;
    let mut tr_ra = Blake3Transcript::new(b"oracle-m3-ralign");
    let (ra_p, ra_w) =
        prove_row_alignment(&ra_spec, &ra_in, b"m3-ra", &mut tr_ra).map_err(|e| e.to_string())?;
    let ra_post = tr_ra.squeeze_fp3(b"oracle_post");

    // 6) LayerNorm (3 x 5).
    let ln_spec = LayerNormSpec {
        row_offset: 0,
        real_rows: 3,
        real_d: 5,
        row_vars: 2,
        d_vars: 3,
        shared_unmasked_input: false,
    };
    let ln_x: Vec<u16> = vec![
        0x453C, 0x3F80, 0xBF80, 0x3D80, 0x0000,
        0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        0xC040, 0x3F81, 0xC000, 0x3E80, 0x40A0,
    ];
    let ln_gamma: [u16; 5] = [0x3F81, 0x3FA0, 0xBF80, 0x4010, 0x3E99];
    let ln_beta: [u16; 5] = [0x3E00, 0xBE40, 0x0000, 0x3F00, 0xBF10];
    let ln_c = build_layernorm_circuit(&ln_spec).map_err(|e| e.to_string())?;
    let mut tr_ln = Blake3Transcript::new(b"oracle-m3-ln");
    let (ln_p, ln_w) =
        prove_layernorm(&ln_spec, &ln_x, &ln_gamma, &ln_beta, b"m3-ln", &mut tr_ln)
            .map_err(|e| e.to_string())?;
    let ln_post = tr_ln.squeeze_fp3(b"oracle_post");

    // 7) Causal Softmax + P_q16 (4 x 4 inside 4 x 4).
    let sm_spec = CausalSoftmaxSpec {
        active_len: 4,
        t_vars: 2,
    };
    let sm_scores: Vec<u16> = vec![
        0xC000, 0x7F00, 0x7F00, 0x7F00,
        0xBF80, 0xBF80, 0x7F00, 0x7F00,
        0xC2C8, 0x3F80, 0x4000, 0x7F00,
        0x0000, 0x0000, 0x0000, 0x0000,
    ];
    let sm_c = build_causal_softmax_circuit(&sm_spec).map_err(|e| e.to_string())?;
    let mut tr_sm = Blake3Transcript::new(b"oracle-m3-sm");
    let (sm_p, sm_w) = prove_causal_softmax(&sm_spec, &sm_scores, b"m3-sm", &mut tr_sm)
        .map_err(|e| e.to_string())?;
    let sm_post = tr_sm.squeeze_fp3(b"oracle_post");

    // 8) Strict lowest-index Argmax (row_offset = 3, real_rows = 4, p_vars = 3, vocab_size = 11, v_vars = 4).
    let am_spec = ArgmaxSpec {
        row_offset: 3,
        real_rows: 4,
        p_vars: 3,
        vocab_size: 11,
        v_vars: 4,
    };
    let mut am_logits = vec![0xC120u16; 4 * 11];
    am_logits[2] = 0x4000;
    am_logits[7] = 0x4000;
    am_logits[1] = 0x3F80;
    am_logits[11 + 10] = 0xBF80;
    am_logits[22] = 0x0000;
    for v in 0..11 {
        am_logits[33 + v] = 0xC000;
    }
    let am_y_star: Vec<u32> = vec![2, 10, 0, 0];
    let am_c = build_argmax_circuit(&am_spec, &am_y_star).map_err(|e| e.to_string())?;
    let mut tr_am = Blake3Transcript::new(b"oracle-m3-argmax");
    let (am_p, am_w): (ArgmaxProof, ArgmaxWitness) =
        prove_argmax(&am_spec, &am_logits, &am_y_star, b"m3-am", &mut tr_am)
            .map_err(|e| e.to_string())?;
    let am_post = tr_am.squeeze_fp3(b"oracle_post");

    let json_circ_bundle = |tag: &str,
                            binding: &str,
                            cs: &CircuitSpec,
                            cols: &[MleFp],
                            proof: &CircuitProof,
                            aux: &CircuitAuxWitness,
                            post: Fp3|
     -> String {
        format!(
            "{{\"tag\":\"{tag}\",\"binding\":\"{binding}\",\"spec\":{},\"cols\":{},\"proof\":{},\"aux\":{},\"post\":{}}}",
            json_circuit_spec(cs),
            json_mles(cols),
            json_circuit_proof(proof),
            json_circuit_aux(aux),
            json_fp3(post)
        )
    };

    let ra_mus: Vec<u32> = ra_w.mus.iter().map(|&m| u32::from(m)).collect();
    let ra_aligned: Vec<i64> = ra_w.aligned.iter().map(|&v| i64::from(v)).collect();
    let ln_q_val_limbs: Vec<u32> = ln_c.row_q_bound.val_bits.limbs.iter().map(|c| c.0 as u32).collect();
    let ln_q_slack_limbs: Vec<u32> = ln_c
        .row_q_bound
        .slack_bits
        .as_ref()
        .unwrap()
        .limbs
        .iter()
        .map(|c| c.0 as u32)
        .collect();
    let sm_pq_val_limbs: Vec<u32> = sm_c.cell_p_q16_bound.val_bits.limbs.iter().map(|c| c.0 as u32).collect();
    let sm_pq_slack_limbs: Vec<u32> = sm_c
        .cell_p_q16_bound
        .slack_bits
        .as_ref()
        .unwrap()
        .limbs
        .iter()
        .map(|c| c.0 as u32)
        .collect();

    println!(
        "{{\
\"modulus\":{GOLDILOCKS_MODULUS},\
\"m1_m3_parity_ok\":true,\
\"indicators\":{{\"r_row\":{},\"r_col\":{},\"prefix_lt_5\":{},\"causal_5\":{},\"argmax_below\":{}}},\
\"round_rne\":{{\"bundle\":{},\"vals\":[{}],\"exp2s\":[{}],\"out\":{},\"out_col\":{},\"wire_cols\":{{\"val\":{},\"exp2\":{},\"sign\":{},\"is_zero\":{},\"mag\":{},\"mag_inv\":{},\"msb\":{},\"en_hi\":{},\"rem_eq_half\":{},\"rem_gt_half\":{},\"round_up\":{},\"q\":{},\"ftz\":{},\"en_out\":{},\"carry\":{},\"frac_out\":{},\"frac_out_limb0\":{},\"out_frac\":{},\"out_sig\":{}}}}},\
\"bf16_add\":{{\"bundle\":{},\"a\":{},\"b\":{},\"out\":{},\"out_col\":{}}},\
\"bf16_mul\":{{\"bundle\":{},\"a\":{},\"b\":{},\"out\":{},\"out_col\":{}}},\
\"rsqrt\":{{\"bundle\":{},\"x\":{},\"out\":{},\"out_col\":{}}},\
\"recip\":{{\"bundle\":{},\"x\":{},\"out\":{},\"out_col\":{}}},\
\"exp_nonpos\":{{\"bundle\":{},\"x\":{},\"out\":{},\"out_col\":{}}},\
\"gelu_new\":{{\"bundle\":{},\"x\":{},\"out\":{},\"out_col\":{}}},\
\"v_q20\":{{\"bundle\":{},\"x\":{},\"out\":{},\"out_col\":{}}},\
\"row_alignment\":{{\"tag\":\"oracle-m3-ralign\",\"binding\":\"m3-ra\",\"row_offset\":{},\"real_rows\":{},\"real_cols\":{},\"is_max_col\":{},\"mu_col\":{},\"aligned_col\":{},\"spec\":{},\"row_cols\":{},\"cell_cols\":{},\"proof\":{},\"aux\":{},\"post\":{},\"x\":{},\"mus\":{},\"aligned\":{}}},\
\"layernorm\":{{\"tag\":\"oracle-m3-ln\",\"binding\":\"m3-ln\",\"spec\":{},\"row_cols\":{},\"col_cols\":{},\"cell_cols\":{},\"proof\":{},\"aux\":{},\"post\":{},\"x\":{},\"gamma\":{},\"beta\":{},\"out\":{},\"out_bits_col\":{},\"q_col\":{},\"r_col\":{},\"q_shifted_col\":{},\"q_val_limbs\":{},\"q_val_ts\":{},\"q_slack_col\":{},\"q_slack_limbs\":{},\"q_slack_ts\":{},\"r_limb0\":{},\"r_slack\":{}}},\
\"causal_softmax\":{{\"tag\":\"oracle-m3-sm\",\"binding\":\"m3-sm\",\"spec\":{},\"row_cols\":{},\"cell_cols\":{},\"proof\":{},\"aux\":{},\"post\":{},\"scores\":{},\"probs\":{},\"p_q16\":{},\"p_q16_col\":{},\"p_q16_val_limbs\":{},\"p_q16_val_ts\":{},\"p_q16_slack_col\":{},\"p_q16_slack_limbs\":{},\"p_q16_slack_ts\":{},\"sel_col\":{},\"e_tilde_col\":{},\"prob_bits_col\":{}}},\
\"argmax\":{{\"tag\":\"oracle-m3-argmax\",\"binding\":\"m3-am\",\"am_spec\":{{\"row_offset\":{},\"real_rows\":{},\"p_vars\":{},\"vocab_size\":{},\"v_vars\":{}}},\"y_star\":{},\"logits\":{},\"dual_spec\":{},\"row_cols\":{},\"cell_cols\":{},\"win_col\":{},\"logits_col\":{},\"claimed_win\":{},\"lookup_sc\":{},\"eval_logits\":{},\"dual_proof\":{},\"aux\":{},\"post\":{}}}\
}}",
        json_fp3_slice(&r_row),
        json_fp3_slice(&r_col),
        json_fp3(pref5),
        json_fp3(causal5),
        json_fp3(am_below),
        json_circ_bundle("oracle-m3-round-rne", "m3-rr", &rr_circ.circuit, &rr_cols, &rr_proof, &rr_aux, rr_post),
        rr_vals.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
        rr_exp2s.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
        json_u16_slice(&rr_out),
        rr_circ.wire.out.bits.0,
        rr_circ.val_col.0,
        rr_circ.exp2_col.0,
        rr_circ.wire.sign.0,
        rr_circ.wire.is_zero.0,
        rr_circ.wire.mag.0,
        rr_circ.wire.mag_inv.0,
        rr_circ.wire.msb.0,
        rr_circ.wire.en_hi.0,
        rr_circ.wire.rem_eq_half.0,
        rr_circ.wire.rem_gt_half.0,
        rr_circ.wire.round_up.0,
        rr_circ.wire.q.0,
        rr_circ.wire.ftz.0,
        rr_circ.wire.en_out.0,
        rr_circ.wire.carry.0,
        rr_circ.wire.frac_out.0,
        rr_circ.wire.frac_out_bits.limbs[0].0,
        rr_circ.wire.out.frac.0,
        rr_circ.wire.out.sig.0,
        json_circ_bundle("oracle-m3-add", "m3-add", &add_circ.circuit, &add_cols, &add_proof, &add_aux, add_post),
        json_u16_slice(&ba_vals),
        json_u16_slice(&bb_vals),
        json_u16_slice(&add_out),
        add_circ.add.round.out.bits.0,
        json_circ_bundle("oracle-m3-mul", "m3-mul", &mul_circ.circuit, &mul_cols, &mul_proof, &mul_aux, mul_post),
        json_u16_slice(&ba_vals),
        json_u16_slice(&bb_vals),
        json_u16_slice(&mul_out),
        mul_circ.mul.round.out.bits.0,
        json_circ_bundle("oracle-m3-rsqrt", "m3-rsq", &rsq_c.circuit, &rsq_cols, &rsq_p, &rsq_aux, rsq_post),
        json_u16_slice(&pos_in),
        json_u16_slice(&rsq_out),
        rsq_c.op.round.out.bits.0,
        json_circ_bundle("oracle-m3-recip", "m3-rec", &rec_c.circuit, &rec_cols, &rec_p, &rec_aux, rec_post),
        json_u16_slice(&pos_in),
        json_u16_slice(&rec_out),
        rec_c.op.round.out.bits.0,
        json_circ_bundle("oracle-m3-exp", "m3-exp", &exp_c.circuit, &exp_cols, &exp_p, &exp_aux, exp_post),
        json_u16_slice(&exp_in),
        json_u16_slice(&exp_out),
        exp_c.op.out.bits.0,
        json_circ_bundle("oracle-m3-gelu", "m3-gelu", &gelu_c.circuit, &gelu_cols, &gelu_p, &gelu_aux, gelu_post),
        json_u16_slice(&gelu_in),
        json_u16_slice(&gelu_out),
        gelu_c.op.out.bits.0,
        json_circ_bundle("oracle-m3-vq20", "m3-vq", &vq_c.circuit, &vq_cols, &vq_p, &vq_aux, vq_post),
        json_u16_slice(&vq_in),
        json_i64_slice(&vq_out),
        vq_c.op.v_q20.0,
        ra_spec.row_offset,
        ra_spec.real_rows,
        ra_spec.real_cols,
        ra_c.wire.is_max.0,
        ra_c.wire.row_mu.0,
        ra_c.wire.align.aligned.0,
        json_dual_spec(&ra_c.dual),
        json_mles(&ra_w.row_cols),
        json_mles(&ra_w.cell_cols),
        json_dual_proof(&ra_p),
        json_dual_aux(&ra_w.aux),
        json_fp3(ra_post),
        json_u16_slice(&ra_in),
        json_u32_slice(&ra_mus),
        json_i64_slice(&ra_aligned),
        json_dual_spec(&ln_c.dual),
        json_mles(&ln_w.row_cols),
        json_mles(&ln_w.col_cols),
        json_mles(&ln_w.cell_cols),
        json_dual_proof(&ln_p),
        json_dual_aux(&ln_w.aux),
        json_fp3(ln_post),
        json_u16_slice(&ln_x),
        json_u16_slice(&ln_gamma),
        json_u16_slice(&ln_beta),
        json_u16_slice(&ln_w.out_bits),
        ln_c.cell_out.round.out.bits.0,
        ln_c.row_q.0,
        ln_c.row_r.0,
        ln_c.row_q_shifted.0,
        json_u32_slice(&ln_q_val_limbs),
        ln_c.row_q_bound.val_bits.top_shift.unwrap().0,
        ln_c.row_q_bound.slack_col.unwrap().0,
        json_u32_slice(&ln_q_slack_limbs),
        ln_c.row_q_bound.slack_bits.as_ref().unwrap().top_shift.unwrap().0,
        ln_c.row_r_bound.val_bits.limbs[0].0,
        ln_c.row_r_bound.slack_col.unwrap().0,
        json_dual_spec(&sm_c.dual),
        json_mles(&sm_w.row_cols),
        json_mles(&sm_w.cell_cols),
        json_dual_proof(&sm_p),
        json_dual_aux(&sm_w.aux),
        json_fp3(sm_post),
        json_u16_slice(&sm_scores),
        json_u16_slice(&sm_w.probs_bf16),
        json_i64_slice(&sm_w.probs_q16),
        sm_c.cell_p_q16.0,
        json_u32_slice(&sm_pq_val_limbs),
        sm_c.cell_p_q16_bound.val_bits.top_shift.unwrap().0,
        sm_c.cell_p_q16_bound.slack_col.unwrap().0,
        json_u32_slice(&sm_pq_slack_limbs),
        sm_c.cell_p_q16_bound.slack_bits.as_ref().unwrap().top_shift.unwrap().0,
        sm_c.cell_sel.0,
        sm_c.cell_e_tilde.aligned.0,
        sm_c.cell_prob.round.out.bits.0,
        am_spec.row_offset,
        am_spec.real_rows,
        am_spec.p_vars,
        am_spec.vocab_size,
        am_spec.v_vars,
        json_u32_slice(&am_y_star),
        json_u16_slice(&am_logits),
        json_dual_spec(&am_c.dual),
        json_mles(&am_w.row_cols),
        json_mles(&am_w.cell_cols),
        am_c.win.wire.bits.0,
        am_c.logits.wire.bits.0,
        json_fp3(am_p.claimed_win),
        json_sumcheck(&am_p.lookup_sumcheck),
        json_fp3(am_p.eval_logits_bits),
        json_dual_proof(&am_p.dual_proof),
        json_dual_aux(&am_w.aux),
        json_fp3(am_post),
    );
    Ok(())
}

fn cmd_m3_gpt2_check(args: &[String]) -> Result<(), String> {
    if args.len() != 1 {
        return Err("usage: m3-gpt2-check <model.safetensors>".into());
    }
    verify_m1_m3_exhaustive_bit_parity()?;
    println!("[M1<->M3] exhaustive 65,025 canonical BF16 bit-exact parity: OK");

    let cfg = Gpt2Config::gpt2_small();
    let t_load = Instant::now();
    let weights = Gpt2Weights::from_safetensors_file(&args[0], cfg).map_err(|e| e.to_string())?;
    let model = Gpt2Model::new(weights).map_err(|e| e.to_string())?;
    let w = model.weights();
    println!(
        "loaded GPT-2 124M weights in {:.1} ms",
        t_load.elapsed().as_secs_f64() * 1000.0
    );

    // Run real teacher-forced pass over 8 real GPT-2 tokens ("The quick brown fox jumps over the lazy").
    let seq: Vec<u32> = vec![464, 2068, 7586, 21831, 18045, 625, 262, 16931];
    let fwd = model
        .forward_teacher_forced_range(&seq, 6, 8, true)
        .map_err(|e| e.to_string())?;
    let blk0 = &fwd.blocks[0];

    // 1) Real GPT-2 Layer 0 ln_1 (E03): 4 rows x 768 padded to 4 x 1024!
    let ln_rows = 4usize;
    let ln_spec = LayerNormSpec {
        row_offset: 0,
        real_rows: ln_rows,
        real_d: cfg.d_model,
        row_vars: 2,
        d_vars: 10,
        shared_unmasked_input: false,
    };
    let ln_x: Vec<u16> = blk0.x_in[..ln_rows * cfg.d_model]
        .iter()
        .map(|b| b.to_bits())
        .collect();
    let ln_gamma: Vec<u16> = w.blocks[0].ln_1.gamma.iter().map(|b| b.to_bits()).collect();
    let ln_beta: Vec<u16> = w.blocks[0].ln_1.beta.iter().map(|b| b.to_bits()).collect();
    let t_ln_p = Instant::now();
    let mut pt_ln = Blake3Transcript::new(b"gpt2-real-e03-ln1");
    let (ln_proof, ln_wit) =
        prove_layernorm(&ln_spec, &ln_x, &ln_gamma, &ln_beta, b"gpt2-l0-ln1", &mut pt_ln)
            .map_err(|e| e.to_string())?;
    let ln_prove_ms = t_ln_p.elapsed().as_secs_f64() * 1000.0;
    let expected_ln: Vec<u16> = blk0.ln1_out[..ln_rows * cfg.d_model]
        .iter()
        .map(|b| b.to_bits())
        .collect();
    if ln_wit.out_bits != expected_ln {
        return Err("Layer 0 ln_1 M3 proof output mismatch vs M1 witness!".into());
    }
    let t_ln_v = Instant::now();
    let mut vt_ln = Blake3Transcript::new(b"gpt2-real-e03-ln1");
    let _ = verify_layernorm_against_witnesses(&ln_spec, &ln_proof, &ln_wit, b"gpt2-l0-ln1", &mut vt_ln)
        .map_err(|e| e.to_string())?;
    let ln_verify_ms = t_ln_v.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[E03] GPT-2 L0 ln_1 (4x768 -> 4x1024): prove={ln_prove_ms:.1} ms, verify_oracle={ln_verify_ms:.1} ms, bit_exact=3072/3072"
    );

    // 1b) Shifted-window LayerNorm (E14 layout style: row_offset = 6, real_rows = 2 inside 8x1024)!
    let ln_shift_spec = LayerNormSpec {
        row_offset: 6,
        real_rows: 2,
        real_d: cfg.d_model,
        row_vars: 3,
        d_vars: 10,
        shared_unmasked_input: false,
    };
    let ln_shift_x: Vec<u16> = blk0.x_in[6 * cfg.d_model..8 * cfg.d_model]
        .iter()
        .map(|b| b.to_bits())
        .collect();
    let expected_ln_shift: Vec<u16> = blk0.ln1_out[6 * cfg.d_model..8 * cfg.d_model]
        .iter()
        .map(|b| b.to_bits())
        .collect();
    let mut pt_lns = Blake3Transcript::new(b"gpt2-real-e14-shifted-ln");
    let (lns_proof, lns_wit) = prove_layernorm(
        &ln_shift_spec,
        &ln_shift_x,
        &ln_gamma,
        &ln_beta,
        b"gpt2-shifted-ln",
        &mut pt_lns,
    )
    .map_err(|e| e.to_string())?;
    if lns_wit.out_bits != expected_ln_shift {
        return Err("Shifted LayerNorm M3 output mismatch vs M1 witness!".into());
    }
    let mut vt_lns = Blake3Transcript::new(b"gpt2-real-e14-shifted-ln");
    let _ = verify_layernorm_against_witnesses(
        &ln_shift_spec,
        &lns_proof,
        &lns_wit,
        b"gpt2-shifted-ln",
        &mut vt_lns,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "[E14-window] GPT-2 shifted LayerNorm (rows 6..8 inside 8x1024): bit_exact=1536/1536, oracle_check=OK"
    );

    // 2) Real GPT-2 Layer 0 gelu_new (E11): 1 token x 3072 real MLP activations padded to 4096!
    let gelu_spec = UnaryOpSpec {
        num_vars: 12,
        active_len: cfg.d_ff,
    };
    let gelu_in: Vec<u16> = blk0.mlp_fc_out[..cfg.d_ff].iter().map(|b| b.to_bits()).collect();
    let t_g_p = Instant::now();
    let mut pt_g = Blake3Transcript::new(b"gpt2-real-e11-gelu");
    let (g_proof, g_cols, g_aux, g_out) =
        prove_gelu_new(&gelu_spec, &gelu_in, b"gpt2-l0-gelu", &mut pt_g)
            .map_err(|e| e.to_string())?;
    let g_prove_ms = t_g_p.elapsed().as_secs_f64() * 1000.0;
    let expected_gelu: Vec<u16> = blk0.gelu_out[..cfg.d_ff].iter().map(|b| b.to_bits()).collect();
    if g_out != expected_gelu {
        return Err("Layer 0 gelu_new M3 output mismatch vs M1 witness!".into());
    }
    let t_g_v = Instant::now();
    let mut vt_g = Blake3Transcript::new(b"gpt2-real-e11-gelu");
    let _ = verify_gelu_new_against_witnesses(&gelu_spec, &g_proof, &g_cols, &g_aux, b"gpt2-l0-gelu", &mut vt_g)
        .map_err(|e| e.to_string())?;
    let g_verify_ms = t_g_v.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[E11] GPT-2 L0 gelu_new (3072 -> 4096): prove={g_prove_ms:.1} ms, verify_oracle={g_verify_ms:.1} ms, bit_exact=3072/3072"
    );

    // 3) Real GPT-2 Layer 0 Head 0 causal Softmax + P_q16 (E06) and V_q20 (E07) over a
    //    NON-POWER-OF-TWO active length (7 tokens inside 8x8 padded hypercube!), verifying the
    //    FULL ungated E07 padded inner product DIRECTLY from the verified P_q16 and V_q20
    //    witness columns (covering all 8 padded s slots including masked s > t and padded s = 7)!
    let t_len = 7usize;
    let padded_t = 8usize;
    let d = cfg.d_model;
    let dh = cfg.head_dim();
    let mut k_aligned = Vec::with_capacity(t_len);
    let mut v_bits_h0 = Vec::with_capacity(t_len * dh);
    for t in 0..t_len {
        let base = t * 3 * d;
        k_aligned.push(align_bf16_row(&blk0.qkv[base + d..base + d + dh]));
        for &vb in &blk0.qkv[base + 2 * d..base + 2 * d + dh] {
            v_bits_h0.push(vb.to_bits());
        }
    }
    let mut scores_h0 = vec![0u16; t_len * t_len];
    for t in 0..t_len {
        let base = t * 3 * d;
        let (mu_q, mq) = align_bf16_row(&blk0.qkv[base..base + dh]);
        for s in 0..=t {
            let (mu_k, ref mk) = k_aligned[s];
            let acc: i64 = mq
                .iter()
                .zip(mk.iter())
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum();
            let sc_bf = if acc == 0 {
                Bf16::ZERO
            } else {
                round_scaled_i128_to_bf16(i128::from(acc), i32::from(mu_q) + i32::from(mu_k) - 303)
                    .map_err(|e| e.to_string())?
            };
            scores_h0[t * t_len + s] = sc_bf.to_bits();
        }
    }
    let sm_spec = CausalSoftmaxSpec {
        active_len: t_len,
        t_vars: 3,
    };
    let sm_c = build_causal_softmax_circuit(&sm_spec).map_err(|e| e.to_string())?;
    let t_sm_p = Instant::now();
    let mut pt_sm = Blake3Transcript::new(b"gpt2-real-e06-sm");
    let (sm_proof, sm_wit) = prove_causal_softmax(&sm_spec, &scores_h0, b"gpt2-l0-h0-sm", &mut pt_sm)
        .map_err(|e| e.to_string())?;
    let sm_prove_ms = t_sm_p.elapsed().as_secs_f64() * 1000.0;
    let t_sm_v = Instant::now();
    let mut vt_sm = Blake3Transcript::new(b"gpt2-real-e06-sm");
    let _ = verify_causal_softmax_against_witnesses(&sm_spec, &sm_proof, &sm_wit, b"gpt2-l0-h0-sm", &mut vt_sm)
        .map_err(|e| e.to_string())?;
    let sm_verify_ms = t_sm_v.elapsed().as_secs_f64() * 1000.0;

    let vq_spec = UnaryOpSpec {
        num_vars: 9,
        active_len: t_len * dh,
    };
    let vq_c = build_v_q20_circuit(&vq_spec).map_err(|e| e.to_string())?;
    let t_vq_p = Instant::now();
    let mut pt_vq = Blake3Transcript::new(b"gpt2-real-e07-vq20");
    let (vq_proof, vq_cols, vq_aux, vq_out) =
        prove_v_q20(&vq_spec, &v_bits_h0, b"gpt2-l0-h0-vq", &mut pt_vq)
            .map_err(|e| e.to_string())?;
    let vq_prove_ms = t_vq_p.elapsed().as_secs_f64() * 1000.0;
    let mut vt_vq = Blake3Transcript::new(b"gpt2-real-e07-vq20");
    let _ = verify_v_q20_against_witnesses(&vq_spec, &vq_proof, &vq_cols, &vq_aux, b"gpt2-l0-h0-vq", &mut vt_vq)
        .map_err(|e| e.to_string())?;

    // Directly read the verified P_q16 and V_q20 witness columns, confirm exact parity with
    // convenience arrays AND zero padding, and run the FULL ungated padded product over s in 0..8!
    let p_q16_col = sm_wit.cell_cols[sm_c.cell_p_q16.0].evals();
    let v_q20_col = vq_cols[vq_c.op.v_q20.0].evals();
    for t in 0..padded_t {
        for s in 0..padded_t {
            let fp_val = p_q16_col[(t << 3) | s];
            if t < t_len && s <= t {
                if fp_val != Fp::from_signed_i64(sm_wit.probs_q16[t * t_len + s]).unwrap() {
                    return Err(format!("P_q16 witness column drift at ({t}, {s})"));
                }
            } else if !fp_val.is_zero() {
                return Err(format!("Non-zero P_q16 off-triangle/padded cell at ({t}, {s})"));
            }
        }
    }
    for idx in 0..(1usize << 9) {
        let fp_val = v_q20_col[idx];
        if idx < t_len * dh {
            if fp_val != Fp::from_signed_i64(vq_out[idx]).unwrap() {
                return Err(format!("V_q20 witness column drift at {idx}"));
            }
        } else if !fp_val.is_zero() {
            return Err(format!("Non-zero V_q20 padded cell at {idx}"));
        }
    }
    for t in 0..padded_t {
        for i in 0..dh {
            let mut acc_fp = Fp::ZERO;
            for s in 0..padded_t {
                let p_fp = p_q16_col[(t << 3) | s];
                let v_fp = v_q20_col[s * dh + i];
                acc_fp += p_fp * v_fp;
            }
            let acc_i128 = i128::from(acc_fp.to_signed_i64());
            let got = if acc_i128 == 0 {
                Bf16::ZERO
            } else {
                round_scaled_i128_to_bf16(acc_i128, -36).map_err(|e| e.to_string())?
            };
            if t < t_len {
                let exp = blk0.attn_ctx[t * d + i];
                if got != exp {
                    return Err(format!("L0 H0 full-padded context mismatch at ({t}, {i}): {got:?} vs {exp:?}"));
                }
            } else if got != Bf16::ZERO {
                return Err(format!("L0 H0 padded row {t} produced non-zero context at {i}"));
            }
        }
    }
    println!(
        "[E06+E07] GPT-2 L0 H0 causal Softmax+P_q16 (7x7 -> 8x8) & V_q20 (448 -> 512): sm_prove={sm_prove_ms:.1} ms, sm_verify={sm_verify_ms:.1} ms, vq_prove={vq_prove_ms:.1} ms, full_padded_ctx_bit_exact=448/448 (+64 zero-padded)"
    );

    // 4) Real GPT-2 FULL-VOCAB lm_head Argmax (E15, V = 50,257 -> 65,536, v_vars = 16, 2 real reply rows)!
    let am_spec = ArgmaxSpec {
        row_offset: 0,
        real_rows: 2,
        p_vars: 1,
        vocab_size: cfg.vocab_size,
        v_vars: 16,
    };
    let am_logits: Vec<u16> = fwd.logits.iter().map(|b| b.to_bits()).collect();
    let t_am_p = Instant::now();
    let mut pt_am = Blake3Transcript::new(b"gpt2-real-e15-argmax");
    let (am_proof, am_wit) =
        prove_argmax(&am_spec, &am_logits, &fwd.top_tokens, b"gpt2-e15", &mut pt_am)
            .map_err(|e| e.to_string())?;
    let am_prove_ms = t_am_p.elapsed().as_secs_f64() * 1000.0;

    let am_coms = field_iop::DualDomainCommitments {
        row_cols: am_wit.row_cols.iter().map(MleFp::digest).collect(),
        col_cols: None,
        cell_cols: am_wit.cell_cols.iter().map(MleFp::digest).collect(),
    };
    let t_am_v_iop = Instant::now();
    let mut vt_am_iop = Blake3Transcript::new(b"gpt2-real-e15-argmax");
    let _ = verify_argmax(&am_spec, &fwd.top_tokens, &am_proof, &am_coms, b"gpt2-e15", &mut vt_am_iop)
        .map_err(|e| e.to_string())?;
    let am_verify_iop_ms = t_am_v_iop.elapsed().as_secs_f64() * 1000.0;

    let mut vt_am_full = Blake3Transcript::new(b"gpt2-real-e15-argmax");
    let _ = verify_argmax_against_witnesses(
        &am_spec,
        &fwd.top_tokens,
        &am_proof,
        &am_wit,
        b"gpt2-e15",
        &mut vt_am_full,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "[E15] GPT-2 full-vocab argmax (2 x 50257 -> 2 x 65536, winners={:?}): prove={am_prove_ms:.1} ms, verify_iop={am_verify_iop_ms:.2} ms, oracle_check=OK",
        fwd.top_tokens
    );

    Ok(())
}
