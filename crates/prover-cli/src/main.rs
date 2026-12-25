//! `prover-cli` - model checking, commitment, proving, perturbation, and scoring CLI.

use std::env;
use std::process;
use std::time::Instant;

use field_iop::{
    BatchedMatMulCommitments, BatchedMatMulProof, Blake3Transcript, Fp, Fp3, GOLDILOCKS_MODULUS,
    MatMulCommitments, MatMulProof, MatMulSpec, MatrixFp, MleFp, MleFp3, SparseLookupCommitments,
    SparseLookupOracles, SparseLookupProof, SparseLookupSpec, SumcheckProof, Transcript,
    build_wte_lookup_outputs, matmul_fp, prove_batched_matmul, prove_matmul,
    prove_sparse_wte_lookup, prove_sumcheck_general, verify_batched_matmul_against_matrices,
    verify_matmul_against_matrices, verify_sparse_wte_lookup_against_oracles,
};
use gpt2_model::{Gpt2Config, Gpt2Model, Gpt2Weights, align_bf16_row};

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
        return;
    }

    let res = match args[1].as_str() {
        "generate" => cmd_generate(&args[2..]),
        "teacher-forced" => cmd_teacher_forced(&args[2..]),
        "m2-oracle-dump" => cmd_m2_oracle_dump(),
        "m2-gpt2-check" => cmd_m2_gpt2_check(&args[2..]),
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
