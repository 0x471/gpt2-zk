//! `prover-cli` - model checking, commitment, proving, perturbation, and scoring CLI.

use std::env;
use std::process;

use field_iop::GOLDILOCKS_MODULUS;
use gpt2_model::{Gpt2Config, Gpt2Model, Gpt2Weights};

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
        return;
    }

    let res = match args[1].as_str() {
        "generate" => cmd_generate(&args[2..]),
        "teacher-forced" => cmd_teacher_forced(&args[2..]),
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
