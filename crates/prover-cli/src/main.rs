//! `prover-cli` - `commit`, `prove`, `perturb`, and `score` subcommands.

use field_iop::GOLDILOCKS_MODULUS;
use gpt2_model::Gpt2Config;

fn main() {
    let cfg = Gpt2Config::gpt2_small();
    println!(
        "gpt2-zk prover-cli (M0 scaffold): L={}, d={}, V={}, Goldilocks p={}",
        cfg.n_layers, cfg.d_model, cfg.vocab_size, GOLDILOCKS_MODULUS
    );
}
