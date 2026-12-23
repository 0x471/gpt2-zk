//! `verifier-cli` - standalone zero-weight CPU verifier.
//!
//! `Cargo.toml` intentionally does not depend on `gpt2-model`, any weight loader,
//! or any GPU/CUDA crate, enforcing weight-free CPU verification at compile time.

use std::process;

use field_iop::GOLDILOCKS_MODULUS;

fn main() {
    eprintln!(
        "gpt2-zk verifier-cli: proof verification is not implemented yet (planned for M5; Goldilocks p={})",
        GOLDILOCKS_MODULUS
    );
    // Never exit 0 (ACCEPT) before full proof verification is implemented.
    process::exit(2);
}
