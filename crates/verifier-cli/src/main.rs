//! `verifier-cli` - standalone zero-weight CPU verifier.
//!
//! `Cargo.toml` intentionally does not depend on `gpt2-model`, any weight loader,
//! or any GPU/CUDA crate, enforcing weight-free CPU verification at compile time.

use field_iop::GOLDILOCKS_MODULUS;

fn main() {
    println!(
        "gpt2-zk verifier-cli (M0 scaffold): CPU-only, zero weights, Goldilocks p={}",
        GOLDILOCKS_MODULUS
    );
}
