#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
#[path = "hv2-continuations/protocol.rs"]
mod protocol;

#[cfg(feature = "tokenizer-smoke")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    protocol::run()
}

#[cfg(not(feature = "tokenizer-smoke"))]
fn main() {
    eprintln!("hv2-continuations requires --features tokenizer-smoke");
    std::process::exit(2);
}
