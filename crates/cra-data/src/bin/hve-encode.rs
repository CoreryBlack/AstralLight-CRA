#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
#[path = "hve-encode/encode.rs"]
mod encode;

#[cfg(feature = "tokenizer-smoke")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    encode::run()
}

#[cfg(not(feature = "tokenizer-smoke"))]
fn main() {
    eprintln!("hve-encode requires --features tokenizer-smoke");
    std::process::exit(2);
}
