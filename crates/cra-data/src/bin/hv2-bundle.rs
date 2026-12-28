#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
#[path = "hv2-bundle/build.rs"]
mod build;

#[cfg(feature = "tokenizer-smoke")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    build::run()
}

#[cfg(not(feature = "tokenizer-smoke"))]
fn main() {
    eprintln!("hv2-bundle requires --features tokenizer-smoke");
    std::process::exit(2);
}
