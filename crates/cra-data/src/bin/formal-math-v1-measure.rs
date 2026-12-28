#![forbid(unsafe_code)]

#[cfg(any(test, feature = "tokenizer-smoke"))]
#[path = "formal-math-v1-measure/packing.rs"]
mod packing;

#[cfg(feature = "tokenizer-smoke")]
#[path = "formal-math-v1-measure/frozen.rs"]
mod frozen;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "tokenizer-smoke")]
    {
        let mut args = std::env::args_os().skip(1);
        let root = args
            .next()
            .filter(|_| args.next().is_none())
            .ok_or("usage: formal-math-v1-measure <CRA-root>")?;
        println!(
            "{}",
            serde_json::to_string_pretty(&frozen::measure(std::path::Path::new(&root))?)?
        );
        Ok(())
    }
    #[cfg(not(feature = "tokenizer-smoke"))]
    Err("formal-math-v1-measure requires --features tokenizer-smoke (inference only; never fits a tokenizer)".into())
}
