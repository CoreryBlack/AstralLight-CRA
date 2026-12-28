#![forbid(unsafe_code)]

#[cfg(feature = "tokenizer-smoke")]
#[path = "formal-math-v1-encode/encode.rs"]
mod encode;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(feature = "tokenizer-smoke")]
    {
        let args = std::env::args_os().skip(1).collect::<Vec<_>>();
        let [root, output] = args.as_slice() else {
            return Err("usage: formal-math-v1-encode <CRA-root> <new-output-directory>".into());
        };
        encode::run(std::path::Path::new(root), std::path::Path::new(output))
    }
    #[cfg(not(feature = "tokenizer-smoke"))]
    {
        let _ = std::env::args_os().count();
        Err("formal-math-v1-encode requires --features tokenizer-smoke".into())
    }
}
