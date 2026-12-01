#![forbid(unsafe_code)]

use std::error::Error;
use std::path::Path;

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut args = std::env::args_os().skip(1);
    let root = args
        .next()
        .filter(|_| args.next().is_none())
        .ok_or("usage: formal-fit-input <project-root>")?;
    let approved = cra_data::formal_fit::check(Path::new(&root))?;
    println!("{}", serde_json::to_string(&approved)?);
    Ok(())
}
