//! Native Patient workspace entry point. No treatment or hardware controls.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    use anyhow::Context;
    use std::path::PathBuf;
    let root = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .context("supply a private patient database directory")?;
    let _outcome = ritk_snap::presentation::run_native_patient_viewer(&root, None)?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
