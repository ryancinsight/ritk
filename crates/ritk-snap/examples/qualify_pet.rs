//! Stream decoded PET phases for the independent oracle in scripts/qualify_pet.
//! Invoke only on the local research fixtures. No identifying tags are emitted.
use anyhow::{ensure, Context, Result};
use std::io::{BufWriter, Write};

fn main() -> Result<()> {
    let path = std::env::args_os().nth(1).context("expected PET path")?;
    let mut volume = ritk_snap::dicom::load_volume_from_path(path)?;
    let count = volume
        .metadata
        .as_ref()
        .and_then(|m| m.enhanced_pet_selection.as_ref())
        .context("expected Enhanced PET")?
        .volumes()
        .len();
    let mut output = BufWriter::new(std::io::stdout().lock());
    for index in 0..count {
        volume
            .select_enhanced_pet_volume(index)
            .context("select reconstruction")?;
        let selected = volume
            .metadata
            .as_ref()
            .and_then(|m| m.enhanced_pet_selection.as_ref())
            .context("selected PET")?;
        ensure!(
            selected.selected_spatial_reference().is_some(),
            "unqualified phase {index}"
        );
        let [depth, rows, cols] = volume.shape;
        // Emit modality samples and optional SUVbw in the public API's units
        // and precision. A missing SUV is distinct from measured zero uptake.
        for z in 0..depth {
            for y in 0..rows {
                for x in 0..cols {
                    output.write_all(&volume.pixel_at(z, y, x).to_le_bytes())?;
                    let suv = volume.enhanced_pet_suv_at([z, y, x]);
                    output.write_all(&[u8::from(suv.is_some())])?;
                    if let Some(value) = suv {
                        output.write_all(&value.to_le_bytes())?;
                    }
                }
            }
        }
    }
    output.flush()?;
    Ok(())
}
