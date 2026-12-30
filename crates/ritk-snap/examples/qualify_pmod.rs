//! Bounded reader check for the two unmodified PET objects in Zenodo 3968290.
//! See scripts/qualify_pet/pmod for the independent Python oracle.
use anyhow::{ensure, Context, Result};
use ritk_io::{load_enhanced_pet_volumes_from_bytes, DicomReadBudget, EnhancedPetCoordinate};
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use tracing::info_span;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .init();
    let (depth, bytes) = info_span!("arrange").in_scope(|| -> Result<_> {
        let path = std::env::args_os().nth(1).context("expected PET file")?;
        let mut bytes = Vec::with_capacity(276_774_883);
        std::fs::File::open(path)?
            .take(276_774_882 + 1)
            .read_to_end(&mut bytes)?;
        let depth = match bytes.len() {
            252_828_948 => 1078usize,
            276_774_882 => 1180,
            _ => anyhow::bail!("unexpected PMOD file length"),
        };
        Ok((depth, bytes))
    })?;
    let samples = depth * 342 * 342;
    // Two display-width carriers and one packed padding bit per voxel,
    // rounded up to a whole mask word. Keep depth and element ceilings.
    let workspace = 2 * samples * size_of::<f32>() + samples.div_ceil(64) * size_of::<u64>();
    let decode = |limit| {
        let mut parser = DicomReadBudget::DEFAULT.parser();
        parser.max_alloc_bytes = bytes.len();
        let budget = DicomReadBudget::try_new_with_max_instances(parser, bytes.len(), limit, 1)?;
        load_enhanced_pet_volumes_from_bytes("PT.dcm", &bytes, &budget)
    };
    let result = info_span!("act", depth, workspace).in_scope(|| decode(workspace));
    let _assert = info_span!("assert").entered();
    if depth == 1180 {
        let error = result.err().context("admitted invalid concatenation")?;
        ensure!(
            error.to_string().contains("In-concatenation Total Number"),
            "{error:#}"
        );
        writeln!(io::stdout().lock(), "invalid-concatenation")?;
        return Ok(());
    }
    let volumes = result?;
    let [volume] = volumes.as_slice() else {
        anyhow::bail!("expected one spatial volume");
    };
    ensure!(volume.shape == [depth, 342, 342] && volume.data.len() == samples);
    ensure!(
        volume.suv_bw.is_none(),
        "unspecified SUV cannot establish SUVbw"
    );
    ensure!(volume.origin.to_array() == [34.2, 34.2, -107.6]);
    ensure!(volume.direction.to_row_major() == [0., 0., -1., 0., -1., 0., 1., 0., 0.]);
    ensure!(volume.spacing.to_array()[1..] == [0.2, 0.2]);
    let spacing = volume.spacing.to_array()[0];
    let [time] = volume.dimensions.as_slice() else {
        anyhow::bail!("expected a single temporal dimension");
    };
    ensure!(
        time.attribute.group == 0x20
            && time.attribute.element == 0x9128
            && time.ordinal == 1
            && time.coordinate == Some(EnhancedPetCoordinate::TemporalPosition(1))
    );
    let mut hash = Sha256::new();
    let mut encoded = Vec::with_capacity(342 * 342 * size_of::<f32>());
    for plane in volume.data.chunks_exact(342 * 342) {
        encoded.clear();
        encoded.extend(plane.iter().flat_map(|value| value.to_le_bytes()));
        hash.update(&encoded);
    }
    drop(volumes);
    let error = decode(workspace - 1)
        .err()
        .context("admitted undersized padding budget")?;
    let expected = format!(
        "decoded workspace bytes {workspace} exceed budget {}",
        workspace - 1
    );
    ensure!(format!("{error:#}").contains(&expected), "{error:#}");
    writeln!(io::stdout().lock(), "{spacing} {:x}", hash.finalize())?;
    Ok(())
}
