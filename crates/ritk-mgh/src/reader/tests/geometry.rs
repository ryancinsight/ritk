use super::*;

/// A hand-built header is the external oracle for the header↔RITK spatial
/// contract. Two reconciliations must hold, and this fixture states both
/// without calling the reader's own helpers:
///
/// 1. the header's `[x, y, z]` spacing and `Mdc` columns reach RITK as
///    `[depth, row, col] = [z, y, x]` (`docs/architecture.md` §7–§9);
/// 2. the header's RAS center and direction cosines reach RITK's LPS stored
///    model, i.e. their x and y components change sign (§5).
#[test]
fn test_read_nondefault_spatial() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("spatial.mgh");
    let backend = TestBackend::default();
    let spacing = [0.5f32, 0.75, 1.25];
    let dir_cols = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let data_bytes: Vec<u8> = (0..(4 * 3 * 2))
        .map(|i| (i as f32) * 0.1)
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let mgh = build_mgh_bytes(
        1,
        [4, 3, 2],
        SINGLE_FRAME,
        MRI_FLOAT,
        spacing,
        dir_cols,
        [10.0, 20.0, 30.0],
        &data_bytes,
    );
    std::fs::write(&path, &mgh)?;

    let image = read_mgh::<TestBackend, _>(&path, &backend)?;
    assert_eq!(image.shape(), [2, 3, 4]);
    // The header stores spacing in `[x, y, z]` order; RITK spacing is
    // `[Δdepth, Δrow, Δcol] = [Δz, Δy, Δx]`, its reverse
    // (`docs/architecture.md` §7–§9; `docs/book/mgh_format.md`).
    let sp = image.spacing();
    assert!((sp[0] - 1.25).abs() < 1e-6, "spacing[0]={}", sp[0]);
    assert!((sp[1] - 0.75).abs() < 1e-6, "spacing[1]={}", sp[1]);
    assert!((sp[2] - 0.5).abs() < 1e-6, "spacing[2]={}", sp[2]);

    // Header `Mdc` columns `[x_ras, y_ras, z_ras]` are `[0,1,0]`, `[-1,0,0]`,
    // `[0,0,1]`. Converting to LPS negates the x and y component of each, and
    // RITK then orders the columns `[depth, row, col] = [z, y, x]`:
    //   depth = z_ras flipped   = [0, 0, 1]
    //   row   = y_ras flipped   = [1, 0, 0]
    //   col   = x_ras flipped   = [0, -1, 0]
    let direction = image.direction();
    assert!((direction[(0, 0)] - 0.0).abs() < 1e-6);
    assert!((direction[(1, 0)] - 0.0).abs() < 1e-6);
    assert!((direction[(2, 0)] - 1.0).abs() < 1e-6);
    assert!((direction[(0, 1)] - 1.0).abs() < 1e-6);
    assert!((direction[(1, 1)] - 0.0).abs() < 1e-6);
    assert!((direction[(2, 1)] - 0.0).abs() < 1e-6);
    assert!((direction[(0, 2)] - 0.0).abs() < 1e-6);
    assert!((direction[(1, 2)] - (-1.0)).abs() < 1e-6);
    assert!((direction[(2, 2)] - 0.0).abs() < 1e-6);

    // FreeSurfer evaluates its header center at CRS = dims/2 = [2, 1.5, 1].
    // Mdc*D*CRS = [-1.125, 1, 1.25] in RAS. Subtract from [10, 20, 30]
    // and negate R and A to obtain the physical LPS point at voxel zero.
    assert_eq!(image.origin().to_array(), [-11.125, -19.0, 28.75]);
    Ok(())
}

/// Byte offset of the `goodRASflag` short: seven big-endian `i32` fields
/// (version, width, height, depth, nframes, type, dof) precede it.
const GOOD_RAS_FLAG_OFFSET: usize = 28;

/// Header dims `[width, height, depth]` of the flag fixtures. Distinct extents
/// make every axis-order or centring mistake visible.
const FLAG_DIMS: [i32; 3] = [4, 3, 2];

/// Write an MGH file with `good_ras_flag` and the given stored RAS block, read
/// it back, and return the image.
fn read_with_flag(
    good_ras_flag: i16,
    spacing: [f32; 3],
    dir_cols: [[f32; 3]; 3],
    c_ras: [f32; 3],
) -> Result<Image<f32, TestBackend, 3>> {
    let dir = tempdir()?;
    let path = dir.path().join("flag.mgh");
    let voxels = FLAG_DIMS.iter().product::<i32>();
    let data_bytes: Vec<u8> = (0..voxels).flat_map(|i| (i as f32).to_be_bytes()).collect();
    let mut mgh = build_mgh_bytes(
        VERSION,
        FLAG_DIMS,
        SINGLE_FRAME,
        MRI_FLOAT,
        spacing,
        dir_cols,
        c_ras,
        &data_bytes,
    );
    mgh[GOOD_RAS_FLAG_OFFSET..GOOD_RAS_FLAG_OFFSET + 2]
        .copy_from_slice(&good_ras_flag.to_be_bytes());
    std::fs::write(&path, &mgh)?;
    Ok(read_mgh::<TestBackend, _>(&path, &TestBackend::default())?)
}

/// LPS position of header voxel `crs = [c, r, s]` by FreeSurfer's own
/// `vox2ras = [Mdc·D | c_ras − Mdc·D·dims/2]` (`MRIxfmCRS2XYZ`), negating R and
/// A for LPS. This is the oracle; it does not call the crate's spatial code.
fn freesurfer_lps(
    crs: [usize; 3],
    spacing: [f32; 3],
    dir_cols: [[f32; 3]; 3],
    c_ras: [f32; 3],
) -> [f64; 3] {
    let mut ras = c_ras.map(f64::from);
    for (axis, column) in dir_cols.iter().enumerate() {
        let offset =
            (crs[axis] as f64 - f64::from(FLAG_DIMS[axis]) / 2.0) * f64::from(spacing[axis]);
        for (component, value) in ras.iter_mut().enumerate() {
            *value += f64::from(column[component]) * offset;
        }
    }
    [-ras[0], -ras[1], ras[2]]
}

/// Assert that every corner voxel of `image` lands where FreeSurfer puts it.
fn assert_matches_freesurfer(
    image: &Image<f32, TestBackend, 3>,
    spacing: [f32; 3],
    dir_cols: [[f32; 3]; 3],
    c_ras: [f32; 3],
) {
    let origin = image.origin().to_array();
    let direction = image.direction();
    let ritk_spacing = image.spacing();
    for crs in [[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1], [3, 2, 1]] {
        // RITK index order is `[depth, row, col] = [s, r, c]`.
        let index = [crs[2], crs[1], crs[0]];
        let expected = freesurfer_lps(crs, spacing, dir_cols, c_ras);
        for (row, &want) in expected.iter().enumerate() {
            let got = origin[row]
                + (0..3)
                    .map(|axis| direction[(row, axis)] * ritk_spacing[axis] * index[axis] as f64)
                    .sum::<f64>();
            assert!(
                (got - want).abs() < 1e-5,
                "voxel {crs:?} component {row}: got {got}, FreeSurfer {want}"
            );
        }
    }
}

/// FreeSurfer's `setDirectionCosine(mri, MRI_CORONAL)` columns (LIA).
const CORONAL_COLUMNS: [[f32; 3]; 3] = [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];

/// A stored RAS block that is plainly not the default, so a reader that uses
/// it for a flag ≤ 0 header, or ignores it for a flag > 0 header, fails.
const STORED_SPACING: [f32; 3] = [0.5, 0.75, 1.25];
const STORED_COLUMNS: [[f32; 3]; 3] = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
const STORED_C_RAS: [f32; 3] = [10.0, 20.0, 30.0];

/// FreeSurfer `mghRead` reads the RAS block only `if (good_ras_flag > 0)` and
/// otherwise calls `setDirectionCosine(mri, MRI_CORONAL)` with the `VOL_GEOM`
/// defaults of unit voxels and `c_ras = 0`
/// (<https://github.com/freesurfer/freesurfer/blob/fe590b4f10da6e92901cadab013e745e8d065796/utils/mriio.cpp#L10950-L11220>).
/// Flags 0 and −1 (the value FreeSurfer's `mghWrite` emits without valid RAS)
/// must therefore give the centred LIA geometry, whatever the stored block.
/// The stored spacing here includes a zero, which would be rejected if read.
#[test]
fn test_read_good_ras_flag_not_positive_uses_freesurfer_coronal_default() -> Result<()> {
    for flag in [0_i16, -1] {
        let image = read_with_flag(flag, [0.0, 99.9, 99.9], STORED_COLUMNS, STORED_C_RAS)?;
        assert_eq!(image.shape(), [2, 3, 4]);
        assert_eq!(image.spacing().to_array(), [1.0, 1.0, 1.0], "flag {flag}");
        // LIA columns z, y, x flipped to LPS, in RITK order [depth, row, col].
        let expected_columns = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]];
        for (axis, column) in expected_columns.iter().enumerate() {
            for (row, &want) in column.iter().enumerate() {
                assert_eq!(
                    image.direction()[(row, axis)],
                    want,
                    "flag {flag} ({row},{axis})"
                );
            }
        }
        // RAS of voxel 0 is −Mdc·dims/2 = −[(−2,0,0) + (0,0,−1.5) + (0,1,0)]
        // = (2, −1, 1.5); LPS negates R and A.
        assert_eq!(image.origin().to_array(), [-2.0, 1.0, 1.5], "flag {flag}");
        assert_matches_freesurfer(&image, [1.0; 3], CORONAL_COLUMNS, [0.0; 3]);
        let first = image.data_slice().map(|voxels| voxels[..3].to_vec())?;
        assert_eq!(first, [0.0, 1.0, 2.0]);
    }
    Ok(())
}

/// Any positive flag marks the stored block valid (`good_ras_flag > 0`), so
/// flags 1 and 2 both keep the stored geometry.
#[test]
fn test_read_good_ras_flag_positive_uses_stored_block() -> Result<()> {
    for flag in [1_i16, 2] {
        let image = read_with_flag(flag, STORED_SPACING, STORED_COLUMNS, STORED_C_RAS)?;
        assert_eq!(image.spacing().to_array(), [1.25, 0.75, 0.5], "flag {flag}");
        assert_eq!(
            image.origin().to_array(),
            [-11.125, -19.0, 28.75],
            "flag {flag}"
        );
        assert_matches_freesurfer(&image, STORED_SPACING, STORED_COLUMNS, STORED_C_RAS);
    }
    Ok(())
}

/// The writer always emits flag 1 with the image's geometry, so a flag-0 file
/// written back keeps FreeSurfer's coronal placement explicitly.
#[test]
fn test_write_after_flag_zero_read_keeps_coronal_default() -> Result<()> {
    let image = read_with_flag(0, [0.0, 99.9, 99.9], STORED_COLUMNS, STORED_C_RAS)?;
    let dir = tempdir()?;
    let path = dir.path().join("rewritten.mgh");
    write_mgh(&image, &path, &TestBackend::default())?;
    let bytes = std::fs::read(&path)?;
    assert_eq!(
        i16::from_be_bytes([bytes[GOOD_RAS_FLAG_OFFSET], bytes[GOOD_RAS_FLAG_OFFSET + 1]]),
        1
    );
    let reread = read_mgh::<TestBackend, _>(&path, &TestBackend::default())?;
    assert_eq!(reread.origin().to_array(), image.origin().to_array());
    assert_eq!(reread.spacing().to_array(), image.spacing().to_array());
    assert_eq!(reread.direction(), image.direction());
    assert_matches_freesurfer(&reread, [1.0; 3], CORONAL_COLUMNS, [0.0; 3]);
    Ok(())
}
