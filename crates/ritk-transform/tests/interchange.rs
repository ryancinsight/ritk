//! File records keep fixed parameters separate from their live mapping.
use anyhow::Result;
use consus_io::MemCursor;
use ritk_transform::{CompositeTransform, ItkTransformFile, TransformDescription as R};

#[test]
fn centered_queue_reverses_once() -> Result<()> {
    let text = "#Insight Transform File V1.0
#Transform 0
Transform: CompositeTransform_double_2_2
#Transform 1
Transform: AffineTransform_double_2_2
Parameters: 2 0 0 3 4 5
FixedParameters: 7 -2
#Transform 2
Transform: TranslationTransform_double_2_2
Parameters: 3 1
FixedParameters:
";
    let f = ItkTransformFile::from_tfm_str(text)?;
    assert_eq!(f.blocks()[1].fixed_parameters, [7., -2.]);
    assert_eq!(ItkTransformFile::from_tfm_str(&f.to_tfm_string())?, f);
    let bytes = f.write_h5(MemCursor::new())?.into_bytes();
    assert!(ItkTransformFile::read_h5(MemCursor::from_bytes(bytes.clone()), 9).is_err());
    let back = ItkTransformFile::read_h5(MemCursor::from_bytes(bytes), 10)?;
    assert_eq!(f, back);
    let mut sink = Vec::new();
    assert!(back.write_mat(&mut sink).is_err());
    assert!(sink.is_empty());
    // (2,3) -> (5,4) -> (7,21).
    assert_eq!(back.into_live::<2>()?.map_point([2., 3.]), [7., 21.]);
    let c = CompositeTransform::from_tfm_str(text)?;
    assert!(matches!(c.transforms[0], R::Translation { .. }));
    assert_eq!(CompositeTransform::from_tfm_str(&c.to_tfm_string()?)?, c);
    Ok(())
}

#[test]
fn malformed_records_fail_before_use() {
    for body in [
        "Transform: CompositeTransform_double_3_3",
        "Transform: Euler3DTransform_double_3_3\nParameters: 1 2 3 4 5 6\nFixedParameters: 0 0 0 2",
        "Transform: BSplineTransform_double_2_2\nFixedParameters: 4.5 4 0 0 1 1 1 0 0 1",
        "Transform: TranslationTransform_double_2_2\nParameters: 1 2\nParameters: 3 4",
        "Transform: TranslationTransform_double_2_2\nParameters: NaN 1",
        "Transform: DisplacementFieldTransform_double_2_2\nFixedParameters: 1e20 1e20 0 0 1 1 1 0 0 1",
    ] {
        assert!(ItkTransformFile::from_tfm_str(&format!("#Insight Transform File V1.0\n{body}")).is_err());
    }
}

#[test]
fn mat_type_and_empty_fixed_are_preserved() -> Result<()> {
    let mut c = CompositeTransform::new(2);
    c.push(R::Translation {
        offset: vec![-1.25, 3.5],
    });
    let f = ItkTransformFile::from_description(&c)?;
    let mut buf = Vec::new();
    f.write_mat(&mut buf)?;
    assert_eq!(ItkTransformFile::from_mat(&buf)?, f);
    assert!(ItkTransformFile::from_mat(&buf[..buf.len() - 1]).is_err());
    Ok(())
}
