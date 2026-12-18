use super::*;

#[test]
fn non_finite_scl_slope_loads_unscaled_identity_samples() {
    for slope in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bytes = raw_nifti1_document(false, 0);
        put_float(&mut bytes, 112, slope, false);
        put_float(&mut bytes, 116, 100.0, false);

        let document =
            NiftiDocument::from_bytes(&bytes).expect("header parses with non-finite scl_slope");
        let series = document
            .to_stored_series()
            .expect("non-finite scl_slope disables scaling");
        let volume = &series.volumes()[0];

        assert_eq!(volume.calibration(), &IntensityCalibration::Identity);
        assert_eq!(
            volume
                .samples()
                .encode(ByteOrder::LeastSignificantByteFirst)
                .expect("samples encode"),
            vec![9, 8]
        );
    }
}
