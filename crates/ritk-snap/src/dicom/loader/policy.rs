//! Native file imports use one immutable policy across the study and its workers.
//! Pathless uploads, previews and the shared parser keep their own limits.
use ritk_io::DicomReadBudget;

pub(crate) fn disk_budget() -> &'static DicomReadBudget {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static NATIVE: std::sync::LazyLock<DicomReadBudget> = std::sync::LazyLock::new(|| {
            let base = DicomReadBudget::DEFAULT;
            let mut parser = base.parser();
            parser.max_alloc_bytes = 320 * 1024 * 1024;
            DicomReadBudget::try_new_with_max_instances(
                parser,
                base.max_retained_bytes(),
                base.max_decoded_bytes(),
                base.max_instances(),
            )
            .expect("the default study limits are nonzero")
        });
        &NATIVE
    }
    #[cfg(target_arch = "wasm32")]
    {
        &DicomReadBudget::DEFAULT
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn only_the_native_member_ceiling_changes() {
    let base = DicomReadBudget::DEFAULT;
    let mut native = disk_budget().parser();
    assert_eq!(native.max_alloc_bytes, 320 << 20);
    assert_eq!(base.parser().max_alloc_bytes, 64 << 20);
    native.max_alloc_bytes = base.parser().max_alloc_bytes;
    assert_eq!(native, base.parser());
    assert_eq!(
        disk_budget().max_retained_bytes(),
        base.max_retained_bytes()
    );
    assert_eq!(disk_budget().max_decoded_bytes(), base.max_decoded_bytes());
    assert_eq!(disk_budget().max_instances(), base.max_instances());
}
