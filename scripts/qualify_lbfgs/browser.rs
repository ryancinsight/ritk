#[unsafe(no_mangle)]
pub extern "C" fn run(affine: i32, legacy: i32) -> f64 {
    let a = affine != 0;
    let fixed = phantom(32, false, false);
    let moving = phantom(32, true, a);
    let mut input = map(a);
    if legacy != 0 {
        input.set(
            "Optimizer",
            vec!["AdaptiveStochasticGradientDescent".into()],
        );
    }
    let maps = [input];
    let baseline = begin();
    let out = register(&fixed, &moving, &maps).expect("register");
    LAST_PEAK.store(PEAK.load(Relaxed) - baseline, Relaxed);
    LAST_CALLS.store(COUNT.load(Relaxed), Relaxed);
    let s = &out.stages[0];
    assert_eq!(s.lbfgs.len(), usize::from(legacy == 0));
    if legacy == 0 {
        assert!(s.iterations > 0);
        let points =
            transformix_points(&[[15.5; 3], [23.5, 9.5, 18.5]], &out.transform).expect("points");
        let goal = if a {
            [24.92, 8.38, 19.22]
        } else {
            [25., 8.5, 19.25]
        };
        for i in 0..3 {
            assert!((points[0][i] - [17., 14.5, 16.25][i]).abs() < 0.15);
            assert!((points[1][i] - goal[i]).abs() < 0.5);
        }
    }
    s.final_metric
}

static LAST_PEAK: AtomicUsize = AtomicUsize::new(0);
static LAST_CALLS: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn peak() -> usize {
    LAST_PEAK.load(Relaxed)
}

#[unsafe(no_mangle)]
pub extern "C" fn calls() -> usize {
    LAST_CALLS.load(Relaxed)
}
