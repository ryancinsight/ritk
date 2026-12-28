unsafe extern "C" {
    fn clock() -> i64;
}
fn main() -> std::io::Result<()> {
    use std::io::Write;
    let mut results = std::io::BufWriter::new(std::fs::File::create("paired.log")?);
    for n in [32, 48] {
        for affine in [false, true] {
            let fixed = phantom(n, false, false);
            let moving = phantom(n, true, affine);
            for rep in 0..=if n == 32 { 12 } else { 2 } {
                for legacy in [rep % 2 == 0, rep % 2 != 0] {
                    if n > 32 && legacy {
                        continue;
                    }
                    let mut m = map(affine);
                    if legacy {
                        m.set(
                            "Optimizer",
                            vec!["AdaptiveStochasticGradientDescent".into()],
                        );
                    }
                    let maps = [m];

                    let baseline = begin();
                    let start = std::time::Instant::now();
                    let cpu = unsafe { clock() };
                    let out = register(&fixed, &moving, &maps).expect("valid");
                    let cpu_ms = (unsafe { clock() } - cpu) as f64 / 1000.;
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    let calls = COUNT.load(Relaxed);
                    let peak = PEAK.load(Relaxed) - baseline;
                    let s = &out.stages[0];
                    if !legacy {
                        assert!(peak < 16384 && calls <= 105);
                    }
                    let p = out.transform.sections[0]
                        .get_numbers("TransformParameters")
                        .expect("output");
                    writeln!(results, "{n} {affine} {legacy} {rep} {ms:.4} {calls} {peak} {cpu_ms:.4} {} {} {:?} {:?}",s.iterations,s.final_metric,s.lbfgs,p)?;
                }
            }
        }
    }
    results.flush()
}
