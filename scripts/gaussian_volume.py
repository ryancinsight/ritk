from pathlib import Path
from subprocess import check_output
src=Path('crates/ritk-filter/src')
path=src/'discrete_gaussian'
def old(file):
    return check_output(['git','show','110ab3ba51319b432957d96e62e34aeaa44196e7:'+file.as_posix()],text=True)
base=old(path/'mod.rs').split('/// Retain the smallest')[1].split('#[cfg(test)]')[0]
s='mod baseline { mod bessel {\n'+old(path/'bessel.rs')+'\n}\n'+old(path/'convolve.rs')+'\n/// Retain the smallest'+base+'\n}\n'
s+="""
#[test]
fn benchmark_volume_1565() {
    use std::{time::Instant,hint::black_box};
    let spacing = Spacing::new([1.0;3]);
    for dims in [[48usize,96,128],[96,128,192]] {
        let n:usize=dims.iter().product();
        let src:Vec<f32>=(0..n).map(|i| ((i*73+i/31)%997) as f32/997.0).collect();
        for t in [100.,900.,4096.,10000.] {
            let mut saved=None;
            let mut timings = [Vec::new(),Vec::new(),Vec::new()];
            for rep in 0..6 {
                for offset in 0..3 {
                    let mode=(rep+offset)%3;
                    let input=src.clone();
                    let start=Instant::now();
                    let out=if mode==2 {
                        discrete_gaussian_smooth_flat(input,dims,&spacing,&[t],0.01,SpacingMode::Voxel)
                    } else {
                        let k=std::array::from_fn(|axis| Some(if mode==0 {
                            baseline::gaussian_operator_1d(t,0.01)
                        } else {
                            gaussian_operator_1d(t,0.01,dims[axis],0)
                        }));
                        baseline::convolve_separable(input,dims,&k)
                    };
                    black_box(&out);
                    let us=start.elapsed().as_micros();
                    if rep>0 { timings[mode].push(us); }
                    if rep==0 {
                        assert!(out.iter().all(|x| x.is_finite()));
                        if mode==1 {saved=Some(out);}
                        else if mode==2 {
                            let err=out.iter().zip(saved.as_ref().unwrap()).map(|(a,b)|(a-b).abs()).fold(0.0_f32,f32::max);
                            println!("MAXERR {dims:?} {t} {err}");
                            assert!(err<1e-5);
                        }
                    }
                }
            }
            for sample in &mut timings {sample.sort();}
            println!("VOLUME {dims:?} t={t} us old={} direct={} optimized={} samples={timings:?}",timings[0][2],timings[1][2],timings[2][2]);
        }
    }
}
"""
with (src/'tests_discrete_gaussian.rs').open('a') as f:f.write(s)
