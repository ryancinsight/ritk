from pathlib import Path
from tempfile import TemporaryDirectory
from subprocess import run
src=Path('crates/ritk-filter')
with TemporaryDirectory() as tmp:
    root=Path(tmp)

    def extract(base,name):
        d=base/src/'src/discrete_gaussian'
        def read(file):
            if name=='old':
                return run(['git','show','98082bdb0169f603e3d8a3a5e0eb4848317f877c:'+file.as_posix()],check=True,capture_output=True,text=True).stdout
            return file.read_text()
        s=read(d/'mod.rs')
        s=s[s.index('/// Maximum one-sided' if name=='old' else '/// Retain the smallest'):].split('#[cfg(test)]')[0]
        if name=='old':s='use self::bessel::*;\n'+s
        return 'mod '+name+' { mod bessel {\n'+read(d/'bessel.rs')+'\n}\n'+s.replace('tracing::warn!', 'warn_stub!')+'\n}\n'
    s='macro_rules! warn_stub { ($($tokens:tt)*) => {} }\n'+extract(Path('.'),'old')
    s+=(src/'src/discrete_gaussian/convolve.rs').read_text().split('/// Convolve flat')[0]
    s+=extract(Path('.'),'new')+"""
fn main() {
    use std::{hint::black_box, time::Instant};
    let input: Vec<f32> = (0..1024).map(|i| (i%37) as f32).collect();
    let mut output=vec![0.0;1024];
    for t in [1., 10., 100., 400., 720., 900., 4096., 4096.1, f64::MAX] {
        for (label, f) in [("old", old::gaussian_operator_1d as fn(f64,f64)->Vec<f32>),
                           ("new", new::gaussian_operator_1d)] {
            let k=f(t,0.01);
            if label=="new" && t==900.0 {
                assert_eq!(k.len(),155);
                assert!((f64::from(k[77])-0.013431473866732825).abs()<1e-9);
            }
            let sum=k.iter().copied().map(f64::from).sum::<f64>();
            if label=="new" { assert!((sum-1.).abs()<1e-7); }
            if sum.is_finite() {
                let mut times=[0u128;7];
                for time in &mut times {
                    let start=Instant::now();
                    for _ in 0..500 {
                        conv1d_replicate(black_box(&input),black_box(&k),black_box(&mut output));
                    }
                    *time=start.elapsed().as_nanos()/500;
                }
                times.sort();
                assert!(output.iter().all(|x| x.is_finite()));
                println!("line {label} {t:e} median={} ns",times[3]);
            }
            let mut samples=[0u128;7];
            for sample in &mut samples {
                let start=Instant::now();
                for _ in 0..10000 { black_box(f(black_box(t),0.01)); }
                *sample=start.elapsed().as_nanos()/10000;
            }
            samples.sort();
            println!("{label} {t:e} taps={} sum={sum} median={} ns",k.len(),samples[3]);
        }
    }
}
"""
    (root/'bench.rs').write_text(s)
    run(['rustc','--edition=2021','-O','bench.rs'],cwd=root,check=True)
    run([str(root/('bench.exe' if __import__('os').name=='nt' else 'bench'))],check=True)
