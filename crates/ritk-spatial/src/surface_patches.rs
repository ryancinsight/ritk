//! Estimate local surface orientation from measured triangle area. A patch
//! has low confidence near thin fragments and opposing depth discontinuities.
use crate::surface::SurfacePoint;
use leto::Vector3;
use moirai_parallel::{map_collect_with, Parallel};
use std::collections::HashMap;

/// Return the original sample positions with area-weighted local normals.
/// `minimum` is the length of the mean unit normal, between zero and one.
/// A complete planar disc has weighted area πr²/2 under this radial kernel.
pub fn coherent_patches(
    source: &[(SurfacePoint, f64)],
    radius: f64,
    minimum: f64,
) -> Vec<SurfacePoint> {
    if radius <= 0.
        || !radius.is_finite()
        || !(0.0..=1.0).contains(&minimum)
        || source.iter().any(|(s, area)| {
            !area.is_finite()
                || *area <= 0.
                || s.xyz
                    .iter()
                    .any(|v| !v.is_finite() || (v / radius).abs() > i32::MAX as f64 - 2.)
                || !(0.99..=1.01).contains(&Vector3::<f64>::from(s.normal).norm())
        })
    {
        return vec![];
    }
    let bin = |p: [f64; 3]| p.map(|a| (a / radius).floor() as i32);
    let mut groups: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, (s, _)) in source.iter().enumerate() {
        groups.entry(bin(s.xyz)).or_default().push(i);
    }
    let r2 = radius * radius;
    map_collect_with::<Parallel, _, _, _>(source, |&(s, _)| {
        let [a, b, c] = bin(s.xyz);
        let p = Vector3::<f64>::from(s.xyz);
        let mut n = Vector3::<f64>::zeros();
        let mut total = 0.;
        for x in a - 1..=a + 1 {
            for y in b - 1..=b + 1 {
                for z in c - 1..=c + 1 {
                    let Some(ids) = groups.get(&[x, y, z]) else {
                        continue;
                    };
                    for &i in ids {
                        let (t, area) = source[i];
                        let d2 = (Vector3::<f64>::from(t.xyz) - p).norm_squared();
                        if d2 >= r2 {
                            continue;
                        }
                        let w = area * (1. - d2 / r2);
                        n += Vector3::<f64>::from(t.normal) * w;
                        total += w;
                    }
                }
            }
        }
        if total < 0.7 * r2 || n.norm() < minimum * total {
            return None;
        }
        Some(SurfacePoint {
            xyz: s.xyz,
            normal: (n / n.norm()).into(),
        })
    })
    .into_iter()
    .flatten()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_positions_but_rejects_opposing_sheets() {
        let mut samples: Vec<_> = (-6..=6)
            .flat_map(|x| {
                (-6..=6).map(move |y| {
                    (
                        SurfacePoint {
                            xyz: [x as f64, y as f64, 1.],
                            normal: [0., 0., 1.],
                        },
                        1.,
                    )
                })
            })
            .collect();
        let patch = coherent_patches(&samples, 3., 0.87);
        assert!(patch.iter().any(|p| p.xyz == [0., 0., 1.]));
        assert!(patch
            .iter()
            .all(|p| p.normal == [0., 0., 1.] && p.xyz[2] == 1.));
        let reversed: Vec<_> = samples
            .iter()
            .map(|(s, a)| {
                (
                    SurfacePoint {
                        xyz: s.xyz,
                        normal: [0., 0., -1.],
                    },
                    *a,
                )
            })
            .collect();
        samples.extend(reversed);
        assert!(coherent_patches(&samples, 3., 0.87).is_empty());
    }
}
