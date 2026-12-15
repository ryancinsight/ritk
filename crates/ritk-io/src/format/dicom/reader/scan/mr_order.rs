//! Display geometry for classic MR. Never synthesize source tags.
use super::super::{
    geometry::{dot, slice_normal_from_iop},
    types::DicomSliceMetadata,
};
use aequitas::systems::si::units::Millimeter;
use anyhow::{Context, Result};

#[derive(Clone, Copy)]
pub(crate) struct Plane {
    pub position: Option<[f64; 3]>,
    pub orientation: Option<[f64; 6]>,
    pub location: Option<f64>,
    pub number: Option<i32>,
}

pub(crate) struct Grid {
    pub origin: [f64; 3],
    pub pitch: f64,
    by_location: bool,
    reverse: bool,
}

impl Plane {
    fn key(self, location: bool) -> Option<f64> {
        if location {
            self.location.filter(|v| v.is_finite())
        } else {
            self.number.map(f64::from)
        }
    }
}

// DICOM PS3.3 C.7.6.2.1.2 leaves the reference point of Slice Location
// unspecified. Fit both offset and sign to the measured planes. Timestamps
// may describe interleaved acquisition and cannot establish spatial order.
fn fit(planes: &mut [Plane], n: [f64; 3], by_location: bool) -> Option<Grid> {
    if planes.iter().any(|p| p.key(by_location).is_none()) {
        return None;
    }
    let key = |p: Plane| p.key(by_location).unwrap_or_default();
    planes.sort_unstable_by(|a, b| key(*a).total_cmp(&key(*b)));
    let (first, start) = planes
        .iter()
        .enumerate()
        .find_map(|(i, p)| Some((i, p.position?)))?;
    let (last, end) = planes
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, p)| Some((i, p.position?)))?;
    // Only a calibrated length can place a missing endpoint. Require an
    // additional measured plane to check that extrapolation.
    if (first != 0 || last + 1 != planes.len())
        && (!by_location
            || first > 1
            || last + 2 < planes.len()
            || planes.iter().filter(|p| p.position.is_some()).count() < 3)
    {
        return None;
    }
    let step = (dot(end, n) - dot(start, n)) / (last - first) as f64;
    let pitch = step.abs();
    if !pitch.is_finite() || pitch <= 1e-3 {
        return None;
    }
    let tolerance = (pitch * 0.01).min(0.01);
    let stride = if by_location { pitch } else { 1.0 };
    let key0 = key(planes[0]);
    for (i, p) in planes.iter().enumerate() {
        if (key(*p) - key0 - i as f64 * stride).abs() > tolerance {
            return None;
        }
        if let Some(pos) = p.position {
            let distance = (i as f64 - first as f64) * step;
            if !(0..3).all(|axis| (pos[axis] - start[axis] - n[axis] * distance).abs() <= tolerance)
            {
                return None;
            }
        }
    }
    let reverse = step.is_sign_negative();
    let offset = if reverse {
        planes.len() - 1 - first
    } else {
        first
    };
    let origin = std::array::from_fn(|i| start[i] - n[i] * pitch * offset as f64);
    Some(Grid {
        origin,
        pitch,
        by_location,
        reverse,
    })
}

pub(crate) fn plan(planes: &mut [Plane]) -> Option<Grid> {
    let iop = planes.first()?.orientation?;
    let n = slice_normal_from_iop(iop)?;
    if !planes.iter().all(|p| {
        p.orientation
            .is_some_and(|o| o.into_iter().zip(iop).all(|(a, b)| (a - b).abs() < 1e-5))
    }) {
        return None;
    }
    let Some(location) = fit(planes, n, true) else {
        return fit(planes, n, false);
    };
    // With two or more missing positions the measured anchors can admit
    // different permutations of the same gap. If both keys independently
    // pass calibration, require the same ascending patient-plane order.
    if planes
        .iter()
        .filter(|p| p.position.is_none())
        .nth(1)
        .is_some()
        && let Some(number) = fit(planes, n, false)
    {
        // fit left the planes ordered by number. A scanner may number
        // slices in the opposite direction to its location coordinate.
        let descending = location.reverse != number.reverse;
        if planes
            .windows(2)
            .any(|w| (w[0].location > w[1].location) != descending)
        {
            return None;
        }
    }
    Some(location)
}

pub(super) fn recover(slices: &mut [DicomSliceMetadata]) -> Result<Option<Grid>> {
    if slices.len() < 2
        || slices.iter().all(|s| s.image_position_patient.is_some())
        || slices.iter().all(|s| s.image_position_patient.is_none())
    {
        return Ok(None);
    }
    let mut planes = slices
        .iter()
        .map(|s| Plane {
            position: s.image_position_mm(),
            orientation: s.image_orientation_patient,
            location: s.slice_location.map(|l| l.in_unit::<Millimeter>()),
            number: s.instance_number,
        })
        .collect::<Vec<_>>();
    let grid = plan(&mut planes).context("no unambiguous MR plane sequence")?;
    if grid.by_location {
        let location =
            |s: &DicomSliceMetadata| s.slice_location.map_or(0., |l| l.in_unit::<Millimeter>());
        slices.sort_unstable_by(|a, b| location(a).total_cmp(&location(b)));
    } else {
        slices.sort_unstable_by_key(|s| s.instance_number);
    }
    if grid.reverse {
        slices.reverse();
    }
    Ok(Some(grid))
}

#[cfg(test)]
mod tests {
    use super::{plan, Plane};

    #[test]
    fn repeated_gap_requires_agreement_between_calibrated_orders() {
        let mut planes = [0, 1, 2, 3].map(|i| Plane {
            position: matches!(i, 0 | 3).then_some([0., 0., 2. * f64::from(i)]),
            orientation: Some([1., 0., 0., 0., 1., 0.]),
            number: Some(i + 1),
            location: Some(17. - 2. * f64::from(i)),
        });
        let grid = plan(&mut planes).expect("opposite directions agree");
        assert!(grid.origin.iter().all(|x| x.abs() < f64::EPSILON));
        assert!((grid.pitch - 2.).abs() < f64::EPSILON);
        for plane in &mut planes {
            if plane.position.is_none() {
                plane.number = plane.number.map(|n| 5 - n);
            }
        }
        assert!(plan(&mut planes).is_none());
    }
}
