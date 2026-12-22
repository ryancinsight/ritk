//! Classic MR fallback only when every contrast supplies the same set of planes.
use super::{positions_coincide, CatalogInstance};
use ritk_dicom::DicomTag;
use std::collections::HashMap;

pub(in crate::format::dicom::series) const ECHO_TIME: DicomTag = DicomTag::new(0x18, 0x81);
pub(in crate::format::dicom::series) const IMAGE_TYPE: DicomTag = DicomTag::new(8, 8);
pub(in crate::format::dicom::series) const COMPLEX_COMPONENT: DicomTag = DicomTag::new(8, 0x9208);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Contrast {
    // Finite positive DS milliseconds, canonical across equivalent decimal spellings.
    time: Option<std::num::NonZeroU64>,
    component: Option<&'static str>,
}

fn component(text: &str) -> Option<&'static str> {
    match text.trim() {
        "M" | "MAGNITUDE" | "SW_M_FFE" => Some("magnitude"),
        "P" | "PHASE" | "SW_P_FFE" => Some("phase"),
        "R" | "REAL" => Some("real"),
        "I" | "IMAGINARY" => Some("imaginary"),
        _ => None,
    }
}

impl Contrast {
    pub(in crate::format::dicom::series) fn parse(
        time: Option<&str>,
        explicit: Option<&str>,
        image: Option<&str>,
    ) -> Self {
        let time = time
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.)
            .and_then(|v| std::num::NonZeroU64::new(v.to_bits()));
        let legacy = image.and_then(|v| v.split('\\').nth(2)).and_then(component);
        let component = match explicit.map(str::trim).filter(|s| !s.is_empty()) {
            Some(v) => component(v).filter(|&c| legacy.is_none_or(|other| other == c)),
            None => legacy,
        };
        Self { time, component }
    }
    pub(super) fn append(self, parts: &mut Vec<String>) {
        if let Some(t) = self.time {
            parts.push(format!("TE {} ms", f64::from_bits(t.get())));
        }
        if let Some(c) = self.component {
            parts.push(c.to_owned());
        }
    }
}

pub(super) fn resolve(instances: &mut [CatalogInstance]) {
    if !instances.iter().any(|i| i.contrast != Contrast::default()) {
        return;
    }
    let mut buckets = HashMap::new();
    for (index, item) in instances.iter().enumerate() {
        if item.modality.as_str() == "MR" {
            buckets
                .entry((item.uid, &item.stack))
                .or_insert_with(Vec::new)
                .push(index);
        }
    }
    let mut decisions = Vec::new();
    for indices in buckets.values() {
        let initial = instances[indices[0]].contrast;
        let varied = |f: fn(Contrast) -> bool| indices.iter().any(|&i| f(instances[i].contrast));
        let time = indices
            .iter()
            .any(|&i| instances[i].contrast.time != initial.time)
            && !varied(|v| v.time.is_none());
        let component = indices
            .iter()
            .any(|&i| instances[i].contrast.component != initial.component)
            && !varied(|v| v.component.is_none());
        if !time && !component {
            continue;
        }
        let key = |i: usize| {
            let mut key = instances[i].contrast;
            if !time {
                key.time = None;
            }
            if !component {
                key.component = None;
            }
            key
        };
        let mut groups = HashMap::new();
        for &i in indices {
            groups.entry(key(i)).or_insert_with(Vec::new).push(i);
        }
        if indices.iter().any(|&i| instances[i].position.is_none()) {
            continue;
        }
        // Sort along the coordinate with the greatest spread, avoiding roundoff
        // in the two nearly constant coordinates of axis-aligned acquisitions.
        let position = |i: usize| instances[i].position.expect("positions checked");
        let span = |axis: usize| {
            let mut min = position(indices[0])[axis];
            let mut max = min;
            for &i in indices {
                let v = position(i)[axis];
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            max - min
        };
        let mut axis = 0;
        for next in 1..3 {
            if span(next) > span(axis) {
                axis = next;
            }
        }
        for group in groups.values_mut() {
            group.sort_unstable_by(|&a, &b| {
                position(a)[axis]
                    .partial_cmp(&position(b)[axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let first = &groups[&key(indices[0])];
        if groups.values().all(|g| {
            g.len() == first.len()
                && g.iter()
                    .zip(first)
                    .all(|(&a, &b)| positions_coincide(position(a), position(b)))
                && g.windows(2)
                    .all(|w| !positions_coincide(position(w[0]), position(w[1])))
        }) {
            decisions.extend(indices.iter().map(|&i| (i, key(i))));
        }
    }
    for (i, contrast) in decisions {
        instances[i].stack.contrast = contrast;
    }
}
