//! Projection views sharing a UID remain separately accessible. Classification
//! uses Image Type (0008,0008) of classic CT/MR, never filenames or free text.
use super::CatalogInstance;
use crate::format::dicom::reader::geometry::same_orientation;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum View {
    #[default]
    Ordinary,
    Mpr(usize),
    Localizer(usize),
}

impl View {
    pub(in crate::format::dicom::series) fn parse(image_type: &str) -> Self {
        let mut fields = image_type.split('\\').map(str::trim);
        let derived = fields.next() == Some("DERIVED");
        match fields.nth(1) {
            Some("LOCALIZER") => Self::Localizer(1),
            Some("MPR") if derived => Self::Mpr(1),
            _ => Self::Ordinary,
        }
    }

    pub(super) fn label(self) -> String {
        match self {
            Self::Ordinary => "image stack".to_owned(),
            Self::Mpr(n) => format!("MPR view {n}"),
            Self::Localizer(n) => format!("localizer {n}"),
        }
    }
}

/// Tolerance matching is not transitive. Sort the declared axes and admit
/// a plane only if the componentwise extrema still agree. Thus *any* two
/// members of each group pass the reader's orientation bound, independent
/// of file order or of which plane is first in spatial order. No image is
/// duplicated or dropped. Unknown axes cannot establish an orientation split.
/// O(n log n) time and O(n) indices only for explicitly declared views.
pub(super) fn resolve(items: &mut [CatalogInstance]) {
    let mut buckets = HashMap::new();
    for (i, item) in items.iter().enumerate() {
        if item.stack.view != View::Ordinary {
            buckets
                .entry((item.uid, item.stack.view))
                .or_insert_with(Vec::new)
                .push(i);
        }
    }
    for ((_, kind), indices) in buckets {
        if indices.len() < 2 {
            continue;
        }
        let axes = indices
            .into_iter()
            .map(|i| {
                let axes = items[i]
                    .orientation
                    .filter(|a| a.iter().all(|c| c.is_finite()))?;
                Some((i, axes))
            })
            .collect::<Option<Vec<_>>>();
        let Some(mut axes) = axes else {
            continue;
        };
        axes.sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).expect("finite direction cosines"));
        let mut low = axes[0].1;
        let mut high = low;
        let mut group = 1;
        for (i, basis) in axes {
            let min = std::array::from_fn(|j| low[j].min(basis[j]));
            let max = std::array::from_fn(|j| high[j].max(basis[j]));
            if same_orientation(min, max) {
                low = min;
                high = max;
            } else {
                group += 1;
                low = basis;
                high = basis;
            }
            items[i].stack.view = match kind {
                View::Mpr(_) => View::Mpr(group),
                View::Localizer(_) => View::Localizer(group),
                View::Ordinary => unreachable!("ordinary acquisitions do not enter view buckets"),
            };
        }
    }
}
