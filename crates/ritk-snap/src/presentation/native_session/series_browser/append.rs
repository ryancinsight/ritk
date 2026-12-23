//! Keep every open pane, cached thumbnail and pointer target bound to its
//! original index. A later patient or study may interleave with earlier rows.
use super::{SeriesBrowser, SeriesChoice, SeriesTree};
use anyhow::Result;
use std::collections::HashMap;

impl SeriesBrowser {
    pub(in crate::presentation::native_session) fn append(
        &mut self,
        sets: Vec<SeriesTree<'static>>,
        deduplicate: bool,
    ) -> Result<usize> {
        let mut known = HashMap::<_, Vec<_>>::new();
        if deduplicate {
            for choice in &self.choices {
                let info = &choice.acquisition;
                known
                    .entry((info.series_instance_uid(), info.file_paths.as_slice()))
                    .or_default()
                    .push(info.mr_stack());
            }
        }
        let mut rows = Vec::new();
        for tree in sets {
            let other = Self::from_tree(&tree, None)?;
            for mut choice in other.choices {
                let info = &choice.acquisition;
                if deduplicate
                    && known
                        .get(&(info.series_instance_uid(), info.file_paths.as_slice()))
                        .is_some_and(|stacks| stacks.contains(&info.mr_stack()))
                {
                    continue;
                }
                choice.description = info.catalog_title(self.len() + rows.len()).into();
                rows.push(choice);
            }
        }
        let count = rows.len();
        if count != 0 {
            self.choices.try_reserve(count)?;
            self.choices.extend(rows);
            self.number_rows();
        }
        Ok(count)
    }

    pub(in crate::presentation::native_session) fn number_rows(&mut self) {
        (self.patient_count, self.study_count) = number_rows(&mut self.choices);
    }
}

#[derive(Default)]
struct Patient<'a> {
    number: usize,
    studies: HashMap<(Option<&'a str>, Option<usize>), usize>,
    study_count: usize,
}

/// Same identity rules as SeriesTree::from_entries, without regrouping rows.
/// Count first, then fill the denominator on every card of each study.
fn number_rows(rows: &mut [SeriesChoice]) -> (usize, usize) {
    let mut patients = HashMap::<_, Patient<'_>>::new();
    let mut totals = Vec::new();
    let mut membership = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter_mut().enumerate() {
        let id = row.acquisition.patient_id.as_str();
        let next = patients.len() + 1;
        let patient = patients
            .entry((id, id.is_empty().then_some(index)))
            .or_insert_with(|| Patient {
                number: next,
                ..Patient::default()
            });
        row.patient_number = patient.number;
        let key = row.study_uid.as_deref().or(row.study_date.as_deref());
        let study = *patient
            .studies
            .entry((key, key.is_none().then_some(index)))
            .or_insert_with(|| {
                patient.study_count += 1;
                totals.push((patient.study_count, 0));
                totals.len() - 1
            });
        let (number, count) = &mut totals[study];
        *count += 1;
        row.study_number = *number;
        row.study_series_number = *count;
        membership.push(study);
    }
    let counts = (patients.len(), totals.len());
    for (row, study) in rows.iter_mut().zip(membership) {
        row.study_series_count = totals[study].1;
    }
    counts
}
