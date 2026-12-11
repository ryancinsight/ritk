//! Order acquired images by instance number, position, time, or file name.
//!
//! The comparator is the library contract. A viewer applies the returned
//! permutation to source instances; it does not invent a second ordering.

use aequitas::systems::si::{
    quantities::{Length, Time},
    units::Millimeter,
};
use std::cmp::Ordering;

/// How a caller asks to order the images of one series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageSortMode {
    /// Instance Number (0020,0013). A missing number sorts after a present one.
    InstanceNumber,
    /// Projection of Image Position (Patient) onto the series slice normal.
    #[default]
    Position,
    /// Content Time (0008,0033), or Acquisition Time (0008,0032) when content
    /// time is absent. The value is seconds from midnight.
    AcquisitionTime,
    /// The file name of the instance, not its directory.
    FileName,
}

/// One acquired image's sort fields.
///
/// Position is a patient-space length. Acquisition time is a time of day
/// measured from midnight. Neither field is a bare scalar that could be
/// swapped with the other.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageSortRecord {
    /// Instance Number (0020,0013).
    pub instance_number: Option<i32>,
    /// Image Position (Patient), in millimetres stored as a length.
    pub position: Option<[Length; 3]>,
    /// Image Orientation (Patient). The first orientation in the series
    /// defines the axis used by [`ImageSortMode::Position`].
    pub orientation: Option<[f64; 6]>,
    /// Time of day from a DICOM TM value.
    pub acquisition_time: Option<Time>,
    /// File name only.
    pub file_name: Option<String>,
}

/// Parse a DICOM TM value into seconds from midnight.
///
/// Accepts `HH`, `HHMM`, and `HHMMSS` with an optional fractional second of
/// at most six digits. A clock that is not a real time of day returns `None`.
#[must_use]
pub fn parse_dicom_time_of_day(text: &str) -> Option<Time> {
    let text = text.trim();
    let (digits, fraction) = text.split_once('.').unwrap_or((text, ""));
    if digits.is_empty()
        || digits.len() > 6
        || !digits.len().is_multiple_of(2)
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        || fraction.len() > 6
    {
        return None;
    }
    let hour: u32 = digits.get(..2)?.parse().ok()?;
    let minute = match digits.get(2..4) {
        Some(value) => value.parse().ok()?,
        None => 0,
    };
    let second = match digits.get(4..6) {
        Some(value) => value.parse().ok()?,
        None => 0,
    };
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let micros = if fraction.is_empty() {
        0_u32
    } else {
        let mut padded = fraction.to_owned();
        padded.extend(std::iter::repeat_n('0', 6 - fraction.len()));
        padded.parse().ok()?
    };
    let seconds = f64::from(hour) * 3_600.0
        + f64::from(minute) * 60.0
        + f64::from(second)
        + f64::from(micros) / 1_000_000.0;
    let time = Time::from_base(seconds);
    time.as_base().is_finite().then_some(time)
}

/// Stable permutation that places `records` into `mode` order.
///
/// Equal keys keep their input order. A missing key sorts after a present one.
#[must_use]
pub fn image_sort_permutation(records: &[ImageSortRecord], mode: ImageSortMode) -> Vec<usize> {
    let normal = records
        .iter()
        .find_map(|record| record.orientation)
        .and_then(super::slice_normal_from_iop);
    let mut order: Vec<usize> = (0..records.len()).collect();
    order.sort_by(|&left, &right| {
        compare_records(&records[left], &records[right], mode, normal).then(left.cmp(&right))
    });
    order
}

fn compare_records(
    left: &ImageSortRecord,
    right: &ImageSortRecord,
    mode: ImageSortMode,
    normal: Option<[f64; 3]>,
) -> Ordering {
    match mode {
        ImageSortMode::InstanceNumber => optional_ord(left.instance_number, right.instance_number),
        ImageSortMode::Position => {
            optional_length(projected(left, normal), projected(right, normal))
        }
        ImageSortMode::AcquisitionTime => {
            optional_time(left.acquisition_time, right.acquisition_time)
        }
        ImageSortMode::FileName => {
            optional_ord(left.file_name.as_deref(), right.file_name.as_deref())
        }
    }
}

fn projected(record: &ImageSortRecord, normal: Option<[f64; 3]>) -> Option<Length> {
    let position = record.position?;
    let millimetres = position.map(|length| length.in_unit::<Millimeter>());
    let scalar = match normal {
        Some(axis) => {
            millimetres[0] * axis[0] + millimetres[1] * axis[1] + millimetres[2] * axis[2]
        }
        None => millimetres[2],
    };
    scalar
        .is_finite()
        .then_some(Length::from_unit::<Millimeter>(scalar))
}

fn optional_ord<T: Ord>(left: Option<T>, right: Option<T>) -> Ordering {
    match (left, right) {
        (Some(left), Some(right)) => left.cmp(&right),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn optional_length(left: Option<Length>, right: Option<Length>) -> Ordering {
    match (left, right) {
        (Some(left), Some(right)) => left.as_base().total_cmp(right.as_base()),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn optional_time(left: Option<Time>, right: Option<Time>) -> Ordering {
    match (left, right) {
        (Some(left), Some(right)) => left.as_base().total_cmp(right.as_base()),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::{image_sort_permutation, parse_dicom_time_of_day, ImageSortMode, ImageSortRecord};
    use aequitas::systems::si::{quantities::Length, units::Millimeter};

    fn record(
        instance: Option<i32>,
        z: Option<f64>,
        time: Option<&str>,
        name: Option<&str>,
    ) -> ImageSortRecord {
        ImageSortRecord {
            instance_number: instance,
            position: z.map(|value| {
                [
                    Length::from_unit::<Millimeter>(0.0),
                    Length::from_unit::<Millimeter>(0.0),
                    Length::from_unit::<Millimeter>(value),
                ]
            }),
            orientation: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            acquisition_time: time.and_then(parse_dicom_time_of_day),
            file_name: name.map(str::to_owned),
        }
    }

    #[test]
    fn each_mode_orders_present_keys_and_puts_a_missing_key_last() {
        let records = [
            record(Some(3), Some(20.0), Some("020000"), Some("c.dcm")),
            record(None, None, None, None),
            record(Some(1), Some(0.0), Some("010203.5"), Some("a.dcm")),
        ];
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::InstanceNumber),
            [2, 0, 1]
        );
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::Position),
            [2, 0, 1]
        );
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::AcquisitionTime),
            [2, 0, 1]
        );
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::FileName),
            [2, 0, 1]
        );
    }

    #[test]
    fn equal_keys_keep_input_order_and_a_bad_clock_is_absent() {
        let records = [
            record(Some(4), Some(0.0), Some("120000"), Some("b.dcm")),
            record(Some(4), Some(0.0), Some("120000"), Some("b.dcm")),
        ];
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::InstanceNumber),
            [0, 1]
        );
        assert_eq!(parse_dicom_time_of_day("246000"), None);
        assert_eq!(
            parse_dicom_time_of_day("12"),
            Some(super::Time::from_base(12.0 * 3_600.0))
        );
    }
}
