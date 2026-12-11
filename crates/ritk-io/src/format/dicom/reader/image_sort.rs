//! Order acquired images by instance number, position, time, or file name.
//!
//! The comparator is the library contract. A viewer applies the returned
//! permutation to source instances; it does not invent a second ordering.

use aequitas::systems::si::{
    quantities::{Length, Time},
    units::Millimeter,
};
use horae::time::Instant;
use std::cmp::Ordering;

use super::super::tag_parse::parse_tm;

/// How a caller asks to order the images of one series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageSortMode {
    /// Instance Number (0020,0013). A missing number sorts after a present one.
    InstanceNumber,
    /// Projection of Image Position (Patient) onto the series slice normal.
    #[default]
    Position,
    /// Content Time (0008,0033), or Acquisition Time (0008,0032) when content
    /// time is absent or unusable. Orders local clock labels, not dates.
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
    pub acquisition_time: Option<DicomClockTime>,
    /// File name only.
    pub file_name: Option<String>,
}

/// A local DICOM clock point, backed by a finite Horae instant.
///
/// The minute label distinguishes a leap second from the following minute.
/// The nominal instant alone cannot distinguish those labels without a date
/// and timezone. Ordering is by local clock label, not absolute chronology.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DicomClockTime {
    minute_of_day: u32,
    instant: Instant,
}

impl DicomClockTime {
    /// Nominal seconds from midnight, represented as a typed instant.
    ///
    /// For a leap second this can overlap the following minute's nominal
    /// instant. Compare the clock points themselves for browse ordering.
    #[must_use]
    pub const fn nominal_instant(self) -> Instant {
        self.instant
    }
}

/// Parse a DICOM TM clock for browsing, without allocating.
///
/// Supports reduced precision, fractional seconds, legacy colon-separated
/// clocks and recoverable spelling defects. Unusable values have no sort key;
/// the acquired image and its original metadata remain available.
#[must_use]
pub fn parse_dicom_time_of_day(text: &str) -> Option<DicomClockTime> {
    let clock = parse_tm(text)?;
    let minute_of_day = clock.hour * 60 + clock.minute.unwrap_or(0);
    let seconds = i64::from(minute_of_day) * 60 + i64::from(clock.second.unwrap_or(0));
    let micros = seconds * 1_000_000 + clock.micros;
    let nominal = micros as f64 / 1_000_000.0 + clock.submicroseconds;
    let instant = Instant::new(Time::from_base(nominal)).ok()?;
    Some(DicomClockTime {
        minute_of_day,
        instant,
    })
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

fn optional_time(left: Option<DicomClockTime>, right: Option<DicomClockTime>) -> Ordering {
    match (left, right) {
        (Some(left), Some(right)) => left
            .partial_cmp(&right)
            .expect("finite DICOM clock points have a defined order"),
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
            parse_dicom_time_of_day("12").map(|clock| clock.nominal_instant().into_time()),
            Some(super::Time::from_base(12.0 * 3_600.0))
        );
    }

    #[test]
    fn recoverable_clocks_keep_their_nominal_time_and_precision() {
        for (raw, expected) in [
            ("0000", 0.0_f64),
            ("12", 43_200.0),
            ("1234", 45_240.0),
            ("070907.0705 ", 25_747.070_5),
            (" 10:20:30.5 ", 37_230.5),
            ("1:2:3.5", 3_723.5),
            ("102030.", 37_230.0),
            ("102030.1234560", 37_230.123_456),
            ("12.5", 43_200.5),
            ("1234.5", 45_240.5),
            ("235959.999999", 86_399.999_999),
            ("235960.5", 86_400.5),
        ] {
            let clock = parse_dicom_time_of_day(raw).expect("admitted clock");
            assert_eq!(
                clock.nominal_instant().into_time().as_base().to_bits(),
                expected.to_bits(),
                "{raw}"
            );
        }
        for raw in [
            "",
            "24",
            "1260",
            "125961",
            "12:3456",
            "12::34",
            "12.3.4",
            "12\\34",
            "1020x0",
            "1é0",
        ] {
            assert_eq!(parse_dicom_time_of_day(raw), None, "{raw}");
        }
    }

    #[test]
    fn excess_fractional_precision_is_browsable_without_rewriting_it() {
        let values = ["000000.1234567", "000000.1234568", "000000.123456"];
        let records = values.map(|value| record(None, None, Some(value), None));
        assert!(records.iter().all(|record| record.acquisition_time.is_some()));
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::AcquisitionTime),
            [2, 0, 1]
        );
    }

    #[test]
    fn leap_second_labels_and_equal_clock_keys_sort_stably() {
        let inputs = [
            Some("130000"),
            Some("125960.999999"),
            Some("12:59:59.999999"),
            None,
            Some("125960"),
            Some("13:00:00.000000"),
            Some("0000"),
            Some("invalid"),
        ];
        let records = inputs.map(|time| record(None, None, time, None));
        assert_eq!(
            image_sort_permutation(&records, ImageSortMode::AcquisitionTime),
            [6, 2, 4, 1, 0, 5, 3, 7]
        );
    }
}
