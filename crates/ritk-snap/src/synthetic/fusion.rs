//! Distinct, deliberately asymmetric series for the executable fusion check.

use super::{fixtures, Path, Result};
use fixtures::{write_oriented_study_with_windows, PositionedSlices};

pub(crate) const PRIMARY: &str = "2.25.181501";
pub(crate) const SECONDARY: &str = "2.25.181502";

pub(crate) fn write(root: &Path) -> Result<()> {
    const FRAME: Option<&str> = Some("2.25.181590");
    // Axis 0 advances left, rows superior and columns posterior. The secondary
    // starts one slice later and two columns earlier. The middle primary plane
    // intersects only the first secondary plane and only at columns 0 and 1.
    for (series, first, posterior, frame) in [
        (PRIMARY, 10, 20, FRAME),
        (SECONDARY, 12, 19, FRAME),
        ("2.25.181503", 11, 19, FRAME), // Half a slice out of plane.
        ("2.25.181504", 12, 19, Some("2.25.181591")),
        ("2.25.181505", 12, 25, FRAME), // Disjoint fields of view.
        ("2.25.181506", 12, 19, None),  // Missing frame identity.
    ] {
        let (samples, centers): ([u8; 24], _) = if series == PRIMARY {
            (
                std::array::from_fn(|i| u8::try_from(5 + 3 * i).expect("primary sample fits")),
                [108.; 3],
            )
        } else {
            (
                std::array::from_fn(|i| {
                    u8::try_from((53 + 17 * i) % 113 + 2).expect("secondary sample fits")
                }),
                [107., 106., 105.],
            )
        };
        write_oriented_study_with_windows(
            &root.join(series),
            "CT",
            series,
            &samples,
            (Some([1.5, 0.5]), true),
            PositionedSlices {
                origins: [first, first + 2, first + 4].map(|x| [x, posterior, 30]),
                orientation: "0\\1\\0\\0\\0\\1",
                frame,
            },
            centers.map(|center| Some((center, 256.))),
        )?;
    }
    Ok(())
}
