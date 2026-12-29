use super::*;
use iris::color::{ColorMap, Normalized};

fn rgb8(map: NamedColorMap, value: f32) -> [u8; 3] {
    let value = Normalized::new(value).expect("test value is normalized");
    let [red, green, blue, _] = map.sample(value).to_rgba8();
    [red, green, blue]
}

#[test]
fn iris_boundary_vectors_preserve_snap_display_contract() {
    assert_eq!(rgb8(NamedColorMap::Grayscale, 0.0), [0, 0, 0]);
    assert_eq!(rgb8(NamedColorMap::Grayscale, 1.0), [255; 3]);
    assert_eq!(rgb8(NamedColorMap::Inverted, 0.0), [255; 3]);
    assert_eq!(rgb8(NamedColorMap::Inverted, 1.0), [0; 3]);
    assert_eq!(rgb8(NamedColorMap::Hot, 0.0), [0; 3]);
    assert_eq!(rgb8(NamedColorMap::Hot, 1.0), [255; 3]);
    assert_eq!(rgb8(NamedColorMap::Cool, 0.0), [0, 255, 255]);
    assert_eq!(rgb8(NamedColorMap::Cool, 1.0), [255, 0, 255]);
    assert_eq!(rgb8(NamedColorMap::Jet, 0.0), [0, 0, 128]);
    assert_eq!(rgb8(NamedColorMap::Plasma, 1.0), [240, 249, 33]);
}

#[test]
fn the_palette_holds_the_color_of_every_byte() {
    for map in NamedColorMap::ALL.iter().copied() {
        for (byte, color) in (0_u8..=255).zip(palette(map)) {
            assert_eq!(color, map.sample(Normalized::from_u8(byte)).to_rgba8());
        }
    }
}

#[test]
fn iris_grayscale_remains_channel_equal_and_monotone() {
    let mut previous = 0;
    for step in 0_u16..=255 {
        let value = f32::from(step) / 255.0;
        let [red, green, blue] = rgb8(NamedColorMap::Grayscale, value);
        assert_eq!([red, green, blue], [red; 3]);
        assert!(red >= previous, "grayscale decreased at {value}");
        previous = red;
    }
}

#[test]
fn iris_runtime_selection_is_complete_and_labeled() {
    // Iris owns the color-map catalog (IRIS-004 added Inferno/Magma/Turbo).
    assert_eq!(NamedColorMap::ALL.len(), 14);
    for (index, map) in NamedColorMap::ALL.iter().copied().enumerate() {
        assert!(!map.label().is_empty());
        assert!(
            NamedColorMap::ALL[index + 1..]
                .iter()
                .all(|candidate| *candidate != map),
            "duplicate map at index {index}"
        );
    }
}

#[test]
fn iris_rejects_invalid_normalized_input_before_rendering() {
    assert!(Normalized::new(-0.01).is_err());
    assert!(Normalized::new(1.01).is_err());
    assert!(Normalized::new(f32::NAN).is_err());
}

// Oracle: Matplotlib 3.11.2 binary64 reference LUT, rounded to f32 at j/32,
// interpolated independently on the Iris 0.2 continuous grid. AsterSlice
// first quantizes the DICOM window to u8, then samples at byte / 255.
#[test]
fn scientific_palette_windowed_pixels_match_independent_reference() {
    let cases = [
        (
            NamedColorMap::Plasma,
            [
                [13, 8, 135],
                [127, 3, 168],
                [204, 72, 119],
                [248, 150, 63],
                [240, 249, 33],
            ],
        ),
        (
            NamedColorMap::Viridis,
            [
                [68, 1, 84],
                [58, 82, 139],
                [32, 145, 140],
                [96, 202, 97],
                [253, 231, 37],
            ],
        ),
        (
            NamedColorMap::Inferno,
            [
                [0, 0, 4],
                [87, 16, 110],
                [188, 55, 84],
                [250, 144, 9],
                [252, 255, 164],
            ],
        ),
        (
            NamedColorMap::Magma,
            [
                [0, 0, 4],
                [81, 18, 124],
                [183, 55, 121],
                [252, 138, 98],
                [252, 253, 191],
            ],
        ),
        (
            NamedColorMap::Turbo,
            [
                [48, 18, 59],
                [40, 188, 235],
                [165, 252, 59],
                [250, 123, 32],
                [122, 4, 3],
            ],
        ),
    ];
    let window = WindowLevel::new(127.5, 255.0);
    for (map, colors) in cases {
        for (value, [red, green, blue]) in
            [0.0_f32, 64.0, 128.0, 192.0, 255.0].into_iter().zip(colors)
        {
            let expected = [red, green, blue, 255];
            for invert in [false, true] {
                let presentation = GrayscalePresentation {
                    voi_function: VoiLutFunction::LinearExact,
                    invert,
                };
                let input = if invert { 255.0 - value } else { value };
                assert_eq!(
                    map_scalar_value(input, presentation, window, map),
                    expected,
                    "{map:?}, byte {value}, invert {invert}"
                );
            }
        }
    }
}
