//! Exact display fractions. All quarter-weighted sums of bytes are binary
//! rationals with numerator at most 1020, hence exact even in binary32.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Opacity {
    Primary,
    Quarter,
    #[default]
    Half,
    ThreeQuarters,
    Secondary,
}

impl Opacity {
    pub(super) const fn next(self) -> Self {
        match self {
            Self::Primary => Self::Quarter,
            Self::Quarter => Self::Half,
            Self::Half => Self::ThreeQuarters,
            Self::ThreeQuarters => Self::Secondary,
            Self::Secondary => Self::Primary,
        }
    }

    pub(super) const fn alpha(self) -> f32 {
        match self {
            Self::Primary => 0.,
            Self::Quarter => 0.25,
            Self::Half => 0.5,
            Self::ThreeQuarters => 0.75,
            Self::Secondary => 1.,
        }
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Primary => "Fusion 0%",
            Self::Quarter => "Fusion 25%",
            Self::Half => "Fusion 50%",
            Self::ThreeQuarters => "Fusion 75%",
            Self::Secondary => "Fusion 100%",
        }
    }
}
