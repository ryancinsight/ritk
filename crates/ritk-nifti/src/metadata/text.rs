//! Fixed-width NIfTI character fields (`descrip`, `aux_file`, `intent_name`).

use std::borrow::Cow;
use std::fmt;
use thiserror::Error;

/// A fixed-width NIfTI `char` array, kept byte for byte.
///
/// `nifti1.h` and `nifti2.h` declare `descrip[80]`, `aux_file[24]` and
/// `intent_name[16]` as raw byte arrays whose text ends at the first NUL. The
/// bytes after that NUL carry no meaning but are kept, so a header read and
/// written back is bit-identical, as NiBabel's structured header array is.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NiftiText<const N: usize>([u8; N]);

/// A string that does not fit a fixed-width NIfTI character field.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum NiftiTextError {
    /// The UTF-8 text is longer than the field.
    #[error("text of {length} bytes does not fit a {capacity}-byte NIfTI field")]
    TooLong {
        /// The text length in bytes.
        length: usize,
        /// The field width in bytes.
        capacity: usize,
    },
    /// The text holds a NUL byte, which would end it early.
    #[error("NIfTI text must not contain a NUL byte")]
    InteriorNul,
}

impl<const N: usize> NiftiText<N> {
    /// Wraps the raw field bytes exactly as stored.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    /// Stores `text` NUL-padded, as `nifti1_io.c` and NiBabel write it.
    ///
    /// # Errors
    ///
    /// When `text` holds a NUL or is longer than `N` bytes. A string of exactly
    /// `N` bytes is accepted, since the standard does not require a terminator.
    pub fn new(text: &str) -> Result<Self, NiftiTextError> {
        let bytes = text.as_bytes();
        if bytes.contains(&0) {
            return Err(NiftiTextError::InteriorNul);
        }
        if bytes.len() > N {
            return Err(NiftiTextError::TooLong {
                length: bytes.len(),
                capacity: N,
            });
        }
        let mut field = [0_u8; N];
        field[..bytes.len()].copy_from_slice(bytes);
        Ok(Self(field))
    }

    /// The raw field bytes, including anything after the terminator.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; N] {
        &self.0
    }

    /// The text before the first NUL, decoded as UTF-8 with replacement.
    #[must_use]
    pub fn text(&self) -> Cow<'_, str> {
        let end = self.0.iter().position(|&byte| byte == 0).unwrap_or(N);
        String::from_utf8_lossy(&self.0[..end])
    }

    /// True when the field holds no text.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.first().is_none_or(|&byte| byte == 0)
    }
}

impl<const N: usize> Default for NiftiText<N> {
    fn default() -> Self {
        Self([0; N])
    }
}

impl<const N: usize> fmt::Display for NiftiText<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text())
    }
}

impl<const N: usize> TryFrom<&str> for NiftiText<N> {
    type Error = NiftiTextError;

    fn try_from(text: &str) -> Result<Self, Self::Error> {
        Self::new(text)
    }
}
