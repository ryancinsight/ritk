//! A header with every NIfTI-1 / NIfTI-2 field set, written byte by byte at
//! the offsets of `nifti1.h` and `nifti2.h` — independently of the crate's
//! layout table, so an offset or width error there fails the round trips.

/// The header to write.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fixture {
    /// `1` or `2`.
    pub(crate) version: u8,
    pub(crate) big_endian: bool,
    /// `dim[0..=7]`; past the rank the fixture writes what is given.
    pub(crate) dim: [i64; 8],
    /// `(datatype, bitpix)`.
    pub(crate) datatype: (i16, i16),
    pub(crate) scl: (f64, f64),
    pub(crate) extensions: bool,
}

impl Fixture {
    /// A float32 rank-3 2×3×4 grid with every descriptive field set.
    pub(crate) const fn new(version: u8) -> Self {
        Self {
            version,
            big_endian: false,
            dim: [3, 2, 3, 4, 1, 1, 1, 1],
            datatype: (16, 32),
            scl: (1.0, 0.0),
            extensions: true,
        }
    }
}

/// The extensions the fixture writes: AFNI, comment and an unregistered code,
/// each a whole 16-byte block as `nifti1.h` requires.
pub(crate) fn fixture_extensions() -> [(i32, Vec<u8>); 3] {
    let mut afni = b"<?xml version='1.0' ?><AFNI/>".to_vec();
    afni.resize(40, 0);
    [
        (4, afni),
        (6, b"comment\0".to_vec()),
        (9999, (0_u8..40).collect()),
    ]
}

/// Descriptive text with bytes after its terminator, which must survive.
pub(crate) const DESCRIP: &[u8] = b"every field: ritk nifti round trip\0trailing";

struct Writer {
    bytes: Vec<u8>,
    big_endian: bool,
}

macro_rules! put {
    ($($name:ident: $ty:ty),+) => {
        $(fn $name(&mut self, offset: usize, value: $ty) {
            let raw = if self.big_endian { value.to_be_bytes() } else { value.to_le_bytes() };
            self.bytes[offset..offset + raw.len()].copy_from_slice(&raw);
        })+
    };
}

impl Writer {
    put!(short: i16, int: i32, long: i64, float: f32, double: f64);

    fn raw(&mut self, offset: usize, value: &[u8]) {
        self.bytes[offset..offset + value.len()].copy_from_slice(value);
    }

    /// A real field: `float` in NIfTI-1, `double` in NIfTI-2.
    fn real(&mut self, two: bool, offset: usize, value: f64) {
        if two {
            self.double(offset, value);
        } else {
            self.float(offset, value as f32);
        }
    }
}

/// Bytes from offset zero to `vox_offset`.
pub(crate) fn header_bytes(fixture: &Fixture) -> Vec<u8> {
    let two = fixture.version == 2;
    let header_len = if two { 540 } else { 348 };
    let region: usize = if fixture.extensions {
        fixture_extensions()
            .iter()
            .map(|(_, data)| (data.len() + 8).next_multiple_of(16))
            .sum()
    } else {
        0
    };
    let vox_offset = header_len + 4 + region;
    let mut w = Writer {
        bytes: vec![0; vox_offset],
        big_endian: fixture.big_endian,
    };
    // Grid: sform diag(-2, -3, 4) at (10, 20, -30); the matching qform is a
    // 180° turn about z (quatern_d = 1) with pixdim (2, 3, 4) and qfac 1.
    let pixdim = [1.0, 2.0, 3.0, 4.0, 2.5, 0.5, 0.25, 0.125];
    let quatern = [0.0, 0.0, 1.0, 10.0, 20.0, -30.0];
    let srows = [
        [-2.0, 0.0, 0.0, 10.0],
        [0.0, -3.0, 0.0, 20.0],
        [0.0, 0.0, 4.0, -30.0],
    ];
    if two {
        w.int(0, 540);
        w.raw(4, b"n+2\0\r\n\x1a\n");
        w.short(12, fixture.datatype.0);
        w.short(14, fixture.datatype.1);
        for (index, &value) in fixture.dim.iter().enumerate() {
            w.long(16 + index * 8, value);
        }
        w.long(168, vox_offset as i64);
        w.long(224, 1);
        w.long(232, 2);
        w.int(344, 1);
        w.int(348, 2);
        w.int(496, 3);
        w.int(500, 10);
        w.int(504, 3);
        w.raw(525, b"unused-string!!");
    } else {
        w.int(0, 348);
        w.raw(4, b"dtypefield");
        w.raw(14, b"database-name-0123");
        w.int(32, 16_384);
        w.short(36, 7);
        w.raw(38, b"r");
        for (index, &value) in fixture.dim.iter().enumerate() {
            w.short(40 + index * 2, value as i16);
        }
        w.short(68, 3);
        w.short(70, fixture.datatype.0);
        w.short(72, fixture.datatype.1);
        w.short(74, 1);
        w.float(108, vox_offset as f32);
        w.short(120, 2);
        w.raw(122, &[3, 10]);
        w.int(140, 4095);
        w.int(144, -7);
        w.short(252, 1);
        w.short(254, 2);
        w.raw(344, b"n+1\0");
    }
    let (intent_p, pix, scl, cal, timing, descrip, aux, quat, srow, name, info) = if two {
        (80, 104, 176, 192, 208, 240, 320, 352, 400, 508, 524)
    } else {
        (56, 76, 112, 124, 132, 148, 228, 256, 280, 328, 39)
    };
    let width = if two { 8 } else { 4 };
    for (index, value) in [12.5, -3.25, 0.125].into_iter().enumerate() {
        w.real(two, intent_p + index * width, value);
    }
    for (index, value) in pixdim.into_iter().enumerate() {
        w.real(two, pix + index * width, value);
    }
    w.real(two, scl, fixture.scl.0);
    w.real(two, scl + width, fixture.scl.1);
    w.real(two, cal, 900.0);
    w.real(two, cal + width, -100.0);
    w.real(two, timing, 0.0625);
    w.real(two, timing + width, 1.5);
    w.raw(descrip, DESCRIP);
    w.raw(aux, b"lut.txt");
    for (index, value) in quatern.into_iter().enumerate() {
        w.real(two, quat + index * width, value);
    }
    for (index, value) in srows.into_iter().flatten().enumerate() {
        w.real(two, srow + index * width, value);
    }
    w.raw(name, b"t-stat");
    w.raw(info, &[0x39]);

    if fixture.extensions {
        w.raw(header_len, &[1, 0, 0, 0]);
        let mut offset = header_len + 4;
        for (code, data) in fixture_extensions() {
            let esize = (data.len() + 8).next_multiple_of(16);
            w.int(offset, esize as i32);
            w.int(offset + 4, code);
            w.raw(offset + 8, &data);
            offset += esize;
        }
    }
    w.bytes
}

/// `header_bytes` followed by `count` float32 samples `0, 1, 2, ...` in the
/// fixture's byte order.
pub(crate) fn float_document(fixture: &Fixture, count: usize) -> Vec<u8> {
    let mut bytes = header_bytes(fixture);
    for value in 0..count {
        let value = value as f32;
        bytes.extend_from_slice(&if fixture.big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        });
    }
    bytes
}
