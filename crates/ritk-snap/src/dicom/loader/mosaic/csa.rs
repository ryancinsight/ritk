//! Bounded Siemens CSA2 image header reader. Only the tile count and
//! normal are retained. CSA1 has different item sizing and is not guessed.

fn word(bytes: &[u8]) -> Option<usize> {
    usize::try_from(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?)).ok()
}

pub(super) fn geometry(mut bytes: &[u8]) -> Option<(usize, [f64; 3])> {
    if bytes.get(..8)? != b"SV10\x04\x03\x02\x01" || word(bytes.get(12..)?)? != 77 {
        return None;
    }
    let fields = word(bytes.get(8..)?)?;
    if !(2..=128).contains(&fields) {
        return None;
    }
    bytes = bytes.get(16..)?;
    let mut count = None;
    let mut normal = None;
    for _ in 0..fields {
        let (header, rest) = bytes.split_at_checked(84)?;
        let name = header[..64].split(|b| *b == 0).next()?;
        let items = word(&header[76..])?;
        if items > 4096 {
            return None;
        }
        bytes = rest;
        let mut values = [None; 3];
        for index in 0..items {
            let (item, rest) = bytes.split_at_checked(16)?;
            let length = word(&item[4..])?;
            let size = length.checked_next_multiple_of(4)?;
            let (value, rest) = rest.split_at_checked(size)?;
            bytes = rest;
            if length > 0 && matches!(name, b"SliceNormalVector" | b"NumberOfImagesInMosaic") {
                let text = std::str::from_utf8(&value[..length])
                    .ok()?
                    .trim_matches([' ', '\0']);
                if !text.is_empty() {
                    *values.get_mut(index)? = Some(text);
                }
            }
        }
        match name {
            b"NumberOfImagesInMosaic" => {
                if count.is_some() || values[1..] != [None, None] {
                    return None;
                }
                count = Some(values[0]?.parse().ok()?);
            }
            b"SliceNormalVector" => {
                if normal.is_some() {
                    return None;
                }
                normal = Some([
                    values[0]?.parse().ok()?,
                    values[1]?.parse().ok()?,
                    values[2]?.parse().ok()?,
                ]);
            }
            _ => {}
        }
    }
    Some((count?, normal?))
}
