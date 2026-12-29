//! Classify local OCR lines without retaining or reporting their contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Identifier,
    Name,
    Clinical,
    Unknown,
}

fn date(text: &str) -> bool {
    text.split(|c: char| c.is_ascii_alphabetic()).any(|part| {
        let groups = part
            .split(|c: char| !c.is_ascii_digit())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>();
        groups.windows(3).any(|g| {
            let [a, b, c] = [g[0].len(), g[1].len(), g[2].len()];
            // Day/month order is intentionally ambiguous. Accept a two- or
            // four-digit year, including OCR substitutions for the separators.
            (a <= 2 && b <= 2 && matches!(c, 2 | 4)) || (a == 4 && b <= 2 && c <= 2)
        })
    })
}

fn protected(word: &str) -> bool {
    matches!(
        word,
        "LEFT"
            | "RIGHT"
            | "RT"
            | "LT"
            | "SUPINE"
            | "ERECT"
            | "PORTABLE"
            | "AP"
            | "PA"
            | "SEMI"
            | "UPRIGHT"
            | "PRONE"
            | "LATERAL"
            | "FRONTAL"
            | "ISOLATION"
            | "DECUBITUS"
            | "AXIAL"
            | "COR"
            | "SAG"
            | "LONG"
            | "TRANS"
            | "TRV"
            | "ABDOMEN"
            | "RENAL"
            | "KIDNEY"
            | "LIVER"
            | "SPLEEN"
            | "PANCREAS"
            | "AORTA"
            | "BLADDER"
            | "THYROID"
            | "BREAST"
            | "RCC"
            | "LCC"
            | "LMLO"
            | "RMLO"
            | "ROTATION"
            | "VIEWS"
            | "GAIN"
            | "DEPTH"
            | "FREQ"
            | "CM"
            | "MM"
            | "MHZ"
            | "KHZ"
            | "HZ"
            | "MS"
            | "ML"
            | "MAS"
            | "KV"
            | "KVP"
            | "DEG"
            | "FPS"
    )
}

pub(super) fn field(line: &str) -> Kind {
    let text = line.to_ascii_uppercase();
    let words = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    if words.iter().any(|word| {
        matches!(
            *word,
            "DOB"
                | "D0B"
                | "PATIENT"
                | "NAME"
                | "MRN"
                | "ACCESSION"
                | "BIRTH"
                | "BIRTHDATE"
                | "PATID"
                | "SSN"
                | "PATIENTID"
                | "PATIENTNAME"
        )
    }) || text.contains('@')
        || date(&text)
    {
        return Kind::Identifier;
    }
    if words.iter().any(|s| protected(s)) {
        return Kind::Clinical;
    }
    if words
        .iter()
        .any(|s| s.bytes().filter(u8::is_ascii_digit).count() >= 6)
        || (words
            .iter()
            .any(|s| matches!(*s, "ID" | "ACC" | "PAT" | "PID" | "MR"))
            && words.len() > 1)
    {
        return Kind::Identifier;
    }
    if words.len() >= 2
        && words
            .iter()
            .filter(|w| w.len() >= 2 && w.bytes().all(|c| c.is_ascii_alphabetic()))
            .count()
            >= 2
    {
        return Kind::Name;
    }
    Kind::Unknown
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measurements_are_distinct_from_dates_and_ids() {
        let _trace = crate::tests::trace();
        let cases = tracing::info_span!("arrange").in_scope(|| {
            [
                ("1 L 11.75 cm", Kind::Clinical),
                ("2 Rt Renal W 4.83 cm", Kind::Clinical),
                ("MRN 1556147", Kind::Identifier),
                ("EXAMPLE TEST [F] 10.11.2023", Kind::Identifier),
                ("2024-12-31", Kind::Identifier),
                ("DOB 4/2/86", Kind::Identifier),
                ("L SUPINE", Kind::Clinical),
                ("EXAMPLE TEST", Kind::Name),
                ("L", Kind::Unknown),
                ("MRN: 1  LEFT", Kind::Identifier),
            ]
        });
        let got = tracing::info_span!("act").in_scope(|| cases.map(|(v, _)| field(v)));
        tracing::info_span!("assert").in_scope(|| assert_eq!(got, cases.map(|(_, k)| k)));
    }
}
