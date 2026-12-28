//! Preserve the shortest round-trip decimals written by serde_json without
//! changing the workspace's f32 parser through Cargo feature unification.
use ritk_spatial::Direction;
use serde::{de::Error, Deserialize, Deserializer};
use serde_json::value::RawValue;

struct Scalar(f64);

impl<'de> Deserialize<'de> for Scalar {
    fn deserialize<De: Deserializer<'de>>(de: De) -> Result<Self, De::Error> {
        // RawValue validates JSON syntax. Parse the original decimal exactly
        // once, rejecting non-numbers and overflowing exponents.
        let token = Box::<RawValue>::deserialize(de)?;
        let value = token.get().parse::<f64>().map_err(De::Error::custom)?;
        if !value.is_finite() {
            return Err(De::Error::custom("nonfinite geometry"));
        }
        Ok(Self(value))
    }
}

pub(crate) fn vector<'de, De: Deserializer<'de>>(de: De) -> Result<Vec<f64>, De::Error> {
    Ok(Vec::<Scalar>::deserialize(de)?
        .into_iter()
        .map(|v| v.0)
        .collect())
}

pub(crate) fn direction<'de, De: Deserializer<'de>, const D: usize>(
    de: De,
) -> Result<Direction<D>, De::Error> {
    #[derive(Deserialize)]
    struct Row(#[serde(deserialize_with = "vector")] Vec<f64>);

    let rows = Vec::<Row>::deserialize(de)?;
    if rows.len() != D || rows.iter().any(|row| row.0.len() != D) {
        return Err(De::Error::custom("direction rank mismatch"));
    }
    Ok(Direction::from_rows(std::array::from_fn(|i| {
        std::array::from_fn(|j| rows[i].0[j])
    })))
}
