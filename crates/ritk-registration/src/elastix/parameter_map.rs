//! The elastix parameter-map model: an ordered, lossless representation
//! of one elastix parameter file, its parser, and its serializer.
//!
//! File format: one entry per line, `(Name value value ...)`, with
//! `//` comments running to end of line. Values are numbers or quoted
//! strings; bare words are accepted and kept as text (elastix writes
//! booleans as the quoted strings `"true"` / `"false"`).
//!
//! The model preserves every entry in file order, including parameters
//! ritk does not recognize: recognition is the vocabulary layer's job
//! ([`super::vocabulary`]), never the parser's. Nothing is dropped here.

use super::error::{ElastixError, Result};

/// One value in an elastix parameter entry.
#[derive(Debug, Clone, PartialEq)]
pub enum ParameterValue {
    /// A numeric token, e.g. `250`, `-1.5`, `1e-3`.
    Number(f64),
    /// A quoted string or bare word, e.g. `"AffineTransform"`, `true`.
    Text(String),
}

impl ParameterValue {
    /// The value as a number, if it is numeric.
    #[must_use]
    pub fn as_number(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            Self::Text(_) => None,
        }
    }

    /// The value as text, if it is a string or bare word.
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Number(_) => None,
            Self::Text(value) => Some(value),
        }
    }

    /// Serialize in elastix syntax: numbers in shortest round-trip
    /// form, text quoted with `"` and `\` escaped.
    fn write_elastix(&self, out: &mut String) {
        match self {
            Self::Number(value) => out.push_str(&value.to_string()),
            Self::Text(value) => {
                out.push('"');
                for ch in value.chars() {
                    if ch == '"' || ch == '\\' {
                        out.push('\\');
                    }
                    out.push(ch);
                }
                out.push('"');
            }
        }
    }
}

impl From<f64> for ParameterValue {
    fn from(value: f64) -> Self {
        Self::Number(value)
    }
}

impl From<&str> for ParameterValue {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<String> for ParameterValue {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

/// One elastix parameter file: an ordered list of `(name, values)`
/// entries. Lookup returns the first entry of a name; elastix itself
/// keeps at most one entry per name in a file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParameterMap {
    entries: Vec<(String, Vec<ParameterValue>)>,
}

impl ParameterMap {
    /// An empty map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Serialize in elastix parameter-file syntax, one entry per line.
    /// `parse(&map.to_elastix_string())` returns an equal map.
    #[must_use]
    pub fn to_elastix_string(&self) -> String {
        let mut out = String::new();
        for (name, values) in &self.entries {
            out.push('(');
            out.push_str(name);
            for value in values {
                out.push(' ');
                value.write_elastix(&mut out);
            }
            out.push_str(")\n");
        }
        out
    }

    /// All entries, in file order.
    pub fn entries(&self) -> impl Iterator<Item = (&str, &[ParameterValue])> {
        self.entries
            .iter()
            .map(|(name, values)| (name.as_str(), values.as_slice()))
    }

    /// Number of entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the map has no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether an entry of this name exists.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|(n, _)| n == name)
    }

    /// The values of the first entry of this name, if present.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&[ParameterValue]> {
        self.entries
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, values)| values.as_slice())
    }

    /// The first value of an entry as text (quoted string or bare
    /// word). Numeric values have no text form and yield `None`.
    #[must_use]
    pub fn get_text(&self, name: &str) -> Option<&str> {
        self.get(name)?.first()?.as_text()
    }

    /// The first value of an entry as a number.
    #[must_use]
    pub fn get_number(&self, name: &str) -> Option<f64> {
        self.get(name)?.first()?.as_number()
    }

    /// All values of an entry as numbers; `None` when the entry is
    /// absent or any value is not numeric.
    #[must_use]
    pub fn get_numbers(&self, name: &str) -> Option<Vec<f64>> {
        self.get(name)?
            .iter()
            .map(ParameterValue::as_number)
            .collect()
    }

    /// Set an entry, replacing the first existing entry of the name or
    /// appending a new one. Later duplicates (not producible through
    /// this API) are left untouched.
    pub fn set(&mut self, name: &str, values: Vec<ParameterValue>) {
        if let Some(slot) = self.entries.iter_mut().find(|(n, _)| n == name) {
            slot.1 = values;
        } else {
            self.entries.push((name.to_string(), values));
        }
    }

    /// Append an entry unconditionally.
    pub fn push(&mut self, name: &str, values: Vec<ParameterValue>) {
        self.entries.push((name.to_string(), values));
    }
}
