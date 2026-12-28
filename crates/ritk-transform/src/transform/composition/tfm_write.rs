//! ITK Insight Transform File v1.0 (`.tfm`) writer (#1606).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use super::io::CompositeTransform;
use super::itk::ItkTransformFile;
use super::tfm::{TfmError, TFM_HEADER};

impl ItkTransformFile {
    /// Write the original ITK queue and all its fixed parameters.
    pub fn to_tfm_string(&self) -> String {
        let mut out = String::from(TFM_HEADER);
        out.push('\n');
        for (idx, b) in self.blocks().iter().enumerate() {
            let _ = writeln!(out, "#Transform {idx}\nTransform: {}", b.name);
            if !b.name.starts_with("CompositeTransform_") {
                write_param_line(&mut out, "Parameters", &b.parameters);
                write_param_line(&mut out, "FixedParameters", &b.fixed_parameters);
            }
        }
        out
    }
}

impl CompositeTransform {
    /// Encode the RITK application order as an ITK composite queue.
    pub fn to_tfm_string(&self) -> Result<String, TfmError> {
        Ok(ItkTransformFile::from_description(self)?.to_tfm_string())
    }

    /// Write this composite transform to an ITK `.tfm` file on disk.
    ///
    /// # Errors
    /// Returns [`TfmError`] on serialization or I/O failure.
    pub fn write_tfm<P: AsRef<Path>>(&self, path: P) -> Result<(), TfmError> {
        let content = self.to_tfm_string()?;
        fs::write(path, content)?;
        Ok(())
    }
}

fn write_param_line(out: &mut String, key: &str, values: &[f64]) {
    let _ = write!(out, "{key}:");
    for v in values {
        let _ = write!(out, " {v}");
    }
    out.push('\n');
}
