//! Standalone Insight HDF5 and MATLAB v4 adapters.
use super::itk::{ItkBlock, ItkTransformFile};
use anyhow::{bail, ensure, Result};
use consus_core::NumericElement;
use consus_hdf5::file::{writer::Hdf5FileBuilder, Hdf5File};
use consus_io::{ReadAt, WriteAt};
use consus_mat::{
    model::{MatArray, MatNumericClass},
    v4::{read_mat_v4, write_f64_column},
};
use std::io::Write;

fn numbers<R: ReadAt + Sync>(f: &Hdf5File<R>, path: &str, left: &mut usize) -> Result<Vec<f64>> {
    let address = f.open_path(path)?;
    let ds = f.dataset_at(address)?;
    let dims = ds.shape.current_dims();
    ensure!(
        dims.len() == 1 && !ds.shape.is_null(),
        "expected a parameter vector at {path}"
    );
    *left = left
        .checked_sub(dims[0])
        .ok_or_else(|| anyhow::anyhow!("parameter budget exceeded at {path}"))?;
    if f64::stored_order(&ds.datatype).is_some() {
        if dims[0] == 0 {
            return Ok(Vec::new());
        }
        Ok(f.read_array_at::<f64>(address)?.into_values())
    } else if f32::stored_order(&ds.datatype).is_some() {
        if dims[0] == 0 {
            return Ok(Vec::new());
        }
        Ok(f.read_array_at::<f32>(address)?
            .into_values()
            .into_iter()
            .map(f64::from)
            .collect())
    } else {
        bail!("expected float or double at {path}")
    }
}

impl ItkTransformFile {
    /// Read an Insight HDF5 file through Consus. The maximum counts scalar
    /// parameters and fixed parameters together, excluding parser metadata.
    pub fn read_h5<R: ReadAt + Sync>(source: R, max_parameters: usize) -> Result<Self> {
        let file = Hdf5File::open(source)?;
        let entries = file.list_group_at(file.open_path("TransformGroup")?)?;
        let mut left = max_parameters;
        let mut blocks = Vec::new();
        // A lexical link listing would visit 10 before 2. Require every
        // canonical decimal index, including the composite marker at zero.
        for i in 0..entries.len() {
            let group = format!("TransformGroup/{i}");
            let name = file.read_variable_text(&format!("{group}/TransformType"))?;
            let (parameters, fixed_parameters) = if name.starts_with("CompositeTransform_") {
                ensure!(
                    file.list_group_at(file.open_path(&group)?)?.len() == 1,
                    "invalid composite header"
                );
                (Vec::new(), Vec::new())
            } else {
                let mut get = |suffix: &str| -> Result<Vec<f64>> {
                    let modern = format!("{group}/Transform{suffix}Parameters");
                    // ITK 4 used the misspelling Parameters -> Paramaters.
                    let legacy = format!("{group}/Transform{suffix}Paramaters");
                    if file.find_path(&modern)?.is_some() {
                        ensure!(file.find_path(&legacy)?.is_none(), "ambiguous {modern}");
                        numbers(&file, &modern, &mut left)
                    } else {
                        numbers(&file, &legacy, &mut left)
                    }
                };
                (get("")?, get("Fixed")?)
            };
            blocks.push(ItkBlock {
                name,
                parameters,
                fixed_parameters,
            });
        }
        Ok(Self::checked(blocks)?)
    }

    /// Stream to a fresh positioned sink. Discard it if writing fails.
    pub fn write_h5<W: WriteAt>(&self, sink: W) -> Result<W> {
        let mut f = Hdf5FileBuilder::with_sink(Default::default(), sink);
        let mut root = f.begin_group("TransformGroup");
        for (i, b) in self.blocks().iter().enumerate() {
            let mut node = root.begin_sub_group(&i.to_string());
            node.add_variable_ascii("TransformType", &b.name)?;
            if !b.name.starts_with("CompositeTransform_") {
                for (key, v) in [
                    ("TransformParameters", &b.parameters),
                    ("TransformFixedParameters", &b.fixed_parameters),
                ] {
                    node.add_contiguous_array(key, &[v.len()], &[], |out| out.write_slice(v))?;
                }
            }
            node.finish_with_attributes(&[])?;
        }
        root.finish_with_attributes(&[])?;
        Ok(f.finish_into_sink()?)
    }

    /// Read the two ordered column vectors of an ITK v4 MAT transform.
    pub fn from_mat(bytes: &[u8]) -> Result<Self> {
        let mut vars = read_mat_v4(bytes)?;
        ensure!(
            vars.len() == 2 && vars[1].0 == "fixed",
            "expected a transform column and fixed"
        );
        let (_, fixed) = vars.remove(1);
        let (name, p) = vars.remove(0);
        Ok(Self::checked(vec![ItkBlock {
            name,
            parameters: column(p)?,
            fixed_parameters: column(fixed)?,
        }])?)
    }

    /// Write one named ITK transform and its fixed parameters in MAT v4.
    /// ITK MAT has no interoperable queue representation.
    pub fn write_mat<W: Write>(&self, mut out: W) -> Result<()> {
        ensure!(self.blocks().len() == 1, "use HDF5 or TFM for composites");
        let b = &self.blocks()[0];
        write_f64_column(&mut out, &b.name, &b.parameters)?;
        write_f64_column(&mut out, "fixed", &b.fixed_parameters)?;
        out.flush()?;
        Ok(())
    }
}

fn column(a: MatArray) -> Result<Vec<f64>> {
    let MatArray::Numeric(v) = a else {
        bail!("expected MAT numeric data")
    };
    ensure!(
        v.shape.len() == 2 && v.shape[1] == 1 && v.imag_data.is_none(),
        "expected a real column"
    );
    match v.class {
        MatNumericClass::Double => Ok(v
            .real_data
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect()),
        MatNumericClass::Single => Ok(v
            .real_data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .map(f64::from)
            .collect()),
        _ => bail!("expected MAT single or double"),
    }
}
