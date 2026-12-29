//! Versioned manifest plus native typed, contiguous Consus arrays.
use super::{count, fresh, Grid, Subject};
use anyhow::{ensure, Context, Result};
use consus_core::NumericElement;
use consus_hdf5::{
    dataset::StorageLayout,
    file::{
        writer::{Hdf5FileBuilder, SubGroupBuilder},
        Hdf5File,
    },
};
use consus_io::{ReadAt, WriteAt};
use ritk_spatial::Direction;
use ritk_transform::{CompositeTransform, LiveComposite, TransformDescription as Record};
use serde::{Deserialize, Serialize};

const FORMAT: &str = "ritk-subject-draft-1";
const META_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest<const D: usize> {
    format: String,
    rank: usize,
    identity: String,
    agents: Vec<(String, String)>,
    grids: Vec<(String, Grid<D>)>,
    images: Vec<(String, String)>,
    points: Vec<(String, String, String, usize)>,
    transforms: Vec<Edge<D>>,
}
#[derive(Serialize, Deserialize)]
struct Edge<const D: usize> {
    id: String,
    from: String,
    to: String,
    description: String,
    steps: Vec<Step<D>>,
}
#[derive(Serialize, Deserialize)]
enum Step<const D: usize> {
    Translation,
    Rigid,
    Affine,
    Displacement(Lattice<D>),
    Cubic(Lattice<D>),
}
#[derive(Serialize, Deserialize)]
struct Lattice<const D: usize> {
    dims: Vec<usize>,
    #[serde(deserialize_with = "crate::precision::vector")]
    origin: Vec<f64>,
    #[serde(deserialize_with = "crate::precision::vector")]
    spacing: Vec<f64>,
    #[serde(deserialize_with = "crate::precision::direction")]
    direction: Direction<D>,
}
fn put<W: WriteAt, T: NumericElement>(
    group: &mut SubGroupBuilder<'_, W>,
    name: &str,
    dims: &[usize],
    data: &[T],
) -> Result<()> {
    group.add_contiguous_array(name, dims, &[], |out| out.write_slice(data))?;
    Ok(())
}

impl<const D: usize> Subject<D> {
    fn manifest(&self) -> Manifest<D> {
        let transforms = self
            .transforms
            .iter()
            .map(|(key, edge)| {
                let records = edge.map.records();
                let steps = records
                    .transforms
                    .iter()
                    .zip(edge.map.grids())
                    .map(|(record, g)| {
                        let lattice =
                            |dims: &Vec<usize>, origin: &Vec<f64>, spacing: &Vec<f64>| Lattice {
                                dims: dims.clone(),
                                origin: origin.clone(),
                                spacing: spacing.clone(),
                                direction: *g.as_ref().expect("validated lattice").direction(),
                            };
                        match record {
                            Record::Translation { .. } => Step::Translation,
                            Record::Rigid { .. } => Step::Rigid,
                            Record::Affine { .. } => Step::Affine,
                            Record::DisplacementField {
                                dims,
                                origin,
                                spacing,
                                ..
                            } => Step::Displacement(lattice(dims, origin, spacing)),
                            Record::BSpline {
                                grid_dims,
                                grid_origin,
                                grid_spacing,
                                ..
                            } => Step::Cubic(lattice(grid_dims, grid_origin, grid_spacing)),
                        }
                    })
                    .collect();
                Edge {
                    id: key.clone(),
                    from: edge.from.clone(),
                    to: edge.to.clone(),
                    description: records.description.clone(),
                    steps,
                }
            })
            .collect();
        Manifest {
            format: FORMAT.into(),
            rank: D,
            identity: self.identity.clone(),
            agents: self
                .agents
                .iter()
                .map(|(k, a)| (k.clone(), a.clone()))
                .collect(),
            grids: self
                .grids
                .iter()
                .map(|(k, g)| (k.clone(), g.clone()))
                .collect(),
            images: self
                .images
                .iter()
                .map(|(k, (g, _))| (k.clone(), g.clone()))
                .collect(),
            points: self
                .points
                .iter()
                .map(|(k, (g, a, v))| (k.clone(), g.clone(), a.clone(), v.len() / D))
                .collect(),
            transforms,
        }
    }
    /// Stream into a fresh, unpublished sink. Discard the sink on any error.
    pub fn write<W: WriteAt>(&self, sink: W) -> Result<W> {
        self.encode(sink, None)
    }

    pub(super) fn encode<W: WriteAt>(&self, sink: W, seal: Option<&[u8; 32]>) -> Result<W> {
        let meta = serde_json::to_vec(&self.manifest())?;
        ensure!(meta.len() <= META_LIMIT, "manifest exceeds limit");
        let mut file = Hdf5FileBuilder::with_sink(Default::default(), sink);
        file.add_contiguous_array("meta", &[meta.len()], &[], |out| out.write_slice(&meta))?;
        #[cfg(all(test, any(unix, windows)))]
        crate::publication::tests::pause("manifest");
        let mut images = file.begin_group("images");
        for (key, (g, data)) in &self.images {
            put(&mut images, key, &self.grid(g)?.dims, data)?;
        }
        images.finish_with_attributes(&[])?;
        let mut points = file.begin_group("points");
        for (key, (_, _, v)) in &self.points {
            put(&mut points, key, &[v.len() / D, D], v)?;
        }
        points.finish_with_attributes(&[])?;
        let mut transforms = file.begin_group("transforms");
        for (key, edge) in &self.transforms {
            let mut node = transforms.begin_sub_group(key);
            for (i, step) in edge.map.records().transforms.iter().enumerate() {
                let mut child = node.begin_sub_group(&i.to_string());
                match step {
                    Record::Translation { offset } => put(&mut child, "offset", &[D], offset)?,
                    Record::Rigid {
                        rotation,
                        translation,
                    } => {
                        put(&mut child, "rotation", &[D, D], rotation)?;
                        put(&mut child, "translation", &[D], translation)?;
                    }
                    Record::Affine { matrix } => {
                        put(&mut child, "matrix", &[D + 1, D + 1], matrix)?
                    }
                    Record::DisplacementField {
                        dims, components, ..
                    }
                    | Record::BSpline {
                        grid_dims: dims,
                        components,
                        ..
                    } => {
                        for (j, plane) in components.iter().enumerate() {
                            put(&mut child, &j.to_string(), dims, plane)?;
                        }
                    }
                }
                child.finish_with_attributes(&[])?;
            }
            node.finish_with_attributes(&[])?;
        }
        transforms.finish_with_attributes(&[])?;
        if let Some(bytes) = seal {
            file.add_contiguous_array("commit_sha256", &[32], &[], |out| out.write_slice(bytes))?;
        }
        Ok(file.finish_into_sink()?)
    }

    /// Limit cumulative decoded array bytes, including the manifest. Geometry,
    /// relationship and transform validation are shared with the builder.
    pub fn read<R: ReadAt + Sync>(source: R, max_bytes: usize) -> Result<Self> {
        let mut reader = Reader {
            file: Hdf5File::open(source)?,
            remaining: max_bytes,
        };
        let size = reader
            .file
            .dataset_at(reader.file.open_path("meta")?)?
            .shape
            .current_dims()
            .to_vec();
        ensure!(
            size.len() == 1 && size[0] <= META_LIMIT,
            "invalid manifest length"
        );
        let meta: Manifest<D> = serde_json::from_slice(&reader.get::<u8>("meta", &size)?)?;
        ensure!(
            meta.format == FORMAT && meta.rank == D,
            "unknown subject format or rank"
        );
        let mut s = Self::new(&meta.identity)?;
        for (key, a) in meta.agents {
            s.add_agent(&key, &a)?;
        }
        for (key, g) in meta.grids {
            s.add_grid(&key, g)?;
        }
        for (key, g) in meta.images {
            fresh(&s.images, &key)?;
            let data = reader.get(&format!("images/{key}"), &s.grid(&g)?.dims)?;
            s.add_image(&key, &g, data)?;
        }
        for (key, g, a, n) in meta.points {
            fresh(&s.points, &key)?;
            let data = reader.get(&format!("points/{key}"), &[n, D])?;
            s.add_points(&key, &g, &a, data)?;
        }
        for edge in meta.transforms {
            fresh(&s.transforms, &edge.id)?;
            let mut chain = CompositeTransform::new(D);
            chain.description = edge.description;
            let mut dirs = Vec::with_capacity(edge.steps.len());
            for (i, step) in edge.steps.into_iter().enumerate() {
                let mut get = |name: &str, dims: &[usize]| {
                    reader.get::<f64>(&format!("transforms/{}/{i}/{name}", edge.id), dims)
                };
                let mut dir = None;
                let cubic = matches!(step, Step::Cubic(_));
                chain.push(match step {
                    Step::Translation => Record::Translation {
                        offset: get("offset", &[D])?,
                    },
                    Step::Rigid => Record::Rigid {
                        rotation: get("rotation", &[D, D])?,
                        translation: get("translation", &[D])?,
                    },
                    Step::Affine => Record::Affine {
                        matrix: get("matrix", &[D + 1, D + 1])?,
                    },
                    Step::Cubic(l) | Step::Displacement(l) => {
                        ensure!(l.dims.len() == D, "bad lattice rank");
                        let components = (0..D)
                            .map(|j| get(&j.to_string(), &l.dims))
                            .collect::<Result<_>>()?;
                        dir = Some(l.direction);
                        if cubic {
                            Record::BSpline {
                                grid_dims: l.dims,
                                grid_origin: l.origin,
                                grid_spacing: l.spacing,
                                components,
                            }
                        } else {
                            Record::DisplacementField {
                                dims: l.dims,
                                origin: l.origin,
                                spacing: l.spacing,
                                components,
                            }
                        }
                    }
                });
                dirs.push(dir);
            }
            s.add_mapping(
                &edge.id,
                &edge.from,
                &edge.to,
                LiveComposite::with_directions(chain, &dirs)?,
            )?;
        }
        Ok(s)
    }
}
struct Reader<R: ReadAt> {
    file: Hdf5File<R>,
    remaining: usize,
}
impl<R: ReadAt + Sync> Reader<R> {
    fn get<T: NumericElement>(&mut self, path: &str, dims: &[usize]) -> Result<Vec<T>> {
        let bytes = count(dims)?
            .checked_mul(size_of::<T>())
            .context("byte overflow")?;
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .with_context(|| format!("array budget exceeded at {path}"))?;
        let addr = self.file.open_path(path)?;
        let ds = self.file.dataset_at(addr)?;
        ensure!(
            ds.shape.current_dims().as_slice() == dims
                && ds.layout == StorageLayout::Contiguous
                && T::stored_order(&ds.datatype).is_some(),
            "wrong shape, layout or type at {path}"
        );
        Ok(self.file.read_array_at::<T>(addr)?.into_values())
    }
}
