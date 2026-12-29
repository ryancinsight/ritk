use anyhow::Result;
use consus_io::MemCursor;
use ritk_spatial::Direction;
use ritk_subject::{Curation, Diagnostic, Grid, Subject, Target, CODES};
use ritk_transform::{CompositeTransform, LiveComposite, TransformDescription as R};

fn grid(id: &str) -> Grid<3> {
    Grid {
        timepoint: format!("tp{id}"),
        frame: format!("frame{id}"),
        dims: vec![2, 3, 5],
        origin: vec![1., 2., -3.],
        spacing: vec![2., 1.1, 0.3],
        direction: Direction::from_rows([[0., 0., 1.], [0., 1., 0.], [1., 0., 0.]]),
    }
}
fn chain(steps: Vec<R>) -> Result<LiveComposite<3>> {
    let mut c = CompositeTransform::new(3);
    c.description = "synthetic".into();
    let mut dirs = Vec::new();
    for step in steps {
        dirs.push(
            matches!(step, R::BSpline { .. })
                .then(|| Direction::from_rows([[0., -1., 0.], [0., 0., 1.], [1., 0., 0.]])),
        );
        c.push(step);
    }
    Ok(LiveComposite::with_directions(c, &dirs)?)
}
#[test]
fn embedded_evaluation_is_bit_exact() -> Result<()> {
    let mut s = Subject::new("test-subject")?;
    s.add_agent("reader", "observer")?;
    for id in ["a", "b"] {
        s.add_timepoint(&format!("tp{id}"), &format!("Visit {id}"))?;
        s.add_grid(id, grid(id))?;
        s.add_image(id, id, vec![if id == "a" { 3. } else { 4. }; 30])?;
    }
    s.add_points("landmark", "a", "reader", vec![1., 2., 3.])?;
    let planes = |n| {
        (0..3)
            .map(|c| (0..n).map(|i| f64::from((i + 7 * c) % 37) / 113.).collect())
            .collect()
    };
    let a = R::Affine {
        matrix: vec![
            1., 0.1, 0., 0.25, 0., 1., 0., 0.125, 0., 0., 1., -0.125, 0., 0., 0., 1.,
        ],
    };
    let d = R::DisplacementField {
        dims: vec![5, 6, 7],
        origin: vec![0.; 3],
        spacing: vec![1.; 3],
        components: planes(210),
    };
    let b = R::BSpline {
        grid_dims: vec![6, 7, 8],
        grid_origin: vec![6., 0., 0.],
        grid_spacing: vec![1., 1.0000000000000002, 0.9092974268256817],
        components: planes(336),
    };
    for (key, steps) in [
        ("a", vec![a.clone()]),
        ("d", vec![d.clone()]),
        ("b", vec![b.clone()]),
        ("chain", vec![a, d, b]),
        (
            "offset",
            vec![R::Translation {
                offset: vec![1., 2., 3.],
            }],
        ),
        (
            "rigid",
            vec![R::Rigid {
                rotation: vec![0., -1., 0., 1., 0., 0., 0., 0., 1.],
                translation: vec![1., 0., 0.],
            }],
        ),
    ] {
        s.add_mapping(key, "a", "b", chain(steps)?)?;
    }
    for target in [
        Target::Image("a".into()),
        Target::Points("landmark".into()),
        Target::Mapping("chain".into()),
    ] {
        s.record(Curation {
            agent: "reader".into(),
            target,
            action: "reviewed".into(),
        })?;
    }
    #[cfg(any(unix, windows))]
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("embedded.h5");
        let _created = s.create(&path)?;
        let mut edit = Subject::<3>::amend(&path, 1 << 20)?;
        edit.subject_mut().add_agent("second", "reviewer")?;
        let _amended = edit.commit()?;
        let verified = Subject::<3>::open_verified(&path, 1 << 20)?;
        assert_eq!(verified.agent("second"), Some("reviewer"));
        assert_eq!(verified.image("a"), s.image("a"));
        assert!(verified.timepoints().eq(s.timepoints()));
        assert_eq!(verified.history(), s.history());
        assert_eq!(verified.points("landmark"), s.points("landmark"));
        for key in ["a", "d", "b", "chain", "offset", "rigid"] {
            let before = &s.mapping(key).expect("original").map;
            let after = &verified.mapping(key).expect("verified").map;
            assert_eq!(after.records(), before.records());
            assert_eq!(after.grids(), before.grids());
        }
    }
    let bytes = s.write(MemCursor::new())?.into_bytes();
    assert!(Subject::<3>::read(MemCursor::from_bytes(bytes.clone()), 128).is_err());
    assert!(Subject::<2>::read(MemCursor::from_bytes(bytes.clone()), 1 << 20).is_err());
    let back = Subject::<3>::read(MemCursor::from_bytes(bytes), 1 << 20)?;
    assert_eq!(
        back.timepoints().collect::<Vec<_>>(),
        [("tpa", Some("Visit a")), ("tpb", Some("Visit b"))]
    );
    assert_eq!(back.history(), s.history());
    assert_eq!(back.image_ids().collect::<Vec<_>>(), ["a", "b"]);
    assert_eq!(back.point_ids().collect::<Vec<_>>(), ["landmark"]);
    assert_eq!(back.mapping_ids().count(), 6);
    assert_eq!(back.agent_ids().collect::<Vec<_>>(), ["reader"]);
    assert_eq!(back.grids().count(), 2);
    assert_eq!(back.identity(), "test-subject");
    for id in ["a", "b"] {
        assert_eq!(back.grid(id)?, s.grid(id)?);
        assert_eq!(back.image(id), s.image(id));
    }
    assert_eq!(back.agent("reader"), Some("observer"));
    assert_eq!(back.points("landmark"), s.points("landmark"));
    for key in ["a", "d", "b", "chain", "offset", "rigid"] {
        let before = &s.mapping(key).expect("map").map;
        let edge = back.mapping(key).expect("map");
        assert_eq!((edge.from.as_str(), edge.to.as_str()), ("a", "b"));
        assert_eq!(before.records(), edge.map.records());
        assert_eq!(before.grids(), edge.map.grids());
        for i in 0..1024 {
            let p = [
                1. + f64::from(i % 31) / 16.,
                1.125 + f64::from(i % 23) / 16.,
                1.5 + f64::from(i % 13) / 8.,
            ];
            let q = before.map_point(p);
            assert_eq!(q.map(f64::to_bits), edge.map.map_point(p).map(f64::to_bits));
            if key == "chain" {
                let mut hand = p;
                for k in ["a", "d", "b"] {
                    let next = s.mapping(k).expect("step").map.map_point(hand);
                    assert_ne!(next, hand);
                    hand = next;
                }
                assert_eq!(hand.map(f64::to_bits), q.map(f64::to_bits));
            }
        }
    }
    Ok(())
}
#[test]
fn failed_calls_leave_subject_unchanged() -> Result<()> {
    let mut s = Subject::new("test")?;
    s.add_grid("a", grid("a"))?;
    s.add_grid("other", grid("a"))?;
    s.add_image("i", "a", vec![0.; 30])?;
    let before = s.write(MemCursor::new())?.into_bytes();
    assert!(s.add_image("i", "a", vec![2.; 30]).is_err());
    assert!(s.add_image("j", "absent", vec![1.; 30]).is_err());
    assert!(s.add_points("p", "a", "missing", vec![0.; 3]).is_err());
    let t = chain(vec![R::Translation {
        offset: vec![1.; 3],
    }])?;
    assert!(s.add_mapping("edge", "a", "other", t).is_err());
    assert_eq!(before, s.write(MemCursor::new())?.into_bytes());
    Ok(())
}

#[test]
fn geometry_decimals_survive_without_changing_workspace_float_parsing() -> Result<()> {
    // The default JSON conversion can round this shortest decimal down one ULP.
    let x = 0.9092974268256817_f64;
    let y = -0.4161468365471424_f64;
    let mut g = grid("a");
    g.direction = Direction::from_rows([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]]);
    g.origin = vec![-x, -0., y];
    g.spacing[0] = x;
    let mut s = Subject::new("precision")?;
    s.add_grid("a", g.clone())?;
    let back = Subject::<3>::read(s.write(MemCursor::new())?, 1 << 20)?;
    let decoded = back.grid("a")?;
    assert_eq!(&g, decoded);
    assert_eq!(decoded.origin[1].to_bits(), (-0.0_f64).to_bits());
    let text = serde_json::to_string(&g)?;
    for token in ["1e500", "null", "\"0.9092974268256817\""] {
        let invalid = text.replace("0.9092974268256817", token);
        assert_ne!(text, invalid);
        assert!(serde_json::from_str::<Grid<3>>(&invalid).is_err());
    }
    Ok(())
}

fn check<T>(r: Result<T>, code: &str, path: &str) {
    let Err(e) = r else {
        panic!("invalid insertion accepted")
    };
    let d = e
        .downcast_ref::<Diagnostic>()
        .expect("structured rejection");
    assert_eq!((d.code, d.path.as_str()), (code, path));
    let table: serde_json::Value = serde_json::from_str(CODES).expect("valid table");
    assert_eq!(table["revision"], 1);
    assert_eq!(table["codes"][d.code], d.message);
}

#[test]
fn writer_diagnostics_and_refusals_are_atomic() -> Result<()> {
    let mut s = Subject::<3>::new("test")?;
    s.add_agent("author", "reader")?;
    s.add_grid("scan", grid("a"))?;
    s.add_grid("other", grid("a"))?;
    s.add_image("i", "scan", vec![0.; 30])?;
    let before = s.write(MemCursor::new())?.into_bytes();
    check(s.add_image("i", "scan", vec![]), "SUB003", "/images/i");
    check(
        s.add_image("x", "missing", vec![]),
        "SUB004",
        "/grids/missing",
    );
    check(s.add_timepoint("tpa", "again"), "SUB003", "/timepoints/tpa");
    check(s.add_image("z", "scan", vec![0.]), "SUB006", "/images/z");
    check(
        s.add_points("z", "scan", "author", vec![f64::NAN; 3]),
        "SUB008",
        "/points/z",
    );
    check(
        s.add_mapping(
            "bad",
            "scan",
            "other",
            chain(vec![R::Translation {
                offset: vec![1.; 3],
            }])?,
        ),
        "SUB009",
        "/transforms/bad",
    );
    check(
        s.record(Curation {
            agent: "author".into(),
            target: Target::Points("i".into()),
            action: "checked".into(),
        }),
        "SUB012",
        "/meta#/history/0",
    );
    check(
        s.add_agent("huge", &"\"".repeat(8 * 1024 * 1024)),
        "SUB013",
        "/meta",
    );
    assert_eq!(s.write(MemCursor::new())?.into_bytes(), before);
    Ok(())
}

#[test]
fn accepts_first_draft_and_rejects_dangling_v2_reference() -> Result<()> {
    fn read(meta: &serde_json::Value) -> Result<Subject<3>> {
        let bytes = serde_json::to_vec(meta)?;
        let mut f = consus_hdf5::file::writer::Hdf5FileBuilder::new(Default::default());
        f.add_contiguous_array("meta", &[bytes.len()], &[], |out| out.write_slice(&bytes))?;
        Subject::read(MemCursor::from_bytes(f.finish()?), 1 << 20)
    }
    let mut meta = serde_json::json!({
        "format":"ritk-subject-draft-1","rank":3,"identity":"old",
        "agents":[],"grids":[["a",grid("a")]],"points":[],"images":[],"transforms":[]
    });
    assert_eq!(
        read(&meta)?.timepoints().collect::<Vec<_>>(),
        [("tpa", None)]
    );
    meta["format"] = "ritk-subject-draft-2".into();
    meta["timepoints"] = serde_json::json!([]);
    meta["history"] = serde_json::json!([]);
    check(read(&meta), "SUB011", "/timepoints/tpa");
    meta["timepoints"] = serde_json::json!([["tpa", "baseline"]]);
    meta["images"] = serde_json::json!([["bad", "absent"]]);
    check(read(&meta), "SUB004", "/grids/absent");
    Ok(())
}

#[test]
fn itk_dense_boundary_survives_embedding() -> Result<()> {
    use ritk_transform::ItkTransformFile;
    let mut s = Subject::new("boundary")?;
    for id in ["a", "b"] {
        s.add_grid(id, grid(id))?;
    }
    let dense = chain(vec![R::DisplacementField {
        dims: vec![2; 3],
        origin: vec![0.; 3],
        spacing: vec![1.; 3],
        components: vec![vec![1.; 8]; 3],
    }])?;
    let imported = ItkTransformFile::from_live(&dense)?.into_live()?;
    s.add_mapping("native", "a", "b", dense)?;
    s.add_mapping("itk", "a", "b", imported)?;
    let back = Subject::<3>::read(s.write(MemCursor::new())?, 1 << 20)?;
    for x in [-0.5001, -0.5, 0., 1.4999, 1.5] {
        let p = [x, 0., 0.];
        let q = [x + 1., 1., 1.];
        assert_eq!(
            back.mapping("native")
                .expect("native field")
                .map
                .map_point(p),
            q
        );
        assert_eq!(
            back.mapping("itk").expect("ITK field").map.map_point(p),
            if (-0.5..1.5).contains(&x) { q } else { p }
        );
    }
    Ok(())
}
