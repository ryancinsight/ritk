use ritk_connectome::measures::paths::{all_pairs_shortest_paths, local_efficiency, summarise};
use ritk_connectome::ConnectivityMatrix;

fn triangle(weighting: &str) -> ConnectivityMatrix {
    ConnectivityMatrix::from_json(&format!(
        r#"{{
        "labels": [1,2,3],
        "weights": [0,100,20,100,0,100,20,100,0],
        "accounting": {{"total":3,"assigned":3,"intra_region":0,"unassigned":0}},
        "weighting": "{weighting}"
    }}"#
    ))
    .expect("restore public triangle fixture")
}

#[test]
fn mean_lengths_are_minimised_in_millimetres() {
    // Three direct routes (100, 100, 20 mm) each beat the other two summed.
    // The former reciprocal algorithm preferred two 100 mm tracts over 20 mm.
    let matrix = triangle("MeanLength");
    let distances = all_pairs_shortest_paths(&matrix);
    assert_eq!(distances, [0., 100., 20., 100., 0., 100., 20., 100., 0.]);
    let result = summarise(&distances);
    assert!((result.characteristic_path_length.expect("connected") - 220.0 / 3.0).abs() < 1e-12);
    assert!((result.global_efficiency - 7.0 / 300.0).abs() < 1e-12);
    assert_eq!(&*local_efficiency(&matrix), &[0.01, 0.05, 0.01]);
}

#[test]
fn cost_and_strength_reports_cannot_be_confused() {
    use aequitas::systems::si::units::{Millimeter, PerMeter};
    use ritk_connectome::measures::{
        centrality::betweenness,
        paths::mean_length_path_measures,
        rich_club::{normalised_rich_club, RandomisationConfig},
    };
    use ritk_connectome::ConnectomeError;

    let physical = triangle("MeanLength");
    let path_report = mean_length_path_measures(&physical).expect("typed lengths");
    let length = path_report
        .characteristic_path_length
        .expect("connected")
        .in_unit::<Millimeter>();
    let efficiency = path_report.global_efficiency.in_unit::<PerMeter>();
    assert!((length - 220.0 / 3.0).abs() < 1e-12);
    assert!((efficiency - 70.0 / 3.0).abs() < 1e-12);
    assert_eq!(path_report.reachable_pair_fraction, 1.0);
    assert_eq!(&*betweenness(&physical), &[0.0, 0.0, 0.0]);
    assert!(matches!(
        physical.measures(),
        Err(ConnectomeError::MeanLengthIsNotStrength)
    ));
    assert!(matches!(
        normalised_rich_club(&physical, RandomisationConfig::new(2, 1)),
        Err(ConnectomeError::MeanLengthIsNotStrength)
    ));
    assert!(physical.strength(2).is_none());

    let strength = triangle("StreamlineCount");
    assert!(matches!(
        mean_length_path_measures(&strength),
        Err(ConnectomeError::NotMeanLength)
    ));
    let report = strength
        .measures()
        .expect("counts represent connection strength");
    assert_eq!(report.strength(), &[120.0, 200.0, 120.0]);
    assert_eq!(report.betweenness(), &[0.0, 1.0, 0.0]);
    assert!((report.characteristic_path_length().expect("connected") - 1.0 / 75.0).abs() < 1e-12);
    assert!((report.global_efficiency() - 250.0 / 3.0).abs() < 1e-12);
}

#[test]
fn disconnected_nodes_do_not_become_zero_cost_edges() {
    let serialised = r#"{
        "labels":[1,2,3],
        "weights":[0,2,0,2,0,0,0,0,0],
        "accounting":{"total":1,"assigned":1,"intra_region":0,"unassigned":0},
        "weighting":"MeanLength"
    }"#;
    let physical = ConnectivityMatrix::from_json(serialised).expect("restore disconnected graph");
    let paths = summarise(&all_pairs_shortest_paths(&physical));
    assert_eq!(paths.characteristic_path_length, Some(2.0));
    assert_eq!(paths.reachable_pair_fraction, 1.0 / 3.0);
    assert_eq!(paths.global_efficiency, 1.0 / 6.0);

    let strength =
        ConnectivityMatrix::from_json(&serialised.replace("MeanLength", "StreamlineCount"))
            .expect("restore disconnected strength graph");
    let report = strength.measures().expect("strength bundle");
    assert_eq!(report.characteristic_path_length(), Some(0.5));
    assert_eq!(report.reachable_pair_fraction(), 1.0 / 3.0);
    assert_eq!(report.global_efficiency(), 2.0 / 3.0);
    assert_eq!(report.component_sizes(), &[2, 1]);
}
