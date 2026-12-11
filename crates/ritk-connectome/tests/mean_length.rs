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
