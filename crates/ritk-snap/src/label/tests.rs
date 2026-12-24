use super::*;
use ritk_annotation::{LabelId, RgbaBytes, Visibility};
use ritk_core::rejection::assert_rejects;

#[test]
fn new_editor_has_default_foreground_label_and_background_volume() {
    let editor = LabelEditor::new([2, 3, 4]);

    assert_eq!(editor.active_label_id(), LabelId(1));
    assert_eq!(editor.current_map().num_voxels(), 24);
    assert_eq!(editor.current_map().count_label(0), 24);
    assert_eq!(editor.current_map().count_label(1), 0);

    let entry = editor
        .current_map()
        .table
        .get_label(1)
        .expect("default label must be present");
    assert_eq!(entry.name, "Label 1");
    assert_eq!(entry.color, RgbaBytes::new(255, 0, 0, 180));
    assert_eq!(entry.visible, Visibility::Visible);
}

#[test]
fn paint_voxel_sets_active_label_and_supports_undo_redo() {
    let mut editor = LabelEditor::new([2, 3, 4]);

    let changed = editor.paint_voxel([1, 2, 3]).expect("paint must succeed");
    assert_eq!(changed, 1);
    assert_eq!(editor.current_map().label_at([1, 2, 3]), LabelId(1));
    assert_eq!(editor.current_map().count_label(LabelId(1)), 1);
    assert!(editor.can_undo());
    assert!(!editor.can_redo());

    assert!(editor.undo(), "undo must move to background state");
    assert_eq!(editor.current_map().label_at([1, 2, 3]), LabelId(0));
    assert_eq!(editor.current_map().count_label(1), 0);
    assert!(editor.can_redo());

    assert!(editor.redo(), "redo must restore painted voxel");
    assert_eq!(editor.current_map().label_at([1, 2, 3]), 1);
    assert_eq!(editor.current_map().count_label(0), 23);
}

#[test]
fn paint_sphere_radius_one_changes_center_and_axis_neighbors() {
    let mut editor = LabelEditor::new([3, 3, 3]);

    let changed = editor
        .paint_sphere([1, 1, 1], 1)
        .expect("radius-one paint must succeed");

    assert_eq!(changed, 7, "closed integer ball r=1 in 3-D has 7 voxels");
    for idx in [
        [1, 1, 1],
        [0, 1, 1],
        [2, 1, 1],
        [1, 0, 1],
        [1, 2, 1],
        [1, 1, 0],
        [1, 1, 2],
    ] {
        assert_eq!(editor.current_map().label_at(idx), LabelId(1), "{idx:?}");
    }
    assert_eq!(
        editor.current_map().label_at([0, 0, 0]),
        LabelId(0),
        "diagonal distance sqrt(3) exceeds radius 1"
    );
    assert_eq!(editor.current_map().count_label(1), 7);
    assert_eq!(editor.current_map().count_label(0), 20);
}

#[test]
fn erase_sphere_restores_background_inside_brush() {
    let mut editor = LabelEditor::new([3, 3, 3]);
    assert_eq!(
        editor
            .paint_sphere([1, 1, 1], 1)
            .expect("infallible: validated precondition"),
        7
    );

    let erased = editor.erase_voxel([1, 1, 1]).expect("erase must succeed");

    assert_eq!(erased, 1);
    assert_eq!(editor.current_map().label_at([1, 1, 1]), LabelId(0));
    assert_eq!(editor.current_map().count_label(LabelId(1)), 6);
    assert_eq!(editor.current_map().count_label(LabelId(0)), 21);
}

#[test]
fn add_label_uses_next_free_id_sets_active_and_updates_visibility() {
    let mut editor = LabelEditor::new([1, 2, 3]);

    let id = editor
        .add_label("Tumor", RgbaBytes::new(0, 255, 0, 200))
        .expect("adding a second label must succeed");
    assert_eq!(id, LabelId(2));
    assert_eq!(editor.active_label_id(), LabelId(2));
    assert_eq!(editor.current_map().table.len(), 2);

    let changed = editor.paint_voxel([0, 1, 2]).expect("paint must succeed");
    assert_eq!(changed, 1);
    assert_eq!(editor.current_map().label_at([0, 1, 2]), LabelId(2));
    assert_eq!(
        editor.label_counts(),
        vec![(LabelId(0), 5), (LabelId(2), 1)]
    );

    editor
        .set_label_visibility(2, Visibility::Hidden)
        .expect("visibility update must succeed");
    let entry = editor
        .current_map()
        .table
        .get_label(LabelId(2))
        .expect("label 2 must remain present");
    assert_eq!(entry.visible, Visibility::Hidden);
}

#[test]
fn custom_table_rejects_background_or_absent_active_label() {
    let mut table = LabelTable::new();
    table
        .add_label(7, "Kidney", RgbaBytes::new(0, 0, 255, 180))
        .expect("infallible: validated precondition");

    assert!(LabelEditor::with_table([1, 1, 1], table.clone(), LabelId(0)).is_err());
    assert!(LabelEditor::with_table([1, 1, 1], table.clone(), LabelId(8)).is_err());

    let editor = LabelEditor::with_table([1, 1, 1], table, LabelId(7)).expect("label 7 exists");
    assert_eq!(editor.active_label_id(), LabelId(7));
    assert_eq!(
        editor
            .current_map()
            .table
            .get_label(LabelId(7))
            .expect("infallible: validated precondition")
            .name,
        "Kidney"
    );
}

#[test]
fn out_of_bounds_paint_returns_error_without_history_change() {
    let mut editor = LabelEditor::new([2, 2, 2]);
    let depth_before = editor.history_depth();

    let result = editor.paint_voxel([2, 0, 0]);

    assert_rejects(
        result,
        "label index [2,0,0] out of bounds for shape [2, 2, 2]",
    );
    assert_eq!(editor.history_depth(), depth_before);
    assert_eq!(editor.current_map().count_label(LabelId(1)), 0);
    assert_eq!(editor.current_map().count_label(LabelId(0)), 8);
}

#[test]
fn repeat_paint_noop_does_not_create_history_entry() {
    let mut editor = LabelEditor::new([1, 1, 1]);

    assert_eq!(
        editor
            .paint_voxel([0, 0, 0])
            .expect("infallible: validated precondition"),
        1
    );
    let depth_after_first_paint = editor.history_depth();
    assert_eq!(
        editor
            .paint_voxel([0, 0, 0])
            .expect("infallible: validated precondition"),
        0
    );

    assert_eq!(editor.history_depth(), depth_after_first_paint);
    assert_eq!(editor.current_map().label_at([0, 0, 0]), LabelId(1));
}

// ── LabelEditor::from_label_map ───────────────────────────────────────────────

/// from_label_map with a non-trivially-painted map preserves all voxel values.
///
/// Analytical basis: 2×2×2 map, label 1 assigned to all-even-flat-index voxels
/// (0, 2, 4, 6 out of 8), label 0 otherwise.
#[test]
fn from_label_map_preserves_voxel_data() {
    use ritk_annotation::{LabelImage, LabelTable};

    let mut table = LabelTable::new();
    table
        .add_label(1, "A", RgbaBytes::new(255, 0, 0, 180))
        .expect("infallible: validated precondition");

    let data: Vec<u32> = (0..8u32).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
    let map = LabelImage::from_data([2, 2, 2], data.clone(), table)
        .expect("infallible: validated precondition");

    let editor = LabelEditor::from_label_map(map);

    // The smallest foreground ID in the table is 1.
    assert_eq!(editor.active_label_id(), LabelId(1));

    // Every voxel must match the analytical expectation.
    let [nz, ny, nx] = editor.current_map().shape.0;
    assert_eq!([nz, ny, nx], [2, 2, 2]);
    let mut flat = 0usize;
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let expected = if flat.is_multiple_of(2) { 1u32 } else { 0u32 };
                assert_eq!(
                    editor.current_map().label_at([z, y, x]),
                    expected,
                    "voxel ({z},{y},{x}) flat={flat} expected {expected}"
                );
                flat += 1;
            }
        }
    }
}

#[test]
fn imported_table_preserves_metadata_and_selects_the_smallest_foreground_id() {
    let _trace = crate::tests::trace();
    let map = tracing::info_span!("arrange").in_scope(|| {
        let mut table = LabelTable::new();
        for (id, name) in [(0, "background"), (9, "outer"), (3, "inner")] {
            table
                .add_label(id, name, RgbaBytes([1, 2, 3, 4]))
                .expect("unique IDs");
        }
        assert!(table.set_visibility(9, Visibility::Hidden));
        LabelImage::from_data([1, 1, 4], vec![0, 9, 7, 7], table).expect("valid shape")
    });
    let editor = tracing::info_span!("act").in_scope(|| LabelEditor::from_label_map(map));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(editor.active_label_id(), 3);
    let entries = editor.current_map().table.entries();
    assert_eq!(
        entries.iter().map(|e| e.id.0).collect::<Vec<_>>(),
        [0, 9, 3, 7]
    );
    assert_eq!(entries[1].visible, Visibility::Hidden);
    assert_eq!(entries[1].name, "outer");
    assert_eq!(entries[1].color.0, [1, 2, 3, 4]);
    assert_eq!(entries[3].name, "Label 7");
}

/// A background-only map must have an editable default label.
#[test]
fn from_label_map_empty_table_uses_default_label_id() {
    let _trace = crate::tests::trace();
    for background in [false, true] {
        let map = tracing::info_span!("arrange", background).in_scope(|| {
            let mut table = LabelTable::new();
            if background {
                table
                    .add_label(0, "empty", RgbaBytes([5, 4, 3, 2]))
                    .expect("empty table");
            }
            LabelImage::new([1, 1, 1], table)
        });
        let mut editor = tracing::info_span!("act").in_scope(|| LabelEditor::from_label_map(map));
        let _assert = tracing::info_span!("assert", background).entered();
        assert_eq!(editor.active_label_id(), DEFAULT_LABEL_ID);
        assert_eq!(
            editor.current_map().table.get_label(1),
            default_label_table().get_label(1)
        );
        assert_eq!(
            editor.current_map().table.get_label(0).is_some(),
            background
        );
        assert_eq!(editor.paint_voxel([0, 0, 0]), Ok(1));
    }
}

/// The initial map counts once and cannot be undone.
#[test]
fn from_label_map_starts_with_one_initial_state() {
    use ritk_annotation::{LabelImage, LabelTable};

    let mut table = LabelTable::new();
    table
        .add_label(1, "X", RgbaBytes::new(0, 255, 0, 180))
        .expect("infallible: validated precondition");
    let map = LabelImage::new([3, 3, 3], table);
    let editor = LabelEditor::from_label_map(map);

    assert_eq!(
        editor.history_depth(),
        1,
        "fresh from_label_map has one initial state (the loaded map)"
    );
    assert!(!editor.can_undo());
    assert!(!editor.can_redo());
}

#[test]
fn sparse_history_keeps_one_volume_for_a_thousand_independent_dabs() {
    let _trace = crate::tests::trace();
    let mut editor = tracing::info_span!("arrange").in_scope(|| LabelEditor::new([256; 3]));
    let storage = editor.current_map().as_slice().as_ptr();
    let act = tracing::info_span!("act").entered();
    for i in 0..1000 {
        let voxel = [i / 100, i / 10 % 10, i % 10];
        assert_eq!(editor.paint_voxel(voxel).expect("in bounds"), 1);
        assert_eq!(editor.current_map().as_slice().as_ptr(), storage);
    }
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(editor.history_depth(), 1 + 1000);
    assert_eq!(editor.current_map().count_label(1), 1000);
    for _ in 0..1000 {
        assert!(editor.undo());
    }
    assert!(!editor.undo());
    assert_eq!(editor.current_map().count_label(1), 0);
    for _ in 0..1000 {
        assert!(editor.redo());
    }
    assert_eq!(editor.current_map().as_slice().as_ptr(), storage);
    assert_eq!(editor.current_map().count_label(1), 1000);
}

#[test]
fn sparse_history_restores_selection_visibility_and_branches() {
    let _trace = crate::tests::trace();
    let mut editor = tracing::info_span!("arrange").in_scope(|| {
        let map = LabelImage::from_data([1, 1, 3], vec![7, 2, 0], LabelTable::new())
            .expect("three labels");
        LabelEditor::from_label_map(map)
    });
    let act = tracing::info_span!("act").entered();
    editor.set_active_label(7).expect("imported ID");
    let id = editor
        .add_label("core", DEFAULT_LABEL_COLOR)
        .expect("new ID");
    editor
        .set_label_visibility(id, Visibility::Hidden)
        .expect("added ID");
    let visibility = |editor: &LabelEditor| {
        editor
            .current_map()
            .table
            .get_label(id)
            .expect("added ID")
            .visible
    };
    assert!(editor.undo());
    assert_eq!(visibility(&editor), Visibility::Visible);
    assert!(editor.undo());
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(editor.active_label_id(), 7);
    assert!(editor.current_map().table.get_label(id).is_none());
    assert_eq!(editor.paint_voxel([0, 0, 0]).expect("in bounds"), 0);
    assert!(editor.redo());
    assert_eq!(editor.active_label_id(), id);
    assert!(editor.redo());
    assert_eq!(visibility(&editor), Visibility::Hidden);
    assert!(editor.undo() && editor.undo());
    assert_eq!(editor.paint_voxel([0, 0, 1]).expect("in bounds"), 1);
    assert_eq!(editor.current_map().as_slice(), [7, 7, 0]);
    assert!(!editor.redo());
    assert!(editor.undo());
    assert_eq!(editor.current_map().as_slice(), [7, 2, 0]);
}

#[test]
fn next_label_is_the_first_gap_for_every_small_table_and_sparse_outlier() {
    let _trace = crate::tests::trace();
    for mask in u8::MIN..=u8::MAX {
        let table = tracing::info_span!("arrange", mask).in_scope(|| {
            let mut table = LabelTable::new();
            // Include background, a sparse outlier and all subsets of 1..=8
            // in descending order to distinguish first gap from largest ID.
            let ids = (1..=8).rev().filter(|id| mask & (1 << (id - 1)) != 0);
            table.fill_missing([u32::MAX].into_iter().chain(ids).map(LabelId));
            table
                .add_label(0, "Background", DEFAULT_LABEL_COLOR)
                .expect("background");
            table
        });
        let id = tracing::info_span!("act").in_scope(|| table.next_free_id());
        tracing::info_span!("assert").in_scope(|| assert_eq!(id.0, 1 + mask.trailing_ones()));
    }
}
