//! Label history through the shared host dispatcher.
use super::super::test_volume;
use super::{apply_app_event, viewport, SnapApp};
use crate::presentation::{PointerButton, PresentationEvent, PresentationModifiers};
use crate::tools::kind::ToolKind;

#[test]
fn sparse_history_coalesces_drag_and_ends_on_focus_loss() {
    let _trace = crate::tests::trace();
    let mut app = tracing::info_span!("arrange").in_scope(|| {
        let mut app = SnapApp::default();
        app.loaded = Some(test_volume([1, 1, 12]));
        app.assign_pointer_tool(PointerButton::Right, ToolKind::LabelPaint)
            .expect("right button can be remapped");
        app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
        app
    });
    let viewport = viewport([12, 1]);
    let button = PointerButton::Right;
    let press = |x| PresentationEvent::PointerDown {
        x,
        y: 0.5,
        button,
        modifiers: PresentationModifiers::NONE,
    };
    let act = tracing::info_span!("act").entered();
    for event in [
        press(0.5),
        PresentationEvent::PointerMove { x: 5.5, y: 0.5 },
        PresentationEvent::PointerMove { x: 5.5, y: 0.5 },
        PresentationEvent::PointerUp {
            x: 10.5,
            y: 0.5,
            button,
        },
        press(11.5),
        PresentationEvent::FocusLost,
        PresentationEvent::FocusGained,
        press(7.5),
        PresentationEvent::PointerCancel {
            x: 7.5,
            y: 0.5,
            button,
        },
    ] {
        apply_app_event(&mut app, &viewport, event);
    }
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let editor = app.label_editor.as_mut().expect("painted labels");
    let after_focus_loss = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1];
    assert_eq!(editor.history_depth(), 1 + 3);
    assert_eq!(editor.current_map().label_at([0, 0, 7]), 1);
    assert!(editor.undo());
    assert_eq!(editor.current_map().as_slice(), after_focus_loss);
    assert!(editor.undo());
    assert_eq!(
        editor.current_map().as_slice(),
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
    );
    assert!(editor.undo());
    assert_eq!(editor.current_map().as_slice(), [0; 12]);
    assert!(editor.redo() && editor.redo());
    assert_eq!(editor.current_map().as_slice(), after_focus_loss);
}
