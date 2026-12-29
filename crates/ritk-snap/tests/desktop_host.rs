//! Public launch policy and genuine missing-display rejection.
#![cfg(any(windows, target_os = "macos", target_os = "linux"))]

use tracing::info_span;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    )
}

#[test]
fn ordinary_desktop_uses_metis_and_does_not_request_capture() {
    let _trace = trace();
    let _session = info_span!("arrange", os = std::env::consts::OS).entered();
    let options = info_span!("act").in_scope(ritk_snap::AppLaunchOptions::default);
    let _assert = info_span!("assert").entered();
    assert!(options.metis_native);
    assert!(options.capture.is_none());
    assert!(options.initial_path.is_none());
    let help = std::process::Command::new(env!("CARGO_BIN_EXE_asterslice"))
        .arg("--help")
        .output()
        .expect("CLI help");
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("Linux"));
}

#[cfg(target_os = "linux")]
#[test]
fn missing_display_rejects_ordinary_startup_with_a_display_diagnostic() {
    let _trace = trace();
    let mut cli = info_span!("arrange").in_scope(|| {
        let mut cli = std::process::Command::new(env!("CARGO_BIN_EXE_asterslice"));
        for key in [
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "WAYLAND_SOCKET",
            "XDG_RUNTIME_DIR",
        ] {
            cli.env_remove(key);
        }
        cli
    });
    let output = info_span!("act").in_scope(|| cli.output().expect("ordinary launch"));
    let _assert = info_span!("assert").entered();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(
        message.contains("X11") && message.contains("Wayland"),
        "{message}"
    );
    assert!(!message.contains("capture destination"));
}
