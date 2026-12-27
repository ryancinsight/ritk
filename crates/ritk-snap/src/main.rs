//! AsterSlice binary entry point.
//!
//! Launches AsterSlice with the selected desktop host.

#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
mod windows_console;

// Mnemosyne as the process-wide allocator. Not applicable on WASM where
// the runtime provides its own allocator.
#[cfg(not(target_arch = "wasm32"))]
use mnemosyne::Mnemosyne;

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static ALLOC: Mnemosyne = Mnemosyne;

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

#[cfg(not(target_arch = "wasm32"))]
use std::io::Write;

#[cfg(not(target_arch = "wasm32"))]
use clap::Parser;

#[cfg(not(target_arch = "wasm32"))]
mod browser_trace;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum CliNativeLayout {
    Orthogonal,
    OrthogonalWithMip,
    OrthogonalWithMinip,
    OrthogonalWithAverage,
    OrthogonalWithVr,
    Responsive,
}

#[cfg(not(target_arch = "wasm32"))]
impl CliNativeLayout {
    const fn fixed_mode(self) -> Option<ritk_snap::NativePresentationMode> {
        match self {
            Self::Orthogonal => Some(ritk_snap::NativePresentationMode::Orthogonal),
            Self::OrthogonalWithMip => Some(ritk_snap::NativePresentationMode::OrthogonalWithMip),
            Self::OrthogonalWithMinip => {
                Some(ritk_snap::NativePresentationMode::OrthogonalWithMinip)
            }
            Self::OrthogonalWithAverage => {
                Some(ritk_snap::NativePresentationMode::OrthogonalWithAverage)
            }
            Self::OrthogonalWithVr => Some(ritk_snap::NativePresentationMode::OrthogonalWithVr),
            Self::Responsive => None,
        }
    }
}

/// AsterSlice medical-image viewer.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Parser)]
#[command(name = "asterslice", bin_name = "asterslice", author, version, about)]
struct Args {
    /// Open a diagnostic console or reuse the terminal that launched AsterSlice.
    #[cfg(windows)]
    #[arg(long)]
    console: bool,
    /// Export the reconstructed DICOM series under an existing folder. Retains identifiers.
    #[arg(long, value_name="PARENT", requires="initial_path", conflicts_with_all=["review","study_plan","capture","comparison_series_uid","validate_browser_trace","metis_native","native_presentation_mode"])]
    export_corrected: Option<PathBuf>,
    /// Set a review point, display window and optional labels, tracts and PET overlays from JSON.
    #[arg(long, requires="initial_path", conflicts_with_all=["study_plan","native_presentation_mode","comparison_series_uid","validate_browser_trace","capture_application"])]
    review: Option<PathBuf>,
    /// Execute an explicit local study plan using the AsterSlice viewer pipeline.
    #[arg(long, requires="initial_path", conflicts_with_all=["initial_series_uid","capture","comparison_series_uid","validate_browser_trace","native_presentation_mode"])]
    study_plan: Option<PathBuf>,
    /// Optional DICOM folder or medical image file loaded at startup.
    #[arg(value_name = "PATH")]
    initial_path: Option<PathBuf>,
    /// Select one SeriesInstanceUID after discovering the startup DICOM input.
    #[arg(
        long = "series-instance-uid",
        value_name = "UID",
        requires = "initial_path"
    )]
    initial_series_uid: Option<String>,
    /// Load a second series into the side-by-side comparison panel.
    #[arg(
        long = "compare-series-instance-uid",
        value_name = "UID",
        requires_all = ["initial_path", "initial_series_uid"]
    )]
    comparison_series_uid: Option<String>,
    /// Add a 50% fusion pane for spatially aligned DICOM series. No registration is performed.
    #[arg(long, requires = "comparison_series_uid")]
    fusion: bool,
    /// Save the rendered application frame as PNG and exit.
    #[arg(long, value_name = "PNG")]
    capture: Option<PathBuf>,
    /// Include the bounded RITK application overlay in a Métis capture.
    #[arg(long, requires = "capture")]
    capture_application: bool,
    /// Use the Métis native host (default on Windows, macOS and Linux). Without PATH, open an
    /// empty viewer. Choose File > Open Study or press Ctrl+O to add images.
    #[arg(long)]
    metis_native: bool,

    /// Select the native Métis framebuffer layout.
    #[arg(long = "metis-native-layout", value_enum, default_value = "orthogonal")]
    native_presentation_mode: CliNativeLayout,
    /// Validate a RITK-owned semantic canvas trace and exit.
    #[arg(
        long,
        value_name = "JSON",
        conflicts_with_all = [
            "initial_path",
            "initial_series_uid",
            "comparison_series_uid",
            "capture",
            "metis_native"
        ]
    )]
    validate_browser_trace: Option<PathBuf>,
    /// Canvas identifiers in axial, coronal, sagittal order.
    #[arg(
        long = "canvas-id",
        value_name = "ID",
        action = clap::ArgAction::Append,
        requires = "validate_browser_trace"
    )]
    canvas_ids: Vec<String>,
    /// Require focused ArrowDown keydown/keyup evidence for every canvas.
    #[arg(
        long,
        requires = "validate_browser_trace",
        conflicts_with = "require_cine_rate"
    )]
    require_keyboard: bool,
    /// Require focused Equal/`data-ritk-cine-fps` rate evidence for every canvas.
    #[arg(
        long,
        requires = "validate_browser_trace",
        conflicts_with = "require_keyboard"
    )]
    require_cine_rate: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> anyhow::Result<()> {
    #[cfg(windows)]
    windows_console::install_panic_reporter();
    let args = Args::try_parse().unwrap_or_else(|error| {
        #[cfg(windows)]
        windows_console::show_if_detached(&error.to_string(), error.use_stderr());
        error.exit()
    });
    let result = run(args);
    #[cfg(windows)]
    if let Err(error) = &result {
        windows_console::show_if_detached(&format!("{error:#}"), true);
    }
    result
}

#[cfg(not(target_arch = "wasm32"))]
fn run(args: Args) -> anyhow::Result<()> {
    #[cfg(windows)]
    if args.console {
        windows_console::enable_diagnostics()?;
    }
    if let Some(parent) = args.export_corrected {
        use ritk_snap::dicom::loader::{load_volume_from_path, load_volume_from_series_uid};
        let path = args
            .initial_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("image required"))?;
        let volume = match args.initial_series_uid.as_deref() {
            Some(uid) => load_volume_from_series_uid(path, uid)?,
            None => load_volume_from_path(path)?,
        };
        let output = volume.export_corrected_series(&parent)?;
        writeln!(std::io::stdout().lock(), "{}", output.display())?;
        return Ok(());
    }
    if let Some(settings) = args.review {
        return ritk_snap::presentation::run_review(
            args.initial_path
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("image required"))?,
            args.initial_series_uid.as_deref(),
            &settings,
            args.capture.as_deref(),
        );
    }
    if let Some(plan) = args.study_plan {
        return ritk_snap::presentation::run_study_plan(
            args.initial_path
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("study directory required"))?,
            &plan,
        );
    }
    if let Some(path) = args.validate_browser_trace {
        let input_mode = if args.require_keyboard {
            browser_trace::TraceInputMode::PointerWheelKeyboard(
                browser_trace::KeyboardTraceKind::Navigation,
            )
        } else if args.require_cine_rate {
            browser_trace::TraceInputMode::PointerWheelKeyboard(
                browser_trace::KeyboardTraceKind::CineRate,
            )
        } else {
            browser_trace::TraceInputMode::PointerWheel
        };
        let report = browser_trace::validate_file(&path, &args.canvas_ids, input_mode)?;
        let mut stdout = std::io::stdout().lock();
        writeln!(stdout, "{report}")?;
        return Ok(());
    }

    let metis_native = args.metis_native || ritk_snap::AppLaunchOptions::default().metis_native;
    if args.capture_application && !metis_native {
        anyhow::bail!("--capture-application requires the Métis native shell");
    }
    if !matches!(args.native_presentation_mode, CliNativeLayout::Orthogonal) && !metis_native {
        anyhow::bail!("native presentation layout requires the Métis native shell");
    }
    if let Some(comparison_series_uid) = args.comparison_series_uid {
        if !metis_native {
            anyhow::bail!("series comparison requires the Métis native shell");
        }
        if matches!(args.native_presentation_mode, CliNativeLayout::Responsive) {
            anyhow::bail!("series comparison currently requires a fixed native layout");
        }
        let launch = if args.fusion {
            ritk_snap::presentation::run_native_fusion_viewer
        } else {
            ritk_snap::run_app_with_series_comparison
        };
        return launch(
            ritk_snap::AppLaunchOptions {
                initial_path: args.initial_path,
                initial_series_uid: args.initial_series_uid,
                capture: args.capture,
                capture_application: args.capture_application,
                metis_native,
                native_presentation_mode: args
                    .native_presentation_mode
                    .fixed_mode()
                    .ok_or_else(|| anyhow::anyhow!("comparison layout did not resolve"))?,
            },
            comparison_series_uid,
        );
    }
    if matches!(args.native_presentation_mode, CliNativeLayout::Responsive) {
        return ritk_snap::run_responsive_native_app_with_options(ritk_snap::AppLaunchOptions {
            initial_path: args.initial_path,
            initial_series_uid: args.initial_series_uid,
            capture: args.capture,
            capture_application: args.capture_application,
            metis_native,
            native_presentation_mode: ritk_snap::NativePresentationMode::Orthogonal,
        });
    }
    let Some(native_presentation_mode) = args.native_presentation_mode.fixed_mode() else {
        anyhow::bail!("responsive layout selection did not resolve to a fixed mode");
    };
    ritk_snap::run_app_with_options(ritk_snap::AppLaunchOptions {
        initial_path: args.initial_path,
        initial_series_uid: args.initial_series_uid,
        capture: args.capture,
        capture_application: args.capture_application,
        metis_native,
        native_presentation_mode,
    })
}

#[cfg(all(not(target_arch = "wasm32"), test))]
mod tests {
    use super::Args;
    use clap::{CommandFactory, Parser};

    #[test]
    fn command_identity_matches_the_executable() {
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../metis.json")).expect("desktop manifest");
        assert_eq!(manifest["version"], env!("CARGO_PKG_VERSION"));
        let mut command = Args::command();
        command
            .try_get_matches_from_mut(["C:/build/asterslice.exe"])
            .expect("parse the Windows executable path");
        assert_eq!(
            command.render_usage().to_string(),
            "Usage: asterslice [OPTIONS] [PATH]"
        );
        let version = Args::try_parse_from(["C:/build/asterslice.exe", "--version"])
            .expect_err("version output exits argument parsing");
        assert_eq!(version.kind(), clap::error::ErrorKind::DisplayVersion);
        assert_eq!(
            version.to_string(),
            concat!("asterslice ", env!("CARGO_PKG_VERSION"), "\n")
        );
    }

    #[test]
    fn comparison_arguments_require_a_study_and_primary_series() {
        let args = Args::try_parse_from([
            "asterslice",
            "study",
            "--series-instance-uid",
            "2.25.1",
            "--compare-series-instance-uid",
            "2.25.2",
        ])
        .expect("parse the two-series launch");
        assert_eq!(args.initial_series_uid.as_deref(), Some("2.25.1"));
        assert_eq!(args.comparison_series_uid.as_deref(), Some("2.25.2"));
        assert!(!args.fusion);
        let error = Args::try_parse_from(["asterslice", "study", "--fusion"])
            .expect_err("fusion requires two selected series");
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );

        let error = Args::try_parse_from([
            "asterslice",
            "study",
            "--compare-series-instance-uid",
            "2.25.2",
        ])
        .expect_err("comparison requires a primary series");
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::MissingRequiredArgument
        );
    }
}

#[cfg(target_arch = "wasm32")]
fn main() -> anyhow::Result<()> {
    anyhow::bail!(
        "asterslice binary is native-only on wasm32; use ritk_snap::start_web or start_web_canvas from JavaScript"
    )
}
