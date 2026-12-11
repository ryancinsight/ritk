//! One idle capture through Métis' retained-frame driver, without an OS window.

use super::NativeViewerSession;
use metis_platform::native::{run_application_loop, NativeSurfaceDriver, WindowEvent};
use metis_platform::{Framebuffer, Rect};
use std::{io, time::Duration};

#[derive(Default)]
struct CaptureSurface {
    delivered_idle: bool,
}

impl NativeSurfaceDriver for CaptureSurface {
    fn wait_events(&mut self, _timeout: Duration) -> io::Result<Vec<WindowEvent>> {
        if self.delivered_idle {
            return Err(io::Error::other("offscreen capture did not finish on idle"));
        }
        self.delivered_idle = true;
        Ok(Vec::new())
    }

    fn present(&mut self, _framebuffer: &Framebuffer) -> io::Result<()> {
        // The session owns the complete retained frame and records it at exit.
        Ok(())
    }

    fn present_region(&mut self, _framebuffer: &Framebuffer, _region: Rect) -> io::Result<()> {
        Ok(())
    }

    fn close(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn run(session: NativeViewerSession) -> anyhow::Result<()> {
    run_application_loop(CaptureSurface::default(), session, Duration::ZERO)
        .map_err(|error| anyhow::anyhow!("Métis offscreen capture failed: {error}"))
}
