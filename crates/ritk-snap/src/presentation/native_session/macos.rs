//! AppKit main-thread surface for the locked Métis retained application loop.
//! Input and swap-chain translation follow Métis desktop c8692b9. The locked
//! PAL exports the driver contract, but only ships a concrete Windows surface.
use super::NativeViewerSession;
use metis_platform::{
    native::{run_application_loop, NativeSurfaceDriver, WindowEvent},
    Framebuffer, Rect,
};
use std::{io, time::Duration};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent as Event,
    event_loop::{ActiveEventLoop, EventLoop},
    platform::pump_events::{EventLoopExtPumpEvents, PumpStatus},
    window::{Window, WindowId},
};
mod input;
mod pixels;

#[derive(Default)]
struct Host {
    display: Option<pixels::Display>,
    input: input::Input,
    failure: Option<io::Error>,
}
impl Host {
    fn create(&mut self, event_loop: &ActiveEventLoop) -> io::Result<()> {
        let attributes = Window::default_attributes()
            .with_title(crate::app::PRODUCT_NAME)
            .with_inner_size(LogicalSize::new(
                super::INITIAL_WIDTH,
                super::INITIAL_HEIGHT,
            ));
        let window = event_loop
            .create_window(attributes)
            .map_err(io::Error::other)?;
        window.set_ime_allowed(true);
        self.input.scale(window.scale_factor())?;
        let size = window.inner_size();
        self.input.push(WindowEvent::Resized {
            width: size.width,
            height: size.height,
        })?;
        self.display = Some(pixels::Display::new(window)?);
        Ok(())
    }
}
impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.display.is_none() && self.failure.is_none() {
            self.failure = self.create(events).err();
        }
    }
    fn window_event(&mut self, _: &ActiveEventLoop, id: WindowId, event: Event) {
        let Some(display) = self.display.as_mut() else {
            return;
        };
        if self.failure.is_some() || display.window.id() != id {
            return;
        }
        self.failure = match event {
            Event::RedrawRequested => display.draw(),
            Event::Destroyed => {
                self.display = None;
                self.input.push(WindowEvent::Destroyed)
            }
            event => self.input.event(event),
        }
        .err();
    }
}
struct Surface {
    host: Host,
    events: EventLoop<()>,
}
impl Surface {
    fn pump(&mut self, wait: Duration) -> io::Result<()> {
        let result = self.events.pump_app_events(Some(wait), &mut self.host);
        if let Some(e) = self.host.failure.take() {
            return Err(e);
        }
        if let PumpStatus::Exit(code) = result {
            if code != 0 {
                return Err(io::Error::other(format!("AppKit exit {code}")));
            }
            if self.host.display.take().is_some() {
                self.host.input.push(WindowEvent::Destroyed)?;
            }
        }
        Ok(())
    }
    fn paint(&mut self, frame: &Framebuffer, region: Option<Rect>) -> io::Result<()> {
        let display = self
            .host
            .display
            .as_mut()
            .ok_or_else(|| io::Error::other("no live AppKit window"))?;
        display.pixels.update(frame, region)?;
        display.draw()
    }
}
impl NativeSurfaceDriver for Surface {
    fn wait_events(&mut self, wait: Duration) -> io::Result<Vec<WindowEvent>> {
        self.pump(if self.host.input.events.is_empty() {
            wait
        } else {
            Duration::ZERO
        })?;
        Ok(std::mem::take(&mut self.host.input.events))
    }
    fn present(&mut self, frame: &Framebuffer) -> io::Result<()> {
        self.paint(frame, None)
    }
    fn present_region(&mut self, frame: &Framebuffer, region: Rect) -> io::Result<()> {
        self.paint(frame, Some(region))
    }
    fn close(&mut self) -> io::Result<()> {
        drop(self.host.display.take());
        Ok(())
    }
}

pub(super) fn run(session: NativeViewerSession) -> anyhow::Result<()> {
    let mut driver = Surface {
        host: Host::default(),
        events: EventLoop::new().map_err(|e| anyhow::anyhow!("{e}"))?,
    };
    driver.pump(Duration::ZERO)?;
    anyhow::ensure!(
        driver.host.display.is_some(),
        "AppKit window creation failed"
    );
    run_application_loop(driver, session, Duration::from_millis(16))
        .map_err(|e| anyhow::anyhow!("Métis desktop: {e}"))
}
