//! Embedded C-STORE SCP — DICOM Storage Class Provider (PS3.4 §B).
//!
//! # Overview
//!
//! [`StoreScp::start`] binds a TCP listener, spawns an accept thread, and
//! returns a [`StoreScpHandle`]. For every incoming DICOM association the SCP:
//!
//! 1. Parses A-ASSOCIATE-RQ and refuses the association unless it names
//!    `ScpConfig::ae_title`, comes from an allowed calling AE title if a list is
//!    set, and offers a presentation context for an accepted SOP class. The first
//!    offered transfer syntax of each accepted context is used.
//! 2. Sends A-ASSOCIATE-AC.
//! 3. Receives C-STORE-RQ messages; emits each as a [`StoredInstance`] on a
//!    bounded `mpsc::sync_channel`; responds with C-STORE-RSP Success, or with
//!    `0xA700` (refused, out of resources) when the channel cannot take it, or
//!    `0x0122` (SOP class not supported) when the instance's class is not the one
//!    its context was accepted for.
//! 4. Sends A-RELEASE-RP on A-RELEASE-RQ and closes the connection.
//!
//! # Invariants
//!
//! - **Bounded memory**: the internal channel capacity is `ScpConfig::queue_capacity`.
//!   When the consumer falls behind, additional instances are refused with status
//!   `0xA700` and a `tracing::warn` event, so the sender knows to send them again.
//! - **No async contagion**: all I/O uses blocking `std::net::TcpStream` on
//!   dedicated OS threads. The accept loop polls the shutdown flag every
//!   `ACCEPT_POLL_INTERVAL` to support clean termination.
//! - **Send safety**: `StoredInstance` and `ScpConfig` are `Send + Sync`.
//!   `StoreScpHandle` is `Send + !Sync` (contains `mpsc::Receiver`).

mod accept;
mod config;
mod handler;

pub use accept::StoreScp;
pub use config::{ScpConfig, StoreScpHandle, StoredInstance};

#[cfg(test)]
#[path = "../tests_scp.rs"]
mod tests_scp;
