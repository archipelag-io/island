//! Security hardening modules for the Island software.
//!
//! This module provides:
//! - TLS pinning for coordinator/NATS connections
//! - Registry allowlists for container images
//! - Container signature verification (cosign)
//!
//! Container sandboxing (Docker's default seccomp profile, dropped
//! capabilities, limits) lives in `docker::container_host_config`.

pub mod registry;
pub mod signing;
pub mod tls;

pub use signing::SigningConfig;
