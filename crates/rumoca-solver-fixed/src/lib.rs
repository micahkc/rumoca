//! Fixed-step implementations of Rumoca's Model Exchange integrator interface
//! (fixed-step integrator proposal): implicit midpoint, symplectic and exact on quadratic
//! invariants, and classical RK4 as its explicit fixed-step baseline.
//!
//! FMI lifecycle, event handling, trace recording, and session orchestration
//! are owned by the shared simulation host; this crate owns only the numerical
//! methods, their step grid, and their continuous extension.

mod hermite;
mod me_integrator;
mod newton;
mod stepper;

pub use me_integrator::{implicit_midpoint_integrator, rk4_integrator};
