//! The fixed-step plugins (fixed-step integrator proposal) as factories for the common ME host.
//! They run wherever a prepared simulation runs; see `diffsol::integrator_for`.

use rumoca_solver::FixedStepMethod;

use crate::me_backend::IntegratorFactory;

pub(crate) fn integrator_factory(method: FixedStepMethod) -> IntegratorFactory {
    match method {
        FixedStepMethod::ImplicitMidpoint => IntegratorFactory {
            method: "implicit-midpoint",
            build: rumoca_solver_fixed::implicit_midpoint_integrator,
            fixed_step: true,
        },
        FixedStepMethod::Rk4 => IntegratorFactory {
            method: "fixed-rk4",
            build: rumoca_solver_fixed::rk4_integrator,
            fixed_step: true,
        },
    }
}
