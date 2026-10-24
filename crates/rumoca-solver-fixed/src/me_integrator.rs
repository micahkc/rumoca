//! The fixed-step methods behind the solver-neutral FMI ME plugin contract
//! (MID-M1). The step is the setup's step hint, which the simulation layer
//! sets from the requested fixed step; there is no default.

use rumoca_solver::fmi_me::{
    MeAdvanceRequest, MeContinuousPoint, MeDerivativeHandle, MeIntegrationError,
    MeIntegratorBackend, MeNumericalFailure, MeNumericalSetup, MeStepCandidate,
    accepted_interval_contains, note_newton_matrix_setups,
};

use crate::stepper::{FixedStepper, Method, Rhs, StepFailure};

const CONTINUOUS_EXTENSION_ORDER: u32 = 3;

/// Build the implicit midpoint plugin (fixed-step integrator proposal).
#[must_use]
pub fn implicit_midpoint_integrator(
    setup: MeNumericalSetup,
) -> Box<dyn MeIntegratorBackend + 'static> {
    Box::new(FixedStepIntegrator::new(Method::ImplicitMidpoint, setup))
}

/// Build the classical fixed-step RK4 plugin, implicit midpoint's explicit
/// baseline at equal step count.
#[must_use]
pub fn rk4_integrator(setup: MeNumericalSetup) -> Box<dyn MeIntegratorBackend + 'static> {
    Box::new(FixedStepIntegrator::new(Method::Rk4, setup))
}

struct FixedStepIntegrator {
    method: Method,
    setup_step: Option<f64>,
    stepper: FixedStepper,
    derivatives: Option<MeDerivativeHandle>,
}

impl FixedStepIntegrator {
    fn new(method: Method, setup: MeNumericalSetup) -> Self {
        let absolute = setup.absolute_tolerance();
        let absolute_tolerances = setup
            .state_nominals()
            .iter()
            .map(|nominal| (absolute * nominal).clamp(f64::MIN_POSITIVE, f64::MAX))
            .collect();
        let setup_step = setup
            .initial_step_hint()
            .filter(|step| step.is_finite() && *step > 0.0);
        Self {
            method,
            setup_step,
            stepper: FixedStepper::new(
                method,
                setup_step.unwrap_or(f64::NAN),
                setup.relative_tolerance(),
                absolute_tolerances,
            ),
            derivatives: None,
        }
    }

    fn error(&self, category: MeNumericalFailure, detail: impl Into<String>) -> MeIntegrationError {
        MeIntegrationError::numerical(self.method.label(), category, detail)
    }

    /// The typed error for a failed step: the host's latched cause when the
    /// model refused an evaluation, else the method's own failure.
    fn step_error(&self, failure: StepFailure, request: &MeAdvanceRequest) -> MeIntegrationError {
        let handle = self.derivatives.as_ref();
        if handle.is_some_and(MeDerivativeHandle::take_discard) {
            return MeIntegrationError::ComponentDiscard {
                time: request.current().time(),
            };
        }
        if handle.is_some_and(MeDerivativeHandle::has_failed) {
            return MeIntegrationError::DerivativeRefused;
        }
        match failure {
            StepFailure::Model => MeIntegrationError::DerivativeRefused,
            StepFailure::NewtonDiverged { time } => self.error(
                MeNumericalFailure::AdvanceExhausted,
                format!("Newton did not converge on the midpoint stage at t={time}"),
            ),
            StepFailure::LinearAlgebra(detail) => {
                self.error(MeNumericalFailure::LinearAlgebra, detail)
            }
            StepFailure::NonFinite { time } => self.error(
                MeNumericalFailure::AdvanceExhausted,
                format!("the step ending at t={time} is not finite"),
            ),
            StepFailure::NoProgress { from_time, to_time } => {
                MeIntegrationError::StepSizeUnderflow {
                    method: self.method.label(),
                    from_time,
                    to_time,
                }
            }
        }
    }
}

/// The retained handle as the stepper's right-hand side. A refused call is
/// latched by the handle; the stepper only learns that it failed.
impl Rhs for MeDerivativeHandle {
    fn derivatives(&self, time: f64, state: &[f64], out: &mut [f64]) -> Result<(), StepFailure> {
        self.derivatives_into(time, state, out);
        if self.has_failed() || !out.iter().all(|value| value.is_finite()) {
            return Err(StepFailure::Model);
        }
        Ok(())
    }

    fn jacobian_vector_product(
        &self,
        time: f64,
        state: &[f64],
        seed: &[f64],
        out: &mut [f64],
    ) -> Result<(), StepFailure> {
        self.directional_derivative_into(time, state, seed, out);
        if self.has_failed() || !out.iter().all(|value| value.is_finite()) {
            return Err(StepFailure::Model);
        }
        Ok(())
    }

    fn note_newton_matrix(&self) {
        note_newton_matrix_setups(1);
    }
}

impl MeIntegratorBackend for FixedStepIntegrator {
    fn continuous_extension_order(&self) -> Option<u32> {
        Some(CONTINUOUS_EXTENSION_ORDER)
    }

    fn initialize(
        &mut self,
        point: &MeContinuousPoint,
        derivatives: MeDerivativeHandle,
    ) -> Result<(), MeIntegrationError> {
        if self.setup_step.is_none() {
            return Err(self.error(
                MeNumericalFailure::Construction,
                "a fixed-step method needs a positive step (--fixed-step or \
                 __rumoca(Solver(FixedStep = ...)))",
            ));
        }
        if derivatives.state_count() != point.width() || self.stepper.width() != point.width() {
            return Err(self.error(
                MeNumericalFailure::Construction,
                "numerical setup, derivative source, and component state widths differ",
            ));
        }
        self.derivatives = Some(derivatives);
        self.stepper.restart(point.time());
        Ok(())
    }

    fn advance(
        &mut self,
        request: &MeAdvanceRequest,
    ) -> Result<MeStepCandidate, MeIntegrationError> {
        let derivatives = self.derivatives.as_ref().ok_or_else(|| {
            self.error(
                MeNumericalFailure::Construction,
                "the host has not initialized the derivative capability",
            )
        })?;
        let current = request.current();
        match self.stepper.advance(
            derivatives,
            current.time(),
            current.states(),
            request.latest_accepted_time(),
        ) {
            Ok((time, states)) => Ok(MeStepCandidate::new(
                time,
                states,
                CONTINUOUS_EXTENSION_ORDER,
            )),
            Err(failure) => Err(self.step_error(failure, request)),
        }
    }

    fn sample(&self, time: f64, states: &mut [f64]) -> Result<(), MeIntegrationError> {
        let interval = self.stepper.interval().ok_or_else(|| {
            self.error(
                MeNumericalFailure::Interpolation,
                "no accepted interval is available",
            )
        })?;
        if states.len() != self.stepper.width() {
            return Err(self.error(
                MeNumericalFailure::Interpolation,
                "the sampler output width differs from the initialized component width",
            ));
        }
        if !accepted_interval_contains(interval.start_time(), interval.end_time(), time) {
            return Err(self.error(
                MeNumericalFailure::Interpolation,
                format!(
                    "sample time {time} lies outside [{}, {}]",
                    interval.start_time(),
                    interval.end_time()
                ),
            ));
        }
        interval.evaluate_into(time, states);
        Ok(())
    }

    fn truncate_reset(&mut self, point: &MeContinuousPoint) -> Result<(), MeIntegrationError> {
        if point.width() != self.stepper.width() {
            return Err(self.error(
                MeNumericalFailure::Reset,
                "the reset point width differs from the initialized component width",
            ));
        }
        self.stepper.restart(point.time());
        Ok(())
    }
}
