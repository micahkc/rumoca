//! The factored Newton matrix `I - (h/2) J` of the implicit midpoint stage
//! equation (MID-M3, MID-M4).

use nalgebra::{DMatrix, DVector, linalg::LU};

use crate::stepper::{Rhs, StepFailure};

pub(crate) struct NewtonMatrix {
    step: f64,
    lu: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl NewtonMatrix {
    /// Assemble `J` at `(time, state)` one column per Jacobian-vector product,
    /// form `I - (step/2) J`, and factor it.
    pub(crate) fn assemble(
        rhs: &impl Rhs,
        time: f64,
        state: &[f64],
        step: f64,
    ) -> Result<Self, StepFailure> {
        let width = state.len();
        let mut matrix = DMatrix::<f64>::identity(width, width);
        let mut seed = vec![0.0; width];
        let mut column = vec![0.0; width];
        for index in 0..width {
            seed[index] = 1.0;
            rhs.jacobian_vector_product(time, state, &seed, &mut column)?;
            seed[index] = 0.0;
            for (row, value) in column.iter().enumerate() {
                matrix[(row, index)] -= 0.5 * step * value;
            }
        }
        if !matrix.iter().all(|value| value.is_finite()) {
            return Err(StepFailure::LinearAlgebra(
                "the Newton matrix has a non-finite entry".to_owned(),
            ));
        }
        let lu = matrix.lu();
        if !lu.is_invertible() {
            return Err(StepFailure::LinearAlgebra(
                "the Newton matrix I - (h/2) J is singular".to_owned(),
            ));
        }
        Ok(Self { step, lu })
    }

    /// Whether this matrix serves `step`. Grid steps differ from the nominal
    /// step by roundoff of the grid times, which grows with the time
    /// coordinate (about 2e-9 relative at t = 4e5 with h = 0.02); a matrix
    /// within 1e-6 of `step` is still a simplified-Newton matrix, and Newton's
    /// contraction test catches one that is not.
    pub(crate) fn formed_for(&self, step: f64) -> bool {
        (self.step - step).abs() <= 1e-6 * step.abs()
    }

    /// Solve `M x = rhs` in place.
    pub(crate) fn solve_in_place(&self, rhs: &mut [f64]) -> Result<(), StepFailure> {
        let mut vector = DVector::from_column_slice(rhs);
        if !self.lu.solve_mut(&mut vector) {
            return Err(StepFailure::LinearAlgebra(
                "the factored Newton matrix could not solve".to_owned(),
            ));
        }
        rhs.copy_from_slice(vector.as_slice());
        Ok(())
    }
}
