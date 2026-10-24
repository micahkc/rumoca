//! Cubic Hermite continuous extension over one accepted step (MID-M8).
//!
//! The interpolant matches the step's endpoint values and derivatives, so it
//! is exact at both ends and has local error O(h⁴), above the order of either
//! method it serves.

pub(crate) struct HermiteInterval {
    start_time: f64,
    end_time: f64,
    start: Vec<f64>,
    start_slope: Vec<f64>,
    end: Vec<f64>,
    end_slope: Vec<f64>,
}

impl HermiteInterval {
    pub(crate) fn new(
        start_time: f64,
        end_time: f64,
        start: Vec<f64>,
        start_slope: Vec<f64>,
        end: Vec<f64>,
        end_slope: Vec<f64>,
    ) -> Self {
        Self {
            start_time,
            end_time,
            start,
            start_slope,
            end,
            end_slope,
        }
    }

    pub(crate) fn start_time(&self) -> f64 {
        self.start_time
    }

    pub(crate) fn end_time(&self) -> f64 {
        self.end_time
    }

    /// Write the interpolant at `time` (clamped to the interval) into `out`.
    pub(crate) fn evaluate_into(&self, time: f64, out: &mut [f64]) {
        let step = self.end_time - self.start_time;
        let s = if step > 0.0 {
            ((time - self.start_time) / step).clamp(0.0, 1.0)
        } else {
            1.0
        };
        if s == 0.0 {
            out.copy_from_slice(&self.start);
            return;
        }
        if s == 1.0 {
            out.copy_from_slice(&self.end);
            return;
        }
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        for (index, value) in out.iter_mut().enumerate() {
            *value = h00 * self.start[index]
                + h10 * step * self.start_slope[index]
                + h01 * self.end[index]
                + h11 * step * self.end_slope[index];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reproduces_a_cubic_exactly_and_its_endpoints_bitwise() {
        // y = t^3 - t on [1, 3]: y' = 3t^2 - 1.
        let y = |t: f64| t * t * t - t;
        let dy = |t: f64| 3.0 * t * t - 1.0;
        let interval = HermiteInterval::new(
            1.0,
            3.0,
            vec![y(1.0)],
            vec![dy(1.0)],
            vec![y(3.0)],
            vec![dy(3.0)],
        );
        let mut out = [0.0];
        for t in [1.25, 2.0, 2.9] {
            interval.evaluate_into(t, &mut out);
            assert!((out[0] - y(t)).abs() < 1e-12, "{t}: {}", out[0]);
        }
        interval.evaluate_into(3.0, &mut out);
        assert_eq!(out[0].to_bits(), y(3.0).to_bits());
    }
}
