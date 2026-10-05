import PendOde
open PendOde Rumoca
/-- Kinematics hold for every scalar model (Float, ℝ, intervals, ...). -/
theorem dtheta_eq_omega {α : Type} [Scalar α] (t : α) (x : Vector α 2) (u : Vector α 1) (p : Vector α 3) :
    (rhs t x u p)[0] = x[1] := by
  simp [rhs]
