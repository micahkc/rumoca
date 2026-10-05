import Pend
open Pend

/-- With no damping (`c = 0`) and no torque (`tau = 0`), the pendulum's energy
`E` is constant along every solution of the generated specification. -/
theorem energy_conserved (p : Params) (u : ℝ → Inputs) (x : ℝ → States) (y : ℝ → Algebraics)
    (hc : p.c = 0) (hu : ∀ t, (u t).tau = 0) (hL : p.L ≠ 0) (h : IsSolution p u x y) :
    ∀ t, HasDerivAt (fun s => (y s).E) 0 t := by
  obtain ⟨dx, hdx⟩ := h
  intro t
  have hE : (fun s => (y s).E) =
      fun s => 0.5 * p.L ^ 2 * (x s).omega ^ 2 + p.g * p.L * (1 - Real.cos (x s).theta) := by
    funext s
    obtain ⟨-, -, -, -, e3⟩ := hdx s
    exact e3
  rw [hE]
  obtain ⟨hθ, hω, e1, e2, -⟩ := hdx t
  have hd := ((hω.pow 2).const_mul (0.5 * p.L ^ 2)).add
    ((hθ.cos.const_sub 1).const_mul (p.g * p.L))
  convert hd using 1
  rw [e1, e2, hc, hu]
  field_simp
  ring
