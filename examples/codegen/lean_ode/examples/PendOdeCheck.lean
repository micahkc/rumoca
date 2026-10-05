import PendOde
open PendOde
-- Expected (scipy reference): rhs = [-0.3, -4.473165], x(10) = [0.275450, 0.371591]
def main : IO Unit := do
  let x : Vector Float 2 := #v[0.5, -0.3]
  let u : Vector Float 1 := #v[0.2]
  IO.println s!"rhs = {(rhs 0.0 x u defaultP).toArray}"
  let mut s := (defaultX : Vector Float 2)
  for i in [0:1000] do
    s := rk4Step (i.toFloat * 0.01) 0.01 s #v[0.0] defaultP
  IO.println s!"x(10) = {s.toArray}"
