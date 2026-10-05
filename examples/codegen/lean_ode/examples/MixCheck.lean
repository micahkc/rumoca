import Mix
open Mix
def main : IO Unit := do
  IO.println s!"{(rhs 0.0 (#v[0.2, 0.3, 0.4, -1.0] : Vector Float 4) #v[] defaultP).toArray}"
  IO.println s!"{(rhs 0.0 (#v[0.2, 0.3, 0.4, 0.7] : Vector Float 4) #v[] defaultP).toArray}"
