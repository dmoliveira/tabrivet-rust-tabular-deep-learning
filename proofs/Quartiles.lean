import Std

/- Type-7 sample quartiles for robust regression target scaling.
   At probability p/4, interpolate between zero-based indices lo and hi
   with weight rem/4 on hi. -/
namespace TabRivet.Quartiles

def a (n p : Nat) := (n - 1) * p
def lo (n p : Nat) := a n p / 4
def rem (n p : Nat) := a n p % 4
def hi (n p : Nat) := lo n p + (if 0 < rem n p then 1 else 0)

theorem indexBounds (n p : Nat) (positive : 0 < n) (quarter : 1 ≤ p ∧ p ≤ 3) :
    lo n p ≤ hi n p ∧ hi n p < n := by
  have upper := Nat.mul_le_mul_left (n - 1) quarter.2
  unfold hi lo rem a
  split <;> omega

theorem remainderBound (n p : Nat) : rem n p < 4 :=
  Nat.mod_lt _ (by decide)

theorem position (n p : Nat) : 4 * lo n p + rem n p = (n - 1) * p :=
  Nat.div_add_mod (a n p) 4

end TabRivet.Quartiles

open TabRivet.Quartiles

def main : IO Unit := do
  let sizes := (List.range 257).map Nat.succ ++ [1048576, 1048577, 4294967295, 18446744073709551615]
  for n in sizes do
    for p in [1:4] do
      IO.println s!"{n} {p} {lo n p} {hi n p} {rem n p}"
