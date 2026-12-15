import Std

namespace TabRivet.Ensemble

-- One row or Brier coordinate, in common units. Keep the factor of nine
-- even when the prediction sum is not divisible by three.
def meanError9 (a b c y : Int) := (a + b + c - 3 * y) ^ 2

def disagreement (a b c : Int) := (a - b) ^ 2 + (a - c) ^ 2 + (b - c) ^ 2

theorem squaredError (a b c y : Int) :
    meanError9 a b c y + disagreement a b c =
      3 * ((a - y) ^ 2 + (b - y) ^ 2 + (c - y) ^ 2) := by
  unfold meanError9 disagreement
  grind

-- Seeds 42, 7, 123 predict -1, 1, 2 at target -2. The mean loses 64/9 vs 1.
example : meanError9 (-1) 1 2 (-2) > 9 * ((-1 : Int) - (-2)) ^ 2 := by
  decide

-- One triple per class, with common positive denominator D.
abbrev ClassMass := Nat × Nat × Nat

def numerator (p : ClassMass) := p.1 + p.2.1 + p.2.2

theorem mass (cs : List ClassMass) (D : Nat)
    (h42 : (cs.map (·.1)).sum = D)
    (h7 : (cs.map (·.2.1)).sum = D)
    (h123 : (cs.map (·.2.2)).sum = D) :
    (cs.map numerator).sum = 3 * D := by
  have total : (cs.map numerator).sum =
      (cs.map (·.1)).sum + (cs.map (·.2.1)).sum + (cs.map (·.2.2)).sum := by
    clear h42 h7 h123
    induction cs with
    | nil => rfl
    | cons p ps ih =>
      simp only [List.map_cons, List.sum_cons, ih, numerator]
      omega
  rw [total, h42, h7, h123]
  omega

end TabRivet.Ensemble

open TabRivet.Ensemble

-- Columns: seed42 seed7 seed123 target 9×(mean prediction − target)² disagreement.
def main : IO Unit := do
  for (a, b, c, y) in ([(-1, 1, 2, -2), (-3, 1, 5, 1), (2, 2, 2, 0)] :
      List (Int × Int × Int × Int)) do
    IO.println s!"{a} {b} {c} {y} {meanError9 a b c y} {disagreement a b c}"
