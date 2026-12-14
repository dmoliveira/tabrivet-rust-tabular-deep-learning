import Std

/- Each row records presence of two different items, regardless of
   amount. The dot product is their count of shared rows. -/
namespace TabRivet

abbrev Rows := List (Bool × Bool)

def support (xs : Rows) (pick : Bool × Bool → Bool) : Nat :=
  (xs.filter pick).length

def shared (xs : Rows) : Nat := support xs (fun r => r.1 && r.2)

theorem supports (xs : Rows) :
    shared xs ≤ support xs Prod.fst ∧ shared xs ≤ support xs Prod.snd := by
  induction xs with
  | nil => simp [shared, support]
  | cons head tail ih =>
    obtain ⟨left, right⟩ := head
    cases left <;> cases right <;> simp [shared, support] at * <;> omega

-- For a retained pair, the denominator is positive and its squared
-- cosine lies in [0, 1]. This is an integer statement before rounding.
theorem cosineBound (xs : Rows) (minimum : Nat)
    (positive : 0 < minimum) (keep : minimum ≤ shared xs) :
    0 < support xs Prod.fst * support xs Prod.snd ∧
    shared xs * shared xs ≤ support xs Prod.fst * support xs Prod.snd := by
  obtain ⟨left, right⟩ := supports xs
  exact ⟨Nat.mul_pos (by omega) (by omega), Nat.mul_le_mul left right⟩

end TabRivet

open TabRivet

def main : IO Unit := do
  for a in [:16] do
    for b in [:16] do
      let xs : Rows := (List.range 4).map (fun i => (a.testBit i, b.testBit i))
      IO.println s!"{a} {b} {support xs Prod.fst} {support xs Prod.snd} {shared xs}"
