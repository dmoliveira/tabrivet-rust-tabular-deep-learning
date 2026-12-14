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

-- Packed association counts store columns 0..i of each row i.
def start (n : Nat) : Nat := n * (n + 1) / 2

theorem next (n : Nat) : start (n + 1) = start n + (n + 1) := by
  unfold start
  rw [Nat.add_mul, Nat.mul_succ n (n + 1), Nat.one_mul]
  omega

-- Distinct rows cannot alias, and taking j = width bounds every slot.
theorem before (i col j : Nat) (inside : col ≤ i) (earlier : i < j) :
    start i + col < start j := by
  have h := Nat.mul_le_mul earlier (Nat.succ_le_succ earlier)
  have le : start (i + 1) ≤ start j := Nat.div_le_div_right h
  rw [next] at le
  omega

end TabRivet

open TabRivet

def main (args : List String) : IO Unit := do
  if args == ["packed"] then
    for width in [1, 2, 3, 8, 128, 294, 4096, 65536, 2147483647] do
      for row in [0, width / 2, width - 1] do
        for col in [0, row / 2, row] do
          IO.println s!"{width} {row} {col} {start row + col} {start width * 4}"
    return
  for a in [:16] do
    for b in [:16] do
      let xs : Rows := (List.range 4).map (fun i => (a.testBit i, b.testBit i))
      IO.println s!"{a} {b} {support xs Prod.fst} {support xs Prod.snd} {shared xs}"
