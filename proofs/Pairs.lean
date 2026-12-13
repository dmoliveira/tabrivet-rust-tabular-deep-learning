import Std

/- One stratum pairs `width` equal-grade rows with all `prefix` earlier,
   strictly lower-grade rows in the sorted query. The Rust caller subtracts
   the stratum base before decoding the linear offset. -/
namespace TabRivet

def pair (p offset : Nat) : Nat × Nat :=
  (p + offset / p, offset % p)

theorem inside (p w i : Nat) (hp : 0 < p) (hi : i < w * p) :
    (pair p i).2 < p ∧ p ≤ (pair p i).1 ∧ (pair p i).1 < p + w := by
  have hdiv : i / p < w := (Nat.div_lt_iff_lt_mul hp).mpr hi
  exact ⟨Nat.mod_lt i hp, Nat.le_add_right p (i / p), Nat.add_lt_add_left hdiv p⟩

theorem recover (p i : Nat) : p * ((pair p i).1 - p) + (pair p i).2 = i := by
  simp only [pair, Nat.add_sub_cancel_left]
  exact Nat.div_add_mod i p

theorem distinct (p i j : Nat) (different : i ≠ j) : pair p i ≠ pair p j := by
  intro equal
  apply different
  calc
    i = p * ((pair p i).1 - p) + (pair p i).2 := (recover p i).symm
    _ = p * ((pair p j).1 - p) + (pair p j).2 := by rw [equal]
    _ = j := recover p j

end TabRivet

def main : IO Unit := do
  for p in [1, 2, 3, 7, 13, 127, 256, 4096, 32768] do
    for w in [1, 2, 5, 128, 32768] do
      for n in [0:15] do
        let offset := (w * p - 1) * n / 14
        let (high, low) := TabRivet.pair p offset
        IO.println s!"{p} {offset} {high} {low}"
