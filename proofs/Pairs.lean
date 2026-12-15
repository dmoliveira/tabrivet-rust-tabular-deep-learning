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

/- The exhaustive branch advances a cursor instead of dividing by p.
   This is local to one stratum; the next grade restarts at (newPrefix, 0). -/
def advance (p : Nat) (cursor : Nat × Nat) : Nat × Nat :=
  if cursor.2 + 1 = p then (cursor.1 + 1, 0) else (cursor.1, cursor.2 + 1)

theorem grid (p h l : Nat) (hl : l < p) : pair p (p * h + l) = (p + h, l) := by
  have hp : 0 < p := by omega
  simp only [pair, Nat.add_comm (p * h) l, Nat.add_mul_div_left _ _ hp,
    Nat.div_eq_of_lt hl, Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hl]

theorem step (p i : Nat) (hp : 0 < p) : advance p (pair p i) = pair p (i+1) := by
  let h := i / p
  let l := i % p
  have hl : l < p := Nat.mod_lt i hp
  have hi : p * h + l = i := Nat.div_add_mod i p
  rw [← hi, grid p h l hl]
  by_cases wrap : l + 1 = p
  · rw [Nat.add_assoc, wrap, ← Nat.mul_succ]
    simpa [advance, wrap, Nat.add_assoc] using (grid p (h+1) 0 hp).symm
  · rw [Nat.add_assoc, grid p h (l+1) (by omega)]
    simp [advance, wrap]

end TabRivet

def main : IO Unit := do
  for p in [1, 2, 3, 7, 13, 127, 256, 4096, 32768] do
    for w in [1, 2, 5, 128, 32768] do
      for n in [0:15] do
        let offset := (w * p - 1) * n / 14
        let (high, low) := TabRivet.pair p offset
        IO.println s!"{p} {w} {offset} {high} {low}"
