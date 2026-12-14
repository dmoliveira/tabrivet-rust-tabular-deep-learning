import Std

namespace TabRivet

-- Convert a zero-based position among available items into a catalog ID.
-- Passing a blocked ID opens a gap. Stop at the first gap above the ID.
def expand (i : Nat) : List Nat → Nat
  | [] => i
  | b :: bs => if b ≤ i then expand (i + 1) bs else i

theorem bounds (i : Nat) (bs : List Nat) :
    i ≤ expand i bs ∧ expand i bs ≤ i + bs.length := by
  induction bs generalizing i with
  | nil => simp [expand]
  | cons b bs ih =>
    have := ih (i + 1)
    simp only [expand, List.length_cons]
    split <;> omega

theorem inside (i n : Nat) (bs : List Nat) (ok : i < n - bs.length) :
    expand i bs < n := by
  have := bounds i bs
  omega

theorem avoids (i : Nat) (bs : List Nat) (sorted : bs.Pairwise (· < ·)) :
    expand i bs ∉ bs := by
  induction bs generalizing i with
  | nil => simp
  | cons b bs ih =>
    obtain ⟨later, tail⟩ := List.pairwise_cons.mp sorted
    rw [expand]
    split
    · have := bounds (i + 1) bs
      intro mem
      rcases List.mem_cons.mp mem with eq | rest
      · omega
      · exact ih (i + 1) tail rest
    · intro mem
      rcases List.mem_cons.mp mem with eq | rest
      · omega
      · have := later i rest
        omega

-- Distinct sampled positions remain distinct. Later positions can reuse
-- the prefix already skipped by a previous position.
theorem ordered (i j : Nat) (bs : List Nat) (lt : i < j) :
    expand i bs < expand j bs := by
  induction bs generalizing i j with
  | nil => exact lt
  | cons b bs ih =>
    simp only [expand]
    have := bounds (j + 1) bs
    split <;> split
    · exact ih (i+1) (j+1) (by omega)
    all_goals omega

end TabRivet

def main : IO Unit := do
  for mask in [:1024] do
    let blocked := (List.range 10).filter mask.testBit
    let ids := (List.range (10 - blocked.length)).map fun i => TabRivet.expand i blocked
    IO.println (String.intercalate " " (ids.map toString))
