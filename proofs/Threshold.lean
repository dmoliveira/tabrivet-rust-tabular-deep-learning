import Std

/- A binary threshold sweep starts with no positives. Each candidate adds
   a whole group of equal scores, in descending order. The second component
   identifies the boundary; earlier candidates predict fewer positives. -/
namespace TabRivet

def errorCost (fp fn fpCost fnCost : Nat) := fp * fpCost + fn * fnCost

theorem costFits (fp fn a b : Nat) (rows : fp + fn < 2^64)
    (ha : a < 2^32) (hb : b < 2^32) : errorCost fp fn a b < 2^128 := by
  have le : errorCost fp fn a b ≤ (fp + fn) * 2^32 := by
    rw [Nat.add_mul]
    exact Nat.add_le_add (Nat.mul_le_mul_left fp (Nat.le_of_lt ha))
      (Nat.mul_le_mul_left fn (Nat.le_of_lt hb))
  have h := Nat.mul_lt_mul_of_pos_right rows (show 0 < 2^32 by decide)
  omega

abbrev Candidate := Nat × Nat

def keepBest (old next : Candidate) : Candidate :=
  if next.1 < old.1 then next else old

theorem keepTie (old next : Candidate) (tie : old.1 = next.1) :
    keepBest old next = old := by
  simp [keepBest, tie]

theorem leastCost (start : Candidate) (xs : List Candidate) :
    (xs.foldl keepBest start).1 ≤ start.1 ∧
    ∀ x ∈ xs, (xs.foldl keepBest start).1 ≤ x.1 := by
  induction xs generalizing start with
  | nil => simp
  | cons x xs ih =>
    have h := ih (keepBest start x)
    have bounds : (keepBest start x).1 ≤ start.1 ∧ (keepBest start x).1 ≤ x.1 := by
      unfold keepBest
      split <;> constructor <;> omega
    simp only [List.foldl_cons, List.mem_cons]
    refine ⟨Nat.le_trans h.1 bounds.1, ?_⟩
    intro y hy
    rcases hy with rfl | hy
    · exact Nat.le_trans h.1 bounds.2
    · exact h.2 y hy

end TabRivet

open TabRivet
def main : IO Unit := do
  let counts : List Nat := [0, 1, 2, 7]
  let costs : List Nat := [1, 7, 2^32 - 1]
  for n in counts do
    for p in counts do
      for m in counts do
        for q in counts do
          if n + m > 0 && p + q > 0 then
            for a in costs do
              for b in costs do
                let start := (errorCost 0 (p + q) a b, 0)
                let picks := [(errorCost n q a b, 1), (errorCost (n + m) 0 a b, 2)]
                let best := picks.foldl keepBest start
                IO.println s!"{n} {p} {m} {q} {a} {b} {best.1} {best.2}"
