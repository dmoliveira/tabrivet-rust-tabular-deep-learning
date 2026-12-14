import Std

namespace TabRivet.Shuffle

-- Each pair contains the original row and that row after replacement.
-- A row scorer is independent of batch size, position and other rows.
variable {Row Score : Type} [DecidableEq Row] (score : Row → Score)

def compact : List (Row × Row) → List Score
  | [] => []
  | (a, b) :: xs =>
      if a = b then compact xs else score b :: compact xs

def restore : List (Row × Row) → List Score → List Score
  | [], _ => []
  | (a, b) :: xs, fresh =>
      if a = b then score a :: restore xs fresh
      else match fresh with
        | [] => []
        | y :: ys => y :: restore xs ys

theorem bounded (xs : List (Row × Row)) :
    (compact score xs).length ≤ xs.length := by
  induction xs with
  | nil => simp [compact]
  | cons pair xs ih =>
    rcases pair with ⟨a, b⟩
    simp only [compact, List.length_cons]
    split
    · exact Nat.le.step ih
    · exact Nat.succ_le_succ ih

-- Equality of the entire list, not just the multiset: ties are broken by
-- position. No assumption about uniqueness of rows or scores is needed.
theorem full (xs : List (Row × Row)) :
    restore score xs (compact score xs) = xs.map (fun p => score p.2) := by
  induction xs with
  | nil => rfl
  | cons pair xs ih =>
    rcases pair with ⟨a, b⟩
    by_cases same : a = b <;> simp [compact, restore, same, ih]

-- If every candidate has the same selected channels as the first one,
-- any within-query donor leaves the entire ordered score function intact.
-- No restriction on the remaining channels or on ties is necessary.
theorem constantQuery {Index Selected Other : Type}
    (selected : Index → Selected) (other : Index → Other) (first : Index)
    (same : ∀ i, selected i = selected first) (donor : Index → Index)
    (predict : Selected → Other → Score) :
    (fun i => predict (selected (donor i)) (other i)) =
    (fun i => predict (selected i) (other i)) := by
  funext i
  rw [same (donor i), same i]

-- Three numeric states (observed zero, one, missing) and three categorical
-- states (unseen, first level, second level). Move one or both fields.
def replace (mask row donor : Nat) : Nat :=
  (if mask = 2 then row else donor) % 3 +
  3 * ((if mask = 1 then row else donor) / 3)

end TabRivet.Shuffle

open TabRivet.Shuffle

def main : IO Unit := do
  for a in [:9] do
    for b in [:9] do
      for c in [:9] do
        let rows := [a, b, c]
        for (i, j, k) in [(0,1,2), (0,2,1), (1,0,2), (1,2,0), (2,0,1), (2,1,0)] do
          for mask in [1, 2, 3] do
            let pairs := [(a, replace mask a rows[i]!), (b, replace mask b rows[j]!),
                          (c, replace mask c rows[k]!)]
            let fresh := compact id pairs
            let result := restore id pairs fresh
            IO.println s!"{a} {b} {c} {i} {j} {k} {mask} {fresh.length} {result[0]!} {result[1]!} {result[2]!}"
