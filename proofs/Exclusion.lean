import Std

namespace TabRivet

abbrev Score := Nat × Int

def positive (p : Score) : Bool := decide (0 < p.2)

def hide (seen : Nat → Bool) (p : Score) : Score :=
  if seen p.1 then (p.1, 0) else p

-- Before ranking, zeroing blocked scores and dropping all nonpositive
-- cells keeps exactly the same ordered candidates as filtering by ID.
theorem visible (seen : Nat → Bool) (row : List Score) :
    ((row.map (hide seen)).filter positive) =
    row.filter (fun p => !seen p.1 && positive p) := by
  induction row with
  | nil => rfl
  | cons p tail ih =>
    simp only [List.map_cons, List.filter_cons, ih]
    cases h : seen p.1 <;> simp [hide, positive, h]

def shortlist (seen : Nat → Bool) (row : List Score) (k : Nat) : List Nat :=
  let kept := row.filter (fun p => !seen p.1 && positive p)
  let ranked := kept.mergeSort (fun a b => decide (a.2 > b.2 ∨ (a.2 = b.2 ∧ a.1 ≤ b.1)))
  (ranked.take k).map Prod.fst

theorem noSeen (seen : Nat → Bool) (row : List Score) (k id : Nat)
    (returned : id ∈ shortlist seen row k) : seen id = false := by
  obtain ⟨p, h, rfl⟩ := List.mem_map.mp returned
  have kept := List.mem_of_mem_take h
  simp only [List.mem_mergeSort, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at kept
  exact kept.2.1

end TabRivet

def main : IO Unit := do
  let values : List Int := [-2, 0, 1, 2]
  for a in values do
    for b in values do
      for c in values do
        let row := [(0, a), (1, b), (2, c)]
        for mask in [:8] do
          for k in [1:4] do
            let hits := TabRivet.shortlist mask.testBit row k
            IO.println s!"{a} {b} {c} {mask} {k} {String.intercalate " " (hits.map toString)}"
