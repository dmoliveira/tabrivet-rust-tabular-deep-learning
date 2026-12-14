import Std

/- Track an item's best zero-based position over all recommendation lists.
   A missing item may be represented by `limit`, the largest cutoff. -/
namespace TabRivet

def best (limit : Nat) : List Nat → Nat
  | [] => limit
  | p :: ps => min p (best limit ps)

theorem visible (limit k : Nat) (bound : k ≤ limit) (positions : List Nat) :
    best limit positions < k ↔ ∃ p ∈ positions, p < k := by
  induction positions with
  | nil => simp [best, Nat.not_lt.mpr bound]
  | cons p ps ih =>
    simp only [best, List.mem_cons]
    constructor
    · intro h
      by_cases head : p < k
      · exact ⟨p, Or.inl rfl, head⟩
      · obtain ⟨x, mem, hit⟩ := ih.mp (by omega)
        exact ⟨x, Or.inr mem, hit⟩
    · rintro ⟨x, rfl | mem, hit⟩
      · omega
      · have h := ih.mpr ⟨x, mem, hit⟩
        omega

theorem monotoneExposure (limit a b : Nat) (ps : List Nat)
    (ab : a ≤ b) (seen : best limit ps < a) : best limit ps < b := by
  omega

end TabRivet

def main : IO Unit := do
  for a in [:5] do
    for b in [:5] do
      for c in [:5] do
        for k in [1:5] do
          let visible := if TabRivet.best 4 [a, b, c] < k then 1 else 0
          IO.println s!"{a} {b} {c} {k} {visible}"
