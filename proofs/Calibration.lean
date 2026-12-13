import Std

/- The finite-sample correction uses n + 1, not n. Prove the returned
   1-based order statistic rounds up and is minimal. Zero is the sentinel
   for an unattainable finite threshold, including an empty split. -/
namespace TabRivet

def rank (n pct : Nat) := ((n + 1) * pct + 99) / 100

def finiteRank (n pct : Nat) : Nat :=
  if rank n pct ≤ n then rank n pct else 0

theorem roundedUp (n pct : Nat) : (n + 1) * pct ≤ 100 * rank n pct := by
  unfold rank
  omega

theorem leastRank (n pct r : Nat) (h : (n + 1) * pct ≤ 100 * r) :
    rank n pct ≤ r := by
  unfold rank
  omega

theorem finiteIndex (n pct : Nat) (h : 0 < pct) (fits : (n + 1) * pct ≤ 100 * n) :
    finiteRank n pct = rank n pct ∧ finiteRank n pct - 1 < n := by
  have upper := leastRank n pct n fits
  have pos : 0 < (n + 1) * pct := Nat.mul_pos (by omega) h
  have lower := roundedUp n pct
  have eq : finiteRank n pct = rank n pct := by simp [finiteRank, upper]
  rw [eq]
  exact ⟨rfl, Nat.lt_of_lt_of_le (Nat.sub_lt (by omega) (by decide)) upper⟩

theorem rejectImpossible (n pct : Nat) (h : 100 * n < (n + 1) * pct) :
    finiteRank n pct = 0 := by
  have lower := roundedUp n pct
  have no : ¬rank n pct ≤ n := by omega
  simp [finiteRank, no]

end TabRivet

def main : IO Unit := do
  for n in (List.range 102 ++ [1048577, 4294967295, 18446744073709551615]) do
    for p in [1:100] do
      IO.println s!"{n} {p} {TabRivet.finiteRank n p}"
