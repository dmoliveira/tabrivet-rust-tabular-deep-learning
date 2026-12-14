import Std

/- One ranked query, best first. A grade above zero is a match.
   Precision uses the number returned, recall uses all positive rows. -/
namespace TabRivet

def matchesAt : Nat → List Nat → Nat
  | 0, _ => 0
  | _ + 1, [] => 0
  | k + 1, g :: gs => (if g = 0 then 0 else 1) + matchesAt k gs

theorem bounded (k : Nat) (gs : List Nat) :
    matchesAt k gs ≤ min k gs.length := by
  induction k generalizing gs with
  | zero => simp [matchesAt]
  | succ k ih =>
    cases gs with
    | nil => simp [matchesAt]
    | cons g gs =>
      have h := ih gs
      simp only [matchesAt, List.length_cons]
      split <;> omega

theorem monotone (a b : Nat) (gs : List Nat) (ab : a ≤ b) :
    matchesAt a gs ≤ matchesAt b gs := by
  induction a generalizing b gs with
  | zero => simp [matchesAt]
  | succ a ih =>
    cases b with
    | zero => omega
    | succ b =>
      cases gs with
      | nil => simp [matchesAt]
      | cons g gs =>
        simp only [matchesAt]
        exact Nat.add_le_add_left (ih b gs (by omega)) _

def positives (gs : List Nat) := (gs.filter (· != 0)).length

theorem allReturned (k : Nat) (gs : List Nat) (enough : gs.length ≤ k) :
    matchesAt k gs = positives gs := by
  induction gs generalizing k with
  | nil => cases k <;> simp [matchesAt, positives]
  | cons g gs ih =>
    simp only [List.length_cons] at enough
    cases k with
    | zero => omega
    | succ k =>
      have h := ih k (by omega)
      by_cases zero : g = 0
      · simp [matchesAt, zero, h, positives]
      · simp [matchesAt, zero, h, positives, Nat.add_comm]

theorem recallBound (k : Nat) (gs : List Nat) : matchesAt k gs ≤ positives gs := by
  have h := monotone k (max k gs.length) gs (by omega)
  rwa [allReturned (max k gs.length) gs (by omega)] at h

-- The full catalog can be partitioned into a reranked pool and the
-- omitted items. Even a perfect reranker cannot recover a missing positive.
theorem retrievalCeiling (k : Nat) (pool omitted : List Nat) :
    matchesAt k pool + positives omitted ≤ positives (pool ++ omitted) := by
  have h := Nat.add_le_add_right (recallBound k pool) (positives omitted)
  simpa [positives] using h

end TabRivet

open TabRivet
def main : IO Unit := do
  let grades : List Nat := [0, 1, 2, 31]
  for a in grades do
    for b in grades do
      for c in grades do
        for d in grades do
          let gs := [a, b, c, d]
          if positives gs > 0 then
            for k in [1, 2, 3, 4, 5, 10] do
              let pool := gs.take (a % 3)
              IO.println s!"{a} {b} {c} {d} {k} {min k gs.length} {matchesAt k gs} {positives gs} {pool.length} {matchesAt k pool}"
