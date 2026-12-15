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

-- Add the precision at each match, as an exact fraction. `seen` and
-- `hits` count earlier rows; the next position is one-based.
def credit : Nat → List Nat → Nat → Nat → Rat
  | 0, _, _, _ => 0
  | _ + 1, [], _, _ => 0
  | k + 1, g :: gs, seen, hits =>
    if g = 0 then credit k gs (seen + 1) hits
    else ((hits + 1 : Nat) : Rat) / (seen + 1 : Nat) + credit k gs (seen + 1) (hits + 1)

theorem fractionBound (x : Rat) (d : Nat) (hd : d > 0) (h : x ≤ d) :
    x / d ≤ 1 := by
  have hp : 0 < (d : Rat) := Rat.natCast_pos.mpr hd
  rw [Rat.div_def]
  have le := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.mpr hp))
  rwa [Rat.mul_inv_cancel _ (Rat.ne_of_gt hp)] at le

theorem creditBound (k : Nat) (gs : List Nat) (seen hits : Nat) (h : hits ≤ seen) :
    credit k gs seen hits ≤ (matchesAt k gs : Rat) := by
  induction k generalizing gs seen hits with
  | zero => simp [credit, matchesAt]
  | succ k ih =>
    cases gs with
    | nil => simp [credit, matchesAt]
    | cons g gs =>
      simp only [credit, matchesAt]
      split
      · simpa using ih gs (seen+1) hits (by omega)
      · rw [Rat.natCast_add 1]
        have first := fractionBound ((hits+1 : Nat) : Rat) (seen+1) (by omega)
          (Rat.natCast_le_natCast.mpr (by omega))
        exact Rat.le_trans (Rat.add_le_add_right.mpr first)
          (Rat.add_le_add_left.mpr (ih gs (seen+1) (hits+1) (by omega)))

def averagePrecision (k : Nat) (pool : List Nat) (total : Nat) :=
  credit k pool 0 0 / (min k total : Nat)

theorem apBound (k : Nat) (pool omitted : List Nat) (hk : k > 0)
    (hp : positives (pool ++ omitted) > 0) :
    averagePrecision k pool (positives (pool ++ omitted)) ≤ 1 := by
  have short := bounded k pool
  have full := retrievalCeiling k pool omitted
  exact fractionBound _ _ (by omega) (Rat.le_trans (creditBound k pool 0 0 (by omega))
    (Rat.natCast_le_natCast.mpr (by omega)))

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
              let ap := averagePrecision k gs (positives gs)
              let short := averagePrecision k pool (positives gs)
              IO.println s!"{a} {b} {c} {d} {k} {min k gs.length} {matchesAt k gs} {positives gs} {pool.length} {matchesAt k pool} {ap.num} {ap.den} {short.num} {short.den}"
