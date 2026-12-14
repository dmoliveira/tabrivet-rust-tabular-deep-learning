import Std

/- Each candidate has a score and a unique class ID. Count the candidates
   ahead of a label to get its zero-based rank without sorting the row. -/
namespace TabRivet

abbrev Candidate := Int × Nat

def ahead (a b : Candidate) : Bool :=
  decide (a.1 > b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2))

theorem transitive (a b c : Candidate) (ab : ahead a b) (bc : ahead b c) :
    ahead a c := by
  simp only [ahead, decide_eq_true_eq] at *
  omega

def rank (a : Candidate) : List Candidate → Nat
  | [] => 0
  | x :: xs => (if ahead x a then 1 else 0) + rank a xs

/- A positive rational inverse temperature n/d gives each score the common
   denominator d. Comparing two such scores exactly cross-multiplies by d;
   no floating-point or exponential arithmetic is asserted here. -/
def crossScale (n d : Int) (a : Candidate) : Candidate :=
  (d * (n * a.1), a.2)

theorem ahead_crossScale (n d : Int) (hn : 0 < n) (hd : 0 < d)
    (a b : Candidate) : ahead (crossScale n d a) (crossScale n d b) = ahead a b := by
  simp [ahead, crossScale, Int.mul_lt_mul_left, hn, hd,
    Int.mul_eq_mul_left_iff (Int.ne_of_gt hn), Int.mul_eq_mul_left_iff (Int.ne_of_gt hd)]

theorem rank_crossScale (n d : Int) (hn : 0 < n) (hd : 0 < d)
    (a : Candidate) (xs : List Candidate) :
    rank (crossScale n d a) (xs.map (crossScale n d)) = rank a xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [rank, ahead_crossScale n d hn hd, ih]

theorem bounded (a : Candidate) (xs : List Candidate) :
    rank a xs ≤ xs.length ∧ (a ∈ xs → rank a xs < xs.length) := by
  induction xs with
  | nil => simp [rank]
  | cons x xs ih =>
    simp only [rank, List.length_cons, List.mem_cons]
    by_cases eq : a = x
    · subst x
      simp [ahead]
      omega
    · simp only [eq, false_or]
      constructor
      · have bound := ih.1
        split <;> omega
      · intro h
        have strict := ih.2 h
        split <;> omega

theorem ordered (a b : Candidate) (xs : List Candidate) (ab : ahead a b) :
    rank a xs ≤ rank b xs ∧ (a ∈ xs → rank a xs < rank b xs) := by
  induction xs with
  | nil => simp [rank]
  | cons x xs ih =>
    simp only [rank, List.mem_cons]
    by_cases eq : a = x
    · subst x
      have self : ahead a a = false := by simp [ahead]
      simp only [ab, self, ite_true, Bool.false_eq_true, ite_false]
      omega
    · simp only [eq, false_or]
      have step : (if ahead x a then 1 else 0) ≤ (if ahead x b then 1 else 0) := by
        by_cases h : ahead x a
        · simp [h, transitive x a b h ab]
        · simp [h]
      exact ⟨Nat.add_le_add step ih.1, fun h => Nat.add_lt_add_of_le_of_lt step (ih.2 h)⟩

theorem distinct (a b : Candidate) (xs : List Candidate)
    (ha : a ∈ xs) (hb : b ∈ xs) (ids : a.2 ≠ b.2) :
    rank a xs ≠ rank b xs := by
  have either : ahead a b ∨ ahead b a := by
    simp only [ahead, decide_eq_true_eq]
    omega
  cases either with
  | inl h => exact Nat.ne_of_lt ((ordered a b xs h).2 ha)
  | inr h => exact Nat.ne_of_gt ((ordered b a xs h).2 hb)

end TabRivet

def main : IO Unit := do
  let values : List Int := [-1001, -1000, -1, 0, 1]
  for a in values do
    for b in values do
      for c in values do
        for d in values do
          let xs : List TabRivet.Candidate := [(a, 0), (b, 1), (c, 2), (d, 3)]
          for x in xs do
            IO.println s!"{a} {b} {c} {d} {x.2} {TabRivet.rank x xs}"
