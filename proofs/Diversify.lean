import Std

/- Candidates are distinct IDs, best first. Similarity is the positive part
   of cosine, in units of 1 / scale. Multiply the entire objective by scale
   so that comparing scores requires no rounding. -/
namespace TabRivet.Diversify

structure Similarity (α : Type) where
  scale : Nat
  positive : 0 < scale
  sim : α → α → Nat
  bounded : ∀ x y, sim x y ≤ scale

variable {α : Type} (s : Similarity α)

def overlap (x : α) : List α → Nat
  | [] => 0
  | y :: ys => max (s.sim x y) (overlap x ys)

theorem overlap_le (x : α) (seen : List α) : overlap s x seen ≤ s.scale := by
  induction seen with
  | nil => exact Nat.zero_le _
  | cons y ys ih => exact Nat.max_le.mpr ⟨s.bounded x y, ih⟩

def score (p rank : Nat) (seen : List α) (x : α) :=
  rank * s.scale + p * overlap s x seen

theorem score_bounds (p rank : Nat) (seen : List α) (x : α) :
    rank * s.scale ≤ score s p rank seen x ∧
    score s p rank seen x ≤ (rank + p) * s.scale := by
  unfold score
  rw [Nat.add_mul]
  exact ⟨Nat.le_add_right _ _, Nat.add_le_add_left (Nat.mul_le_mul_left p (overlap_le s x seen)) _⟩

-- Scan in increasing original rank, replacing the winner only on strict
-- improvement. Thus ties always go to the earlier original rank.
def offer (x : α) (cost : Nat) : Option (α × Nat) → Option (α × Nat)
  | none => some (x, cost)
  | some (y, old) => if cost < old then some (x, cost) else some (y, old)

variable [DecidableEq α]

def scan (p : Nat) (seen : List α) :
    List α → Nat → Option (α × Nat) → Option (α × Nat)
  | [], _, best => best
  | x :: xs, rank, best =>
    let next := if x ∈ seen then best else offer x (score s p rank seen x) best
    scan p seen xs (rank + 1) next

theorem scan_append (p : Nat) (seen xs ys : List α) (rank : Nat) (best : Option (α × Nat)) :
    scan s p seen (xs ++ ys) rank best =
      scan s p seen ys (rank + xs.length) (scan s p seen xs rank best) := by
  induction xs generalizing rank best with
  | nil => simp [scan]
  | cons x xs ih =>
    simp only [List.cons_append, scan, ih, List.length_cons]
    rw [show rank + 1 + xs.length = rank + (xs.length + 1) by omega]

-- Even a zero penalty cannot displace this earlier winner.
theorem scan_stable (p : Nat) (seen xs : List α) (rank : Nat) (y : α) (cost : Nat)
    (cheap : cost ≤ rank * s.scale) :
    scan s p seen xs rank (some (y, cost)) = some (y, cost) := by
  induction xs generalizing rank with
  | nil => rfl
  | cons x xs ih =>
    have worse := Nat.le_trans cheap (score_bounds s p rank seen x).1
    simp only [scan, offer, ite_eq_right (Nat.not_lt.mpr worse), ite_self]
    exact ih _ (Nat.le_trans cheap (Nat.mul_le_mul_right _ (by omega)))

def Cheap (limit : Nat) (best : Option (α × Nat)) :=
  ∃ y cost, best = some (y, cost) ∧ cost ≤ limit

theorem scan_preserves (p : Nat) (seen xs : List α) (rank limit : Nat)
    (best : Option (α × Nat)) (h : Cheap limit best) :
    Cheap limit (scan s p seen xs rank best) := by
  induction xs generalizing rank best with
  | nil => exact h
  | cons x xs ih =>
    obtain ⟨y, cost, rfl, le⟩ := h
    rw [scan]
    apply ih
    simp only [offer]
    split
    · exact ⟨_, _, rfl, le⟩
    · split
      · exact ⟨_, _, rfl, by omega⟩
      · exact ⟨_, _, rfl, le⟩

-- An unused ID in a block supplies an upper bound even if its similarity is 1.
theorem scan_bound (p : Nat) (seen xs : List α) (rank limit : Nat)
    (best : Option (α × Nat)) (unused : ¬ xs ⊆ seen)
    (room : rank + xs.length + p ≤ limit + 1) :
    Cheap (limit * s.scale) (scan s p seen xs rank best) := by
  induction xs generalizing rank best with
  | nil => simp at unused
  | cons x xs ih =>
    rw [List.length_cons] at room
    rw [scan]
    by_cases hx : x ∈ seen
    · exact ih _ _ (fun sub => unused (List.cons_subset.mpr ⟨hx, sub⟩)) (by omega)
    · apply scan_preserves
      have le := Nat.le_trans (score_bounds s p rank seen x).2
        (Nat.mul_le_mul_right s.scale (show rank + p ≤ limit by omega))
      rw [ite_eq_right hx]
      cases best with
      | none => exact ⟨_, _, rfl, le⟩
      | some pair =>
        obtain ⟨y, cost⟩ := pair
        rw [offer]
        split
        · exact ⟨_, _, rfl, le⟩
        · exact ⟨_, _, rfl, by omega⟩

def choose (xs seen : List α) (p : Nat) :=
  (scan s p seen xs 0 none).map Prod.fst

-- Among the first k IDs one is unused, of rank at most k - 1.
-- Its worst score ties or beats the first omitted rank. For p = 0
-- truncated subtraction keeps all k IDs.
theorem choose_take (xs seen : List α) (unique : xs.Nodup) (p k : Nat)
    (room : seen.length < k) :
    choose s (xs.take (k + (p - 1))) seen p = choose s xs seen p := by
  let n := k + (p - 1)
  by_cases short : xs.length ≤ n
  · rw [List.take_of_length_le short]
  have unused : ¬ xs.take k ⊆ seen := by
    intro sub
    have bound := (unique.sublist (List.take_sublist k xs)).length_le_of_subset sub
    rw [List.length_take] at bound
    unfold n at short
    omega
  have h := scan_bound s p seen (xs.take k) 0 n none unused (by
    rw [List.length_take]
    unfold n
    omega)
  have cheap : Cheap (n * s.scale) (scan s p seen (xs.take n) 0 none) := by
    have splitAtK := List.take_append_drop k (xs.take n)
    rw [List.take_take, Nat.min_eq_left (show k ≤ n by unfold n; omega)] at splitAtK
    rw [← splitAtK, scan_append]
    exact scan_preserves s _ _ _ _ _ _ h
  obtain ⟨y, cost, win, le⟩ := cheap
  have eq := scan_append s p seen (xs.take n) (xs.drop n) 0 none
  rw [List.take_append_drop, List.length_take, Nat.min_eq_left (by omega),
      Nat.zero_add, win, scan_stable s _ _ _ _ _ _ le] at eq
  unfold choose
  rw [eq, win]

def run (xs : List α) (p : Nat) : Nat → List α → List α
  | 0, _ => []
  | fuel + 1, seen =>
    match choose s xs seen p with
    | none => []
    | some x => x :: run xs p fuel (x :: seen)

def diversify (xs : List α) (p k : Nat) := run s xs p k []

theorem run_take (xs : List α) (unique : xs.Nodup) (p k fuel : Nat)
    (seen : List α) (room : seen.length + fuel ≤ k) :
    run s (xs.take (k + (p - 1))) p fuel seen = run s xs p fuel seen := by
  induction fuel generalizing seen with
  | zero => rfl
  | succ fuel ih =>
    rw [run, run, choose_take s xs seen unique p k (by omega)]
    cases choose s xs seen p with
    | none => rfl
    | some x => exact congrArg (List.cons x) (ih (x :: seen) (by simp; omega))

theorem diversify_take (xs : List α) (unique : xs.Nodup) (p k : Nat) :
    diversify s (xs.take (k + (p - 1))) p k = diversify s xs p k :=
  run_take s xs unique p k k [] (by simp)

def buckets : Similarity Nat where
  scale := 1
  positive := by decide
  sim x y := if x / 2 = y / 2 then 1 else 0
  bounded := by intro x y; split <;> decide

end TabRivet.Diversify

open TabRivet.Diversify

def main : IO Unit := do
  for mask in [:64] do
    let xs := [1, 0, 3, 2, 5, 4].filter mask.testBit
    for k in [1:8] do
      for p in [:7] do
        let ids := diversify buckets xs p k
        IO.println (String.intercalate " " (([mask, k, p] ++ ids).map toString))
