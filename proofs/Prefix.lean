import Std

/- A positive CSR row in column order. Ranking counts entries ahead of a
   candidate; filtering by rank keeps the original column order. The two
   identities do not assume the input is sorted by score. -/
namespace TabRivet.Prefix

variable {α : Type} (ahead : α → α → Bool)

def rank (a : α) (xs : List α) : Nat :=
  (xs.filter fun x => ahead x a).length

def best (k : Nat) (xs : List α) : List α :=
  xs.filter fun a => decide (rank ahead a xs < k)

theorem rank_append (a : α) (xs ys : List α) :
    rank ahead a (xs ++ ys) = rank ahead a xs + rank ahead a ys := by
  simp [rank]

variable (trans : ∀ x a b, ahead x a → ahead a b → ahead x b)
include trans

theorem ordered (a b : α) (xs : List α) (ab : ahead a b) :
    rank ahead a xs ≤ rank ahead b xs := by
  unfold rank
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    by_cases h : ahead x a
    · simp [h, trans x a b h ab, ih]
    · by_cases hb : ahead x b
      · simpa [h, hb] using Nat.le_succ_of_le ih
      · simpa [h, hb] using ih

-- Every entry ahead of a survivor also survives.
theorem rank_best (a : α) (xs : List α) (m : Nat) (ha : rank ahead a xs < m) :
    rank ahead a (best ahead m xs) = rank ahead a xs := by
  unfold rank best
  rw [List.filter_filter]
  congr 1
  apply List.filter_congr
  intro x _
  by_cases h : ahead x a
  · have hx := Nat.lt_of_le_of_lt (ordered ahead trans x a xs h) ha
    simp [h, hx]
  · simp [h]

theorem best_best (xs : List α) {k m : Nat} (km : k ≤ m) :
    best ahead k (best ahead m xs) = best ahead k xs := by
  unfold best
  rw [List.filter_filter]
  apply List.filter_congr
  intro a _
  by_cases h : rank ahead a xs < m
  · have same := rank_best ahead trans a xs m h
    unfold best at same
    simp [h, same]
  · have hk : ¬ rank ahead a xs < k := by omega
    simp [h, hk]

variable (irrefl : ∀ x, ¬ ahead x x)
include irrefl

-- The occurrence of x itself contributes to a's rank but not x's.
theorem strict (x a : α) (xs : List α) (mem : x ∈ xs) (h : ahead x a) :
    rank ahead x xs < rank ahead a xs := by
  obtain ⟨l, r, rfl⟩ := List.append_of_mem mem
  have hl := ordered ahead trans x a l h
  have hr := ordered ahead trans x a r h
  simp only [rank_append]
  unfold rank at *
  simp [irrefl x, h]
  omega

-- Even for a candidate from the next chunk, a low recount is exact.
theorem recount (xs : List α) (k : Nat) (a : α)
    (low : rank ahead a (best ahead k xs) < k) :
    rank ahead a (best ahead k xs) = rank ahead a xs := by
  have keep : ∀ x ∈ xs, ahead x a → rank ahead x xs < k := by
    intro x mem h
    have hx := Nat.lt_of_le_of_lt (ordered ahead trans x a (best ahead k xs) h) low
    have dec := strict ahead trans irrefl x a xs mem h
    exact (recount xs k x hx) ▸ hx
  unfold rank best
  rw [List.filter_filter]
  congr 1
  apply List.filter_congr
  intro x mem
  by_cases h : ahead x a
  · simp [h, keep x mem h]
  · simp [h]
termination_by rank ahead a xs

theorem best_merge (xs ys : List α) (k : Nat) :
    best ahead k (best ahead k xs ++ ys) = best ahead k (xs ++ ys) := by
  have test (a : α) : (rank ahead a (best ahead k xs ++ ys) < k) ↔
      rank ahead a (xs ++ ys) < k := by
    rw [rank_append, rank_append]
    constructor
    · intro h
      rwa [recount ahead trans irrefl xs k a (by omega)] at h
    · intro h
      rwa [rank_best ahead trans a xs k (by omega)]
  unfold best at test ⊢
  simp only [List.filter_append, test]
  congr 1
  rw [List.filter_filter]
  apply List.filter_congr
  intro a _
  simp [rank_append]
  omega

end TabRivet.Prefix

def higher (a b : Int × Nat) : Bool :=
  decide (a.1 > b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2))

theorem higher_trans (a b c : Int × Nat) (ab : higher a b) (bc : higher b c) :
    higher a c := by
  simp only [higher, decide_eq_true_eq] at *
  omega

theorem higher_irrefl (a : Int × Nat) : ¬ higher a a := by simp [higher]

-- All five-column rows over {-1, 0, 1, 2}, including tied scores.
def main : IO Unit := do
  for code in [0:1024] do
    let row := (List.range 5).map fun i => (Int.ofNat (code / 4^i % 4) - 1, i)
    for k in [1:6] do
      let kept := TabRivet.Prefix.best higher k (row.filter fun x => x.1 > 0)
      IO.println (String.intercalate " " ((code :: k :: kept.map Prod.snd).map toString))
