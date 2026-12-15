import Std

namespace TabRivet.Hybrid

-- Natural score keys; zero represents every ineligible cell.
def ahead (s : Nat → Nat) (i j : Nat) : Prop :=
  s j < s i ∨ s j = s i ∧ i < j

instance (s : Nat → Nat) (i j : Nat) : Decidable (ahead s i j) := by
  unfold ahead
  infer_instance

def inTop (s : Nat → Nat) (n k x : Nat) : Prop :=
  x < n ∧ 0 < s x ∧ ((List.range n).filter fun i => decide (ahead s i x)).length < k

-- One actual maximizing cell per retained block, in arbitrary order.
structure Kept (s : Nat → Nat) (n k : Nat) (ids : List Nat) : Prop where
  size : ids.length = k
  distinct : (ids.map (· / 16)).Nodup
  valid : ∀ i ∈ ids, i < n ∧ 0 < s i

variable {s : Nat → Nat} {n k x : Nat} {ids : List Nat}

theorem excluded (h : Kept s n k ids) (wins : ∀ i ∈ ids, ahead s i x) :
    ¬ inTop s n k x := by
  rintro ⟨_, _, rank⟩
  have sub : ids ⊆ (List.range n).filter (fun i => decide (ahead s i x)) := by
    intro i hi
    exact List.mem_filter.mpr ⟨List.mem_range.mpr (h.valid i hi).1, decide_eq_true (wins i hi)⟩
  have unique : ids.Nodup := by
    apply List.Pairwise.of_map (fun i : Nat => i / 16) _ h.distinct
    intro i j ne eq
    exact ne (congrArg (fun a : Nat => a / 16) eq)
  have count := unique.length_le_of_subset sub
  rw [h.size] at count
  exact Nat.not_lt.mpr count rank

-- m bounds the discarded block. On equal maxima every ID in an
-- earlier block precedes every ID here, even for a short last block.
theorem discarded (h : Kept s n k ids) {b m : Nat}
    (bound : ∀ j, j < n → j / 16 = b → s j ≤ m)
    (partition : ∀ i ∈ ids, m < s i ∨ m = s i ∧ i / 16 < b)
    (block : x / 16 = b) : ¬ inTop s n k x := by
  intro top
  have hx := bound x top.1 block
  apply excluded h _ top
  intro i hi
  have better := partition i hi
  unfold ahead
  omega

theorem belowCutoff (h : Kept s n k ids) {cut : Nat}
    (floor : ∀ i ∈ ids, cut ≤ s i) (lt : s x < cut) : ¬ inTop s n k x :=
  excluded h fun i hi => Or.inl (Nat.lt_of_lt_of_le lt (floor i hi))

-- Full sorts for fixtures only. Emit expanded IDs in rank order and
-- independently take the top k of the original positive cells.
def fixture (k : Nat) (row : List Nat) : List Nat :=
  let s := fun i => row[i]?.getD 0
  let hits := ((List.range row.length).filter fun i => s i > 0).mergeSort
    fun i j => !decide (ahead s j i)
  let blocks := (hits.map (· / 16)).eraseDups
  let cut := if blocks.length > k then
      s ((hits.find? fun i => i / 16 == blocks[k-1]!).getD 0)
    else 1
  let expanded := hits.filter fun i => (blocks.take k).contains (i / 16) && s i ≥ cut
  [k, row.length] ++ row ++ [expanded.length] ++ expanded ++ hits.take k

end TabRivet.Hybrid

open TabRivet.Hybrid

def main : IO Unit := do
  let cases : List (Nat × Nat × List (Nat × Nat)) := [
    (2, 33, [(15,7), (16,7), (31,7), (32,7)]),
    (2, 35, [(0,4), (1,5), (16,5), (32,5), (34,9)]),
    (2, 32, [(0,1), (15,8), (16,6)]),
    (3, 17, [(16,2)])]
  for (k, n, entries) in cases do
    let row := (List.range n).map fun i => (entries.lookup i).getD 0
    IO.println (String.intercalate " " ((fixture k row).map toString))
