import Std

namespace TabRivet.Within

-- The input fixes the ranking, including the order within ties.
theorem shortcutPrefix {α : Type} (available : α → Bool) (k : Nat) (ranked : List α) :
    (ranked.take k).filter available <+: (ranked.filter available).take k := by
  have bound : ((ranked.take k).filter available).length ≤ k :=
    Nat.le_trans (List.length_filter_le _ _) (by rw [List.length_take]; exact Nat.min_le_left _ _)
  conv => rhs; rw [← List.take_append_drop k ranked, List.filter_append, List.take_append]
  rw [List.take_of_length_le bound]
  exact ⟨_, rfl⟩

-- At any display depth the two lists agree up to the last survivor.
-- Counting purchases in the extra positions can only add hits.
theorem displayedHits {α : Type} (available bought : α → Bool)
    (k depth : Nat) (ranked : List α) :
    ((((ranked.take k).filter available).take depth).filter bought).length ≤
    ((((ranked.filter available).take k).take depth).filter bought).length := by
  obtain ⟨tail, h⟩ := shortcutPrefix available k ranked
  rw [← h, List.take_append, List.filter_append, List.length_append]
  exact Nat.le_add_right _ _

theorem sameDisplay {α : Type} (available : α → Bool) (k depth : Nat)
    (ranked : List α) (fits : depth ≤ ((ranked.take k).filter available).length) :
    ((ranked.take k).filter available).take depth =
      ((ranked.filter available).take k).take depth := by
  obtain ⟨tail, h⟩ := shortcutPrefix available k ranked
  rw [← h, List.take_append, Nat.sub_eq_zero_of_le fits, List.take_zero, List.append_nil]

-- Sparse fixtures omit absent (zero) scores. Dense fixtures use keys
-- 0 to 4 for five ordered cosines from −1 through +1, all present.
def fixture (k : Nat) (row eligible : List Nat) (dense := false) : List Nat :=
  let scores := row.toArray
  let s := fun i : Nat => scores[i]?.getD 0
  let ranked := ((List.range row.length).filter fun i => dense || s i > 0).mergeSort
    fun i j => s i > s j || (s i == s j && i ≤ j)
  let post := (ranked.take k).filter eligible.contains
  let exactIds := (ranked.filter eligible.contains).take k
  [k, row.length] ++ row ++ [eligible.length] ++ eligible ++
    [post.length] ++ post ++ [exactIds.length] ++ exactIds

end TabRivet.Within

open TabRivet.Within

def main (args : List String) : IO Unit := do
  if args == ["dense"] then
    let keys := [0, 4, 2, 1, 4, 0, 3]
    for mask in List.range (2 ^ keys.length) do
      let ids := (List.range keys.length).filter fun i => (mask >>> i) &&& 1 == 1
      for k in [1, 3, 5, 9] do
        IO.println (String.intercalate " " ((fixture k keys ids true).map toString))
    return
  let cases : List (Nat × List Nat × List Nat) := [
    (2, [9, 8, 7, 6], []),
    (3, [8, 2, 8, 0, 8, 9, 6], [0, 3, 4, 6]),
    (2, [4, 9, 9, 0, 7], [0, 3, 4]),
    (6, [0, 1, 0, 1000, 0], [0, 1, 2, 3]),
    (2, [5, 5, 5, 5], [0, 1, 2, 3]),
    (3, List.replicate 30 0 ++ [9, 8, 8, 8, 7], [31, 32, 33, 34]),
    (5, (List.range 65).map fun i => if i % 8 == 0 then 0 else i % 7 + 1,
      (List.range 34).map (· + 31)),
    (7, List.replicate 1020 0 ++ [1000, 7, 7, 999], (List.range 16).map (· + 1008))]
  for (k, row, eligible) in cases do
    IO.println (String.intercalate " " ((fixture k row eligible).map toString))
