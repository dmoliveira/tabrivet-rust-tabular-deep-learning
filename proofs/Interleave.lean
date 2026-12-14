import Std

/- Both sources are ranked best first. Positions start at one. This
   specification searches from the beginning each time, whereas the Rust
   implementation advances two cursors and remembers the displayed IDs. -/
namespace TabRivet.Interleave

variable {α : Type} [DecidableEq α]

def firstUnseen (seen : List α) : List α → Option α
  | [] => none
  | x :: xs => if x ∈ seen then firstUnseen seen xs else some x

theorem fresh (seen xs : List α) (x : α)
    (h : firstUnseen seen xs = some x) : x ∉ seen := by
  induction xs with
  | nil => simp [firstUnseen] at h
  | cons y ys ih =>
    by_cases hy : y ∈ seen
    · exact ih (by simpa [firstUnseen, hy] using h)
    · have : y = x := by simpa [firstUnseen, hy] using h
      simpa [← this] using hy

theorem exhausted (seen xs : List α) (h : firstUnseen seen xs = none) :
    xs ⊆ seen := by
  induction xs with
  | nil => simp
  | cons y ys ih =>
    by_cases hy : y ∈ seen
    · exact List.cons_subset.mpr ⟨hy, ih (by simpa [firstUnseen, hy] using h)⟩
    · simp [firstUnseen, hy] at h

theorem fallback (seen xs ys : List α) :
    firstUnseen seen (xs ++ ys) = (firstUnseen seen xs).or (firstUnseen seen ys) := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    by_cases hy : y ∈ seen <;> simp [firstUnseen, hy, ih, Option.or]

-- Fewer than k displayed IDs cannot exhaust k different candidates.
theorem first_take (seen xs : List α) (unique : xs.Nodup) {k : Nat}
    (room : seen.length < k) : firstUnseen seen (xs.take k) = firstUnseen seen xs := by
  by_cases short : xs.length ≤ k
  · rw [List.take_of_length_le short]
  have distinct := unique.sublist (List.take_sublist k xs)
  cases h : firstUnseen seen (xs.take k) with
  | none =>
    have bound := distinct.length_le_of_subset (exhausted _ _ h)
    rw [List.length_take] at bound
    omega
  | some x =>
    have eq := fallback seen (xs.take k) (xs.drop k)
    rw [List.take_append_drop, h] at eq
    exact eq.symm

def choose (main alt seen : List α) (every position : Nat) :=
  firstUnseen seen (if position % every = 0 then alt ++ main else main ++ alt)

def run (main alt : List α) (every : Nat) : Nat → Nat → List α → List α
  | 0, _, _ => []
  | fuel + 1, position, seen =>
    match choose main alt seen every position with
    | none => []
    | some x => x :: run main alt every fuel (position + 1) (x :: seen)

def interleave (main alt : List α) (every k : Nat) := run main alt every k 1 []

-- Overlap and even duplicates within a source are permitted here.
theorem run_unique (main alt : List α) (every fuel position : Nat) (seen : List α) :
    (run main alt every fuel position seen).Nodup ∧
    ∀ x, x ∈ run main alt every fuel position seen → x ∉ seen := by
  induction fuel generalizing position seen with
  | zero => simp [run]
  | succ fuel ih =>
    simp only [run]
    split
    next => simp
    next x h =>
      unfold choose at h
      have rest := ih (position + 1) (x :: seen)
      constructor
      · exact List.nodup_cons.mpr ⟨fun hx => rest.2 x hx (by simp), rest.1⟩
      · intro y hy
        rcases List.mem_cons.mp hy with rfl | hy
        · exact fresh _ _ _ h
        · exact fun hyseen => rest.2 y hy (by simp [hyseen])

theorem run_take (main alt : List α) (hm : main.Nodup) (ha : alt.Nodup)
    (every k fuel position : Nat) (seen : List α) (room : seen.length + fuel ≤ k) :
    run (main.take k) (alt.take k) every fuel position seen =
      run main alt every fuel position seen := by
  induction fuel generalizing position seen with
  | zero => rfl
  | succ fuel ih =>
    have space : seen.length < k := by omega
    have same : choose (main.take k) (alt.take k) seen every position =
        choose main alt seen every position := by
      unfold choose
      split <;> rw [fallback, fallback, first_take seen main hm space, first_take seen alt ha space]
    rw [run, run, same]
    cases choose main alt seen every position with
    | none => rfl
    | some x =>
      exact congrArg (List.cons x) (ih (position + 1) (x :: seen) (by simp; omega))

theorem interleave_take (main alt : List α) (hm : main.Nodup) (ha : alt.Nodup)
    (every k : Nat) :
    interleave (main.take k) (alt.take k) every k = interleave main alt every k :=
  run_take main alt hm ha every k k 1 [] (by simp)

end TabRivet.Interleave

open TabRivet.Interleave

def main : IO Unit := do
  for a in [:16] do
    for b in [:16] do
      let primary := [2, 0, 3, 1].filter a.testBit
      let other := [3, 0, 1, 2].filter b.testBit
      for k in [1:6] do
        for m in [1:k+1] do
          let ids := interleave primary other m k
          IO.println (String.intercalate " " (([a, b, k, m] ++ ids).map toString))
