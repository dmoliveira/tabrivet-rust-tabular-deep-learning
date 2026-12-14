import Std

/- One dot product over integers. The sparse walk skips absent entries
   on either side while preserving the order of the other products. -/
namespace TabRivet

def dense : List (Int × Int) → Int
  | [] => 0
  | (x, y) :: tail => x * y + dense tail

def accumulate : List (Int × Int) → Int → Int
  | [], s => s
  | (x, y) :: tail, s =>
    if x = 0 ∨ y = 0 then accumulate tail s
    else accumulate tail (s + x * y)

theorem sparseDot (xs : List (Int × Int)) (s : Int) :
    accumulate xs s = s + dense xs := by
  induction xs generalizing s with
  | nil => simp [accumulate, dense]
  | cons head xs ih =>
    obtain ⟨x, y⟩ := head
    simp only [accumulate, dense]
    split
    · rename_i h
      rcases h with rfl | rfl <;> simp [ih]
    · rw [ih, Int.add_assoc]

-- Each (column, score) takes eight bytes. Reserve offsets before the
-- first row; thereafter accept a row exactly when the total still fits.
theorem fits (budget offsets used count : Nat)
    (existing : offsets + 8 * used ≤ budget) :
    count ≤ (budget - offsets) / 8 - used ↔
    offsets + 8 * (used + count) ≤ budget := by
  omega

end TabRivet

def main : IO Unit := do
  let values : List Int := [-3, -1, 0, 1, 3]
  for a in values do
    for b in values do
      for c in values do
        for d in values do
          let x := TabRivet.accumulate [(a, c), (b, d)] 0
          let y := TabRivet.accumulate [(a, d), (b, c)] 0
          let bytes := 8 * ((if x = 0 then 0 else 1) + (if y = 0 then 0 else 1))
          IO.println s!"{a} {b} {c} {d} {x} {y} {bytes}"
