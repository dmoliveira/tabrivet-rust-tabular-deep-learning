import Std

/- Eight dot products before cosine normalization. Both folds use the same
   operations in column order; no arithmetic laws or IEEE model are assumed. -/
namespace TabRivet

abbrev Lanes (α : Type) := Fin 8 → α
abbrev Column (α : Type) := α × Lanes α

variable {α : Type} [Add α] [Mul α]

def tileStep (s : Lanes α) (c : Column α) : Lanes α :=
  fun i => s i + c.1 * c.2 i

theorem tileDot (cols : List (Column α)) (s : Lanes α) (i : Fin 8) :
    cols.foldl tileStep s i =
      cols.foldl (fun dot c => dot + c.1 * c.2 i) (s i) := by
  induction cols generalizing s with
  | nil => rfl
  | cons c cs ih => exact ih (tileStep s c)

end TabRivet

-- Each line: width, then width groups of (catalog, q0, ..., q7), then eight dots.
def main : IO Unit := do
  for width in [1, 2, 3, 13, 32, 96] do
    for seed in [0:4] do
      let cols : List (TabRivet.Column Int) := (List.range width).map fun j =>
        (Int.ofNat ((5 * j + 2 * seed) % 9) - 4,
         fun i => Int.ofNat (((j + 1) * (i.val + 3) + seed + j * j) % 17) - 8)
      let dots := cols.foldl TabRivet.tileStep (fun _ => 0)
      let inputs := cols.flatMap fun c => c.1 :: List.ofFn c.2
      let fields := Int.ofNat width :: (inputs ++ List.ofFn dots)
      IO.println (String.intercalate " " (fields.map toString))
