import Std

namespace TabRivet.FoldScores

-- Use exact RMSEs in common units. Squaring the two summaries avoids
-- approximating a square root. Each nonempty group occupies one fold.
def total (xs : List Rat) := xs.sum
def squares (xs : List Rat) := (xs.map fun x => x ^ 2).sum
def gaps : List Rat → Rat
  | [] => 0
  | x :: xs => (xs.map fun y => (x - y) ^ 2).sum + gaps xs

private theorem fromOne (x : Rat) (xs : List Rat) :
    (xs.map fun y => (x - y) ^ 2).sum =
      xs.length * x ^ 2 - 2 * x * total xs + squares xs := by
  unfold total squares
  induction xs with
  | nil => simp; grind
  | cons y ys ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Rat.natCast_add,
      Rat.natCast_ofNat, ih]
    grind

-- N² times (equal-group MSE minus the square of mean fold RMSE).
-- The difference is precisely the sum of squared pairwise gaps.
theorem gapIdentity (xs : List Rat) :
    xs.length * squares xs - (total xs) ^ 2 = gaps xs := by
  induction xs with
  | nil => simp [total, squares, gaps]; grind
  | cons x xs ih =>
    rw [gaps, fromOne, ← ih]
    simp only [total, squares, List.map_cons, List.sum_cons, List.length_cons,
      Rat.natCast_add, Rat.natCast_ofNat]
    grind

-- With two groups of sizes m and n, the row-pooled MSE and the
-- equal-group MSE also differ. Clear their denominators 2 and m+n.
theorem rowGap (m n : Nat) (x y : Rat) :
    2 * (m * x ^ 2 + n * y ^ 2) - ((m : Rat) + n) * (x ^ 2 + y ^ 2) =
      ((m : Rat) - n) * (x ^ 2 - y ^ 2) := by
  grind

end TabRivet.FoldScores

open TabRivet.FoldScores

-- One constant error magnitude per group. Emit two exact squared
-- scores as fractions, twice the mean fold RMSE, and the gap sum.
def main : IO Unit := do
  for m in [1:9] do
    for n in [1:9] do
      for x in [0:9] do
        for y in [0:9] do
          let xs : List Rat := [x, y]
          let pooled : Rat := (m * x ^ 2 + n * y ^ 2 : Nat) / ((m + n : Nat) : Rat)
          let equal := squares xs / 2
          IO.println s!"{m} {n} {x} {y} {pooled.num} {pooled.den} {equal.num} {equal.den} {(total xs).num} {(gaps xs).num}"
