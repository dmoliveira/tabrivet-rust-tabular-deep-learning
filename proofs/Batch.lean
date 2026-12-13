import Std

/- The specification concerns natural-number indices in one finite shuffle block.
   The memory and input validation checks remain obligations of the Rust program. -/
namespace TabRivet

def stop (consumed width length : Nat) : Nat :=
  min (consumed + width) length

theorem advances (i k n : Nat) (inside : i < n) (positive : 0 < k) :
    i < stop i k n ∧ stop i k n ≤ n := by
  unfold stop
  omega

theorem tailSize (i k n : Nat) (valid : i ≤ n) :
    stop i k n - i = min k (n - i) := by
  unfold stop
  omega

theorem noGapOrOverlap (i k n r : Nat) (remaining : i ≤ r ∧ r < n) :
    (i ≤ r ∧ r < stop i k n) ↔ ¬ (stop i k n ≤ r ∧ r < n) := by
  omega

theorem splitRun (a b k n : Nat) :
    stop (stop 0 (a * k) n) (b * k) n = stop 0 ((a + b) * k) n := by
  unfold stop
  rw [Nat.add_mul]
  omega

-- Moving to the next block resets the local offset without changing the global row.
def cursor (base i k n : Nat) : Nat × Nat :=
  let j := stop i k n
  if j = n then (base + n, 0) else (base, j)

theorem rowCount (base i k n : Nat) :
    (cursor base i k n).1 + (cursor base i k n).2 = base + stop i k n := by
  by_cases h : stop i k n = n <;> simp [cursor, h]

end TabRivet

-- The Rust test runs this entry point and checks the production cursor on every row.
def main : IO Unit := do
  for base in [0, 31, 4294967295, 5000000000] do
    for n in [1, 2, 7, 19, 65] do
      for width in [1, 2, 3, 8, 64, 128] do
        for i in [0:n] do
          let (nextBase, used) := TabRivet.cursor base i width n
          IO.println s!"{base} {i} {width} {n} {nextBase} {used}"
