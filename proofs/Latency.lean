import Std

/- Use every timed call. A histogram skips complete buckets without
   changing which observation the nearest-rank percentile selects. -/
namespace TabRivet

def index (n p : Nat) := (n * p + 99) / 100 - 1

theorem nearestRank (n p : Nat) (nonempty : 0 < n) (lo : 0 < p) (hi : p ≤ 100) :
    100 * index n p < n * p ∧ n * p ≤ 100 * (index n p + 1) ∧ index n p < n := by
  have pos := Nat.mul_pos nonempty lo
  have bound := Nat.mul_le_mul_left n hi
  unfold index
  omega

-- The result is the bucket number and the rank within it. The end
-- sentinel is the length of the histogram, with an offset into the tail.
def bucket : List Nat → Nat → Nat × Nat
  | [], k => (0, k)
  | n :: ns, k =>
    if k < n then (0, k) else
      let rest := bucket ns (k - n)
      (rest.1 + 1, rest.2)

theorem hit (left right : List Nat) (n r : Nat) (inside : r < n) :
    bucket (left ++ n :: right) (left.sum + r) = (left.length, r) := by
  induction left with
  | nil => simp [bucket, inside]
  | cons a xs ih =>
    have skip : ¬ a + xs.sum + r < a := by omega
    have step : a + xs.sum + r - a = xs.sum + r := by omega
    simp only [List.cons_append, List.sum_cons, List.length_cons, bucket, skip,
      ite_false, step, ih]

theorem tail (ns : List Nat) (r : Nat) :
    bucket ns (ns.sum + r) = (ns.length, r) := by
  induction ns with
  | nil => simp [bucket]
  | cons a xs ih =>
    have skip : ¬ a + xs.sum + r < a := by omega
    have step : a + xs.sum + r - a = xs.sum + r := by omega
    simp only [List.sum_cons, List.length_cons, bucket, skip, ite_false, step, ih]

-- Removing the middle histogram leaves the lower tail before the upper
-- tail in the same file. Lower ranks do not change. An upper rank skips
-- all and only the counted observations.
theorem upperOffset (lower counted upper k : Nat)
    (above : lower + counted ≤ k) (fits : k < lower + counted + upper) :
    lower + (k - lower - counted) = k - counted ∧
    lower ≤ k - counted ∧ k - counted < lower + upper := by
  omega

end TabRivet

def main : IO Unit := do
  let sizes := (List.range 200).map Nat.succ ++ [1000000, 1000001, 4294967295, 18446744073709551615]
  for n in sizes do
    for p in [1, 50, 95, 99, 100] do
      let k := TabRivet.index n p
      for (a, b) in [(n, 0), (0, n), (k, 1), (n / 2, n / 4), (k, 0)] do
        let (i, r) := TabRivet.bucket [a, b] k
        IO.println s!"{n} {p} {k} {a} {b} {i} {r}"
