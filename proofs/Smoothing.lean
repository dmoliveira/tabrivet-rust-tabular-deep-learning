import Std

/- Exact, unreduced hierarchical smoothing on an ordered list of classes.
   A pair holds (observed count, prior numerator). -/
namespace TabRivet.Smoothing

abbrev ClassMass := Nat × Nat

def numerator (d a : Nat) (x : ClassMass) : Nat :=
  x.1 * d + a * x.2

def denominator (d n a : Nat) : Nat := d * (n + a)

theorem total (xs : List ClassMass) (d a : Nat) :
    (xs.map (numerator d a)).sum =
      (xs.map Prod.fst).sum * d + a * (xs.map Prod.snd).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, ih, numerator, Nat.add_mul, Nat.mul_add]
    omega

theorem normalized (xs : List ClassMass) (d a : Nat)
    (prior : (xs.map Prod.snd).sum = d) :
    (xs.map (numerator d a)).sum =
      denominator d (xs.map Prod.fst).sum a := by
  rw [total, prior]
  simp [denominator, Nat.mul_add, Nat.mul_comm]

theorem denominator_pos (d n a : Nat) (hd : 0 < d) (ha : 0 < a) :
    0 < denominator d n a := by
  exact Nat.mul_pos hd (by omega)

theorem positive (d a : Nat) (x : ClassMass) (ha : 0 < a) (hp : 0 < x.2) :
    0 < numerator d a x := by
  have h := Nat.mul_pos ha hp
  simp only [numerator]
  omega

-- With zero observations each output probability is p/d, via cross multiplication.
theorem empty_probability (d a p : Nat) :
    numerator d a (0, p) * d = p * denominator d 0 a := by
  simp [numerator, denominator, Nat.mul_comm, Nat.mul_left_comm]

-- More directly, any pair of prior weights retains its ratio, including zeros.
theorem empty_ratio (d a p q : Nat) :
    numerator d a (0, p) * q = numerator d a (0, q) * p := by
  simp [numerator, Nat.mul_comm, Nat.mul_left_comm]

theorem equal_counts_ranking (d a c p q : Nat) (ha : 0 < a) :
    numerator d a (c, p) ≤ numerator d a (c, q) ↔ p ≤ q := by
  simp only [numerator, Nat.add_le_add_iff_left]
  exact Nat.mul_le_mul_left_iff ha

theorem equal_counts_strict_ranking (d a c p q : Nat) (ha : 0 < a) :
    numerator d a (c, p) < numerator d a (c, q) ↔ p < q := by
  simp only [numerator, Nat.add_lt_add_iff_left]
  exact Nat.mul_lt_mul_left ha

-- A uniform unit prior has d = number of classes and strength a = d.
theorem laplace_numerator (k c : Nat) :
    numerator k k (c, 1) = (c + 1) * k := by
  simp [numerator, Nat.add_mul]

theorem laplace_denominator (k n : Nat) :
    denominator k n k = (n + k) * k := by
  simp [denominator, Nat.mul_comm]

theorem laplace_total (counts : List Nat) :
    (counts.map (fun c => c + 1)).sum = counts.sum + counts.length := by
  induction counts with
  | nil => simp
  | cons c counts ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; omega

def cases : List (Nat × List ClassMass) :=
  [(1, [(0, 1), (0, 1)]),
   (3, [(0, 1), (0, 2), (0, 3)]),
   (2, [(4, 1), (1, 3)]),
   (5, [(2, 0), (2, 2), (2, 5)]),
   (4, [(0, 7)]),
   (3, [(3, 1), (0, 1), (2, 1)])]

end TabRivet.Smoothing

open TabRivet.Smoothing

def main : IO Unit := do
  for (a, xs) in cases do
    let counts := xs.map Prod.fst
    let priors := xs.map Prod.snd
    let d := priors.sum
    let n := counts.sum
    let row := [xs.length, n, d, a] ++ counts ++ priors ++
      xs.map (numerator d a) ++ [denominator d n a]
    IO.println (String.intercalate " " (row.map toString))
