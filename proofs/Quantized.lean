import Std

/- Integer arithmetic after packing. Assumes codes in [-127,127] and at
   least one ±127 per row. Does not model floating-point packing, square
   roots, normalization or whether compression preserves the ranking. -/
namespace TabRivet.Quantized

def Code (x : Int) : Prop := -127 ≤ x ∧ x ≤ 127
def I32 (x : Int) : Prop := -2147483648 ≤ x ∧ x ≤ 2147483647

theorem product_bounds (x y : Int) (hx : Code x) (hy : Code y) :
    -16129 ≤ x * y ∧ x * y ≤ 16129 := by
  rcases hx with ⟨hx₁, hx₂⟩
  rcases hy with ⟨hy₁, hy₂⟩
  by_cases xx : 0 ≤ x
  · have a := Int.mul_le_mul_of_nonneg_left hy₁ xx
    have b := Int.mul_le_mul_of_nonneg_left hy₂ xx
    simp only [Int.mul_neg] at a b
    omega
  · have xn : 0 ≤ -x := by omega
    have a := Int.mul_le_mul_of_nonneg_left hy₁ xn
    have b := Int.mul_le_mul_of_nonneg_left hy₂ xn
    simp only [Int.neg_mul, Int.mul_neg] at a b
    omega

def total : List Int → Int
  | [] => 0
  | x :: xs => x + total xs

theorem total_bounds (xs : List Int)
    (h : ∀ x ∈ xs, -16129 ≤ x ∧ x ≤ 16129) :
    -16129 * (xs.length : Int) ≤ total xs ∧
      total xs ≤ 16129 * (xs.length : Int) := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (by intro y hy; exact h y (by simp [hy]))
    simp only [total, List.length_cons]
    omega

theorem total_i32 (xs : List Int)
    (h : ∀ x ∈ xs, -16129 ≤ x ∧ x ≤ 16129)
    (n : xs.length ≤ 65536) : I32 (total xs) := by
  have b := total_bounds xs h
  have nn : (xs.length : Int) ≤ 65536 := by omega
  unfold I32
  omega

-- A list of pairs describes equal-length arrays zipped by index.
def products (ps : List (Int × Int)) : List Int :=
  ps.map fun p => p.1 * p.2

def Valid (ps : List (Int × Int)) : Prop :=
  ∀ p ∈ ps, Code p.1 ∧ Code p.2

theorem dot_bound (ps : List (Int × Int)) (h : Valid ps)
    (n : ps.length ≤ 65536) : I32 (total (products ps)) := by
  apply total_i32
  · intro x hx
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
    exact product_bounds p.1 p.2 (h p hp).1 (h p hp).2
  · simpa [products] using n

-- Any subset in the original order is safe: in particular every prefix,
-- and every chunk or collection of lanes. A permutation of such a subset is
-- also safe (apply dot_bound to it); each intermediate node of a regrouping
-- must contain each input term at most once.
theorem subset_bound (ps part : List (Int × Int)) (h : Valid ps)
    (n : ps.length ≤ 65536) (sub : part.Sublist ps) :
    I32 (total (products part)) := by
  apply dot_bound part
  · intro p hp
    exact h p (sub.subset hp)
  · exact Nat.le_trans sub.length_le n

theorem total_append (xs ys : List Int) :
    total (xs ++ ys) = total xs + total ys := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp [total, ih, Int.add_assoc]

-- An addition tree uses each leaf occurrence once. Its leaves can be any
-- permutation of any subset of the original paired array.
inductive SumTree where
  | zero
  | term (x y : Int)
  | add (left right : SumTree)

def leaves : SumTree → List (Int × Int)
  | .zero => []
  | .term x y => [(x, y)]
  | .add l r => leaves l ++ leaves r

def value : SumTree → Int
  | .zero => 0
  | .term x y => x * y
  | .add l r => value l + value r

theorem tree_value (t : SumTree) : value t = total (products (leaves t)) := by
  induction t with
  | zero => rfl
  | term x y => simp [value, leaves, products, total]
  | add l r hl hr =>
    simp [value, leaves, products, total_append, hl, hr]

theorem tree_bound (t : SumTree) (h : Valid (leaves t))
    (n : (leaves t).length ≤ 65536) : I32 (value t) := by
  rw [tree_value]
  exact dot_bound (leaves t) h n

def squares (xs : List Int) : List Int := xs.map fun x => x * x

-- CSR stores a product code only when it did not round to zero.
theorem skip_zero_codes (ps : List (Int × Int)) :
    total (products (ps.filter fun p => p.1 != 0)) = total (products ps) := by
  induction ps with
  | nil => rfl
  | cons p ps ih =>
    by_cases h : p.1 = 0 <;> simp [products, total, h] at * <;> exact ih

theorem skip_zero_squares (xs : List Int) :
    total (squares (xs.filter (· != 0))) = total (squares xs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : x = 0 <;> simp [squares, total, h] at * <;> exact ih

theorem square_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem squares_bound (xs : List Int) (h : ∀ x ∈ xs, Code x)
    (n : xs.length ≤ 65536) : I32 (total (squares xs)) := by
  apply total_i32
  · intro y hy
    obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
    exact product_bounds x x (h x hx) (h x hx)
  · simpa [squares] using n

theorem squares_nonneg (xs : List Int) : 0 ≤ total (squares xs) := by
  induction xs with
  | nil => simp [squares, total]
  | cons x xs ih =>
    have hx := square_nonneg x
    simp only [squares, List.map_cons, total] at *
    omega

theorem squares_positive (xs : List Int) (x : Int) (mem : x ∈ xs)
    (extreme : x = 127 ∨ x = -127) : 0 < total (squares xs) := by
  induction xs with
  | nil => simp at mem
  | cons y ys ih =>
    simp only [List.mem_cons] at mem
    simp only [squares, List.map_cons, total]
    have hy := square_nonneg y
    have ht := squares_nonneg ys
    rcases mem with rfl | mem
    · rcases extreme with rfl | rfl <;> simp_all [squares] <;> omega
    · have hp := ih mem
      simp only [squares] at hp
      omega

end TabRivet.Quantized

-- One line per fixture: dot, squared lengths, then interleaved coordinates.
open TabRivet.Quantized in
def main : IO Unit := do
  for width in [1, 2, 7, 15, 16, 17, 32, 63, 96, 127, 256] do
    for seed in [0:5] do
      let ps : List (Int × Int) := (List.range width).map fun j =>
        (Int.ofNat ((31 * j + 7 * seed) % 255) - 127,
         127 - Int.ofNat ((j * j + 43 * seed) % 255))
      let out := [total (products ps), total (squares (ps.map Prod.fst)),
                  total (squares (ps.map Prod.snd))]
      let fields := out ++ ps.flatMap (fun p => [p.1, p.2])
      IO.println (String.intercalate " " (fields.map toString))
