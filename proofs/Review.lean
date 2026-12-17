import Std

namespace Review

def u64Max : Nat := 2^64 - 1
def u128Max : Nat := 2^128 - 1

def budget (n q : Nat) := n * q / 100
def lower (a m : Nat) := m - a  -- Nat subtraction saturates at zero.
def upper (b m : Nat) := min m b

theorem budget_floor (n q : Nat) (hq : 1 ≤ q ∧ q ≤ 100) :
    100 * budget n q ≤ n*q ∧ n*q < 100 * (budget n q + 1) ∧ budget n q ≤ n := by
  have := Nat.mul_le_mul_left n hq.2
  unfold budget
  omega

-- Pooling can recover one place at each merge of two nonempty lists.
-- The result concerns review places, not the number of positives found.
theorem separate_budgets (sizes : List Nat) (q : Nat) :
    (sizes.map (fun n => budget n q)).sum ≤ budget sizes.sum q ∧
    budget sizes.sum q ≤ (sizes.map (fun n => budget n q)).sum + (sizes.length - 1) := by
  induction sizes with
  | nil => simp [budget]
  | cons n tail ih =>
    cases tail with
    | nil => simp [budget]
    | cons m rest =>
      simp only [List.sum_cons, List.map_cons, List.length_cons, budget, Nat.add_mul] at *
      omega

-- A prefix with x positives must contain exactly m - x negatives.
def Possible (a b m x : Nat) : Prop :=
  ∃ y, y ≤ a ∧ x ≤ b ∧ x + y = m

theorem possible_iff (a b m x : Nat) :
    Possible a b m x ↔ lower a m ≤ x ∧ x ≤ upper b m := by
  unfold Possible lower upper
  constructor
  · rintro ⟨y, hy, hx, h⟩
    omega
  · intro h
    exact ⟨m - x, by omega, by omega, by omega⟩

theorem attainable (a b m : Nat) (hm : m ≤ a + b) :
    Possible a b m (lower a m) ∧ Possible a b m (upper b m) := by
  rw [possible_iff, possible_iff]
  unfold lower upper
  omega

-- Unreduced fraction; the empty tie contributes zero, encoded as 0/1.
def expected (a b m : Nat) : Nat × Nat := (m*b, max 1 (a+b))

-- In a uniform ordering, swapping positions is a bijection, so each
-- position is positive in the same number `hits` of the `orders` orders.
-- Counting positive cells in all columns gives the balance equation.
theorem uniform_mean (a b m orders hits : Nat) (hne : 0 < a+b)
    (balance : (a+b)*hits = orders*b) :
    (m*hits) * (expected a b m).2 = orders * (expected a b m).1 := by
  simp only [expected, Nat.max_eq_right hne]
  calc
    _ = m * ((a+b)*hits) := by ac_rfl
    _ = orders * (m*b) := by rw [balance]; ac_rfl

theorem expected_bounds (a b m : Nat) (hm : m ≤ a+b) :
    lower a m * (a+b) ≤ m*b ∧ m*b ≤ upper b m * (a+b) := by
  unfold lower upper
  constructor
  · by_cases h : a ≤ m
    · have h₁ := Nat.mul_le_mul_right a (show m-a ≤ b by omega)
      have h₂ := Nat.mul_le_mul_right b h
      rw [Nat.mul_add, Nat.sub_mul m a b]
      rw [Nat.mul_comm b a] at h₁
      omega
    · simp [Nat.sub_eq_zero_of_le (by omega : m ≤ a)]
  · cases Nat.le_total m b with
    | inl h =>
      rw [Nat.min_eq_left h]
      exact Nat.mul_le_mul_left m (by omega)
    | inr h =>
      rw [Nat.min_eq_right h, Nat.mul_comm b (a+b)]
      exact Nat.mul_le_mul_right b hm

theorem product_safe {x y : Nat} (hx : x ≤ u64Max) (hy : y ≤ u64Max) :
    x*y ≤ u128Max :=
  Nat.le_trans (Nat.mul_le_mul hx hy) (by decide)

theorem products_safe (n q a b m : Nat) (hn : n ≤ u64Max)
    (hq : 1 ≤ q ∧ q ≤ 100) (ht : a+b ≤ n) (hm : m ≤ a+b) :
    n*q ≤ u128Max ∧ m*b ≤ u128Max ∧
    lower a m * (a+b) ≤ u128Max ∧ upper b m * (a+b) ≤ u128Max := by
  unfold lower upper
  exact ⟨product_safe hn (Nat.le_trans hq.2 (by decide)),
    product_safe (by omega) (by omega), product_safe (by omega) (by omega),
    product_safe (by omega) (by omega)⟩

-- `before` rows rank strictly ahead of the tie.
def fixture (n q before a b : Nat) : String :=
  let k := budget n q
  let m := min (k - before) (a+b)
  let (num, den) := expected a b m
  s!"{n} {q} {before} {a} {b} {k} {m} {lower a m} {upper b m} {num} {den}"

end Review

open Review

def main : IO Unit := do
  for line in [
    fixture 0 1 0 0 0,
    fixture 9 10 0 5 4,
    fixture 10 30 3 2 5,
    fixture 11 50 2 4 3,
    fixture 12 75 4 2 6,
    fixture 8 50 1 5 2,
    fixture 7 100 1 4 1,
    fixture 5 40 0 5 0,
    fixture 5 40 0 0 5,
    fixture u64Max 100 0 0 u64Max
  ] do IO.println line
