import Std

/- In a descending scan of distinct binary logits, each new negative loses
   to every earlier positive and ties every positive at the same threshold.
   Work in half-wins to keep the numerator integral. -/
namespace TabRivet

def credit (above tied neg : Nat) := neg * (2 * above + tied)

theorem exactCredit (above tied neg : Nat) :
    credit above tied neg = 2 * (neg * above) + neg * tied := by
  unfold credit
  rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm neg 2, Nat.mul_assoc]

theorem advanceBound (wins p n pos neg : Nat) (h : wins ≤ n * (2 * p)) :
    wins + credit p pos neg ≤ (n + neg) * (2 * (p + pos)) := by
  rw [Nat.add_mul]
  exact Nat.add_le_add
    (Nat.le_trans h (Nat.mul_le_mul_left n (by omega)))
    (Nat.mul_le_mul_left neg (by omega))

theorem fitsU128 (wins p n : Nat) (h : wins ≤ n * (2 * p))
    (fits : p + n < 2^64) : wins < 2^128 := by
  have square : n * (2 * p) ≤ (p + n) * (p + n) := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.mul_comm p n, ← Nat.mul_assoc,
        Nat.mul_comm n 2, Nat.mul_assoc]
    omega
  have bound : (p + n) * (p + n) < 2^64 * 2^64 := Nat.mul_self_lt_mul_self fits
  exact Nat.lt_of_le_of_lt (Nat.le_trans h square) bound

end TabRivet

def main : IO Unit := do
  let counts : List Nat := [0, 1, 2, 7, 31, 65536, 2^32 - 1, 2^62 - 1]
  for above in counts do
    for tied in counts do
      for neg in counts do
        IO.println s!"{above} {tied} {neg} {TabRivet.credit above tied neg}"
