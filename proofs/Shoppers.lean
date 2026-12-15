import Std

namespace TabRivet.Shoppers

structure Peer where
  row : Nat
  shared : Nat
  length : Nat

-- Squared binary cosine for a query of length q.
def score (q : Nat) (a : Peer) : Rat :=
  (a.shared ^ 2 : Nat) / ((a.length * q : Nat) : Rat)

def cross (a b : Peer) := a.shared ^ 2 * b.length

def cmp (a b : Peer) :=
  (compare (cross b a) (cross a b)).then (compare a.row b.row)

variable {q : Nat} {a b c : Peer}

theorem cancelQuery (hq : 0 < q) (ha : 0 < a.length) (hb : 0 < b.length) :
    score q a < score q b ↔ cross a b < cross b a := by
  have pos {n : Nat} (h : 0 < n) : (0 : Rat) < ((n * q : Nat) : Rat) := by
    exact_mod_cast Nat.mul_pos h hq
  unfold score cross
  have scale (x y z : Rat) : x / y * z = x * z / y := by
    rw [Rat.mul_comm, Rat.div_def, ← Rat.mul_assoc, Rat.mul_comm z, Rat.div_def]
  rw [Rat.div_lt_iff (pos ha), scale, Rat.lt_div_iff (pos hb)]
  simp only [← Rat.natCast_mul, Rat.natCast_lt_natCast, ← Nat.mul_assoc,
    Nat.mul_lt_mul_right hq]

theorem bestFirst (hq : 0 < q) (ha : 0 < a.length) (hb : 0 < b.length) :
    cmp a b = .lt ↔ score q b < score q a ∨ score q b = score q a ∧ a.row < b.row := by
  rw [cmp, Ordering.then_eq_lt, Nat.compare_eq_lt, Nat.compare_eq_eq, Nat.compare_eq_lt,
      Rat.le_antisymm_iff, ← Rat.not_lt, ← Rat.not_lt,
      cancelQuery hq ha hb, cancelQuery hq hb ha]
  omega

theorem cmpTrans (ha : 0 < a.length) (hb : 0 < b.length) (hc : 0 < c.length)
    (ab : cmp a b = .lt) (bc : cmp b c = .lt) : cmp a c = .lt := by
  rw [bestFirst Nat.zero_lt_one ha hb] at ab
  rw [bestFirst Nat.zero_lt_one hb hc] at bc
  rw [bestFirst Nat.zero_lt_one ha hc]
  grind

theorem fitsU64 (hs : a.shared ≤ 4096) (hl : b.length ≤ 4096) :
    cross a b ≤ 4096 ^ 3 ∧ 4096 ^ 3 < 2 ^ 64 := by
  exact ⟨Nat.mul_le_mul (Nat.pow_le_pow_left hs 2) hl, by decide⟩

end TabRivet.Shoppers

open TabRivet.Shoppers

def main : IO Unit := do
  -- (query length, left, right). The near-tie differs by one cross-product unit.
  let cases : List (Nat × Peer × Peer) := [
    (1, ⟨1, 1, 4096⟩, ⟨2, 1, 4095⟩),
    (64, ⟨9, 1, 1⟩, ⟨2, 64, 4096⟩),
    (64, ⟨1, 1, 1⟩, ⟨2, 64, 4096⟩),
    (2047, ⟨9, 2046, 4091⟩, ⟨2, 2047, 4095⟩),
    (4096, ⟨9, 4096, 4096⟩, ⟨2, 4095, 4095⟩),
    (4096, ⟨9, 4096, 4096⟩, ⟨9, 4096, 4096⟩)]
  for (q, a, b) in cases do
    let order := if score q b < score q a then Ordering.lt
      else if score q a < score q b then .gt else compare a.row b.row
    let code := match order with | .lt => 0 | .eq => 1 | .gt => 2
    IO.println s!"{a.row} {a.shared} {a.length} {b.row} {b.shared} {b.length} {code}"
