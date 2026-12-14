import Std

/- Exact half-vote units for a source and two distinct peers. A basket
   records presence only. The final rational denominator is twice the
   number of eligible baskets, not the number containing the source. -/
namespace TabRivet.Votes

abbrev Basket := Bool × Bool × Bool

def eligible (b : Basket) : Bool := b.1 && (b.2.1 || b.2.2)

def left (b : Basket) : Nat :=
  if eligible b && b.2.1 then if b.2.2 then 1 else 2 else 0

def right (b : Basket) : Nat :=
  if eligible b && b.2.2 then if b.2.1 then 1 else 2 else 0

def voters : List Basket → Nat
  | [] => 0
  | b :: bs => (if eligible b then 1 else 0) + voters bs

def totals : List Basket → Nat × Nat
  | [] => (0, 0)
  | b :: bs => (left b + (totals bs).1, right b + (totals bs).2)

-- A basket that does not contain the source cannot change either average.
theorem absentIgnored (l r : Bool) (bs : List Basket) :
    voters ((false, l, r) :: bs) = voters bs ∧
    totals ((false, l, r) :: bs) = totals bs := by
  simp [voters, totals, left, right, eligible]

theorem basketMass (b : Basket) :
    left b + right b = 2 * (if eligible b then 1 else 0) := by
  rcases b with ⟨s, l, r⟩
  cases s <;> cases l <;> cases r <;> decide

-- This is the exact rational unit-mass statement before truncation:
-- (left total)/(2*voters) + (right total)/(2*voters) = 1
-- whenever voters > 0. It also covers inactive histories (zero numerator).
theorem aggregateMass (bs : List Basket) :
    (totals bs).1 + (totals bs).2 = 2 * voters bs := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    have h := basketMass b
    simp only [totals, voters] at *
    omega

theorem inactiveZero (bs : List Basket) (h : voters bs = 0) :
    (totals bs).1 = 0 ∧ (totals bs).2 = 0 := by
  have mass := aggregateMass bs
  omega

theorem rationalMass (bs : List Basket) (h : 0 < voters bs) :
    ((totals bs).1 : Rat) / (2 * voters bs : Nat) +
      ((totals bs).2 : Rat) / (2 * voters bs : Nat) = 1 := by
  have nonzero : ((2 * voters bs : Nat) : Rat) ≠ 0 := by
    exact_mod_cast (show 2 * voters bs ≠ 0 by omega)
  rw [Rat.div_def, Rat.div_def, ← Rat.add_mul]
  have mass := aggregateMass bs
  have castMass : ((totals bs).1 : Rat) + ((totals bs).2 : Rat) =
      ((2 * voters bs : Nat) : Rat) := by
    exact_mod_cast mass
  rw [castMass, Rat.mul_inv_cancel _ nonzero]

theorem singletonIgnored (bs : List Basket) :
    voters ((true, false, false) :: bs) = voters bs ∧
    totals ((true, false, false) :: bs) = totals bs := by
  simp [voters, totals, left, right, eligible]

-- Explicit multi-basket rational example: 3/4 + 1/4 = 1.
theorem multiBasketExample :
    voters [(true, true, false), (true, true, true), (true, false, false)] = 2 ∧
    totals [(true, true, false), (true, true, true), (true, false, false)] = (3, 1) := by
  decide

def basket (mask source : Nat) : Basket :=
  (mask.testBit source, mask.testBit ((source + 1) % 3),
    mask.testBit ((source + 2) % 3))

end TabRivet.Votes

open TabRivet.Votes

-- All 8^3 ordered histories and all three sources, including empty rows.
def main : IO Unit := do
  for a in [:8] do
    for b in [:8] do
      for c in [:8] do
        for source in [:3] do
          let bs := [basket a source, basket b source, basket c source]
          let t := totals bs
          IO.println s!"{a} {b} {c} {source} {voters bs} {t.1} {t.2}"
