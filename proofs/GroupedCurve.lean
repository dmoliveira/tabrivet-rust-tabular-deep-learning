import Std

namespace TabRivet.GroupedCurve

-- A score has already been mapped to an order-preserving integer.
-- The next 16 bits index a population, and the low bit is the true label.
def pack (s g y : Nat) := s * 131072 + g * 2 + y

theorem fits (s g y : Nat) (hs : s < 2^32) (hg : g < 65536) (hy : y < 2) :
    pack s g y < 2^64 := by
  unfold pack
  omega

-- Nonnegative binary64 probabilities have a clear sign bit. The label
-- fits alongside the complete score if no group ID is needed.
def compact (s y : Nat) := s * 2 + y

theorem compactFits (s y : Nat) (hs : s < 2^63) (hy : y < 2) :
    compact s y < 2^64 ∧ compact s y / 2 = s ∧ compact s y % 2 = y := by
  unfold compact
  omega

theorem compactOrder (a b y z : Nat) (less : a < b) (hy : y < 2) :
    compact a y < compact b z := by
  unfold compact
  omega

theorem wideFits (s g y : Nat) (hs : s < 2^63) (hg : g < 65536) (hy : y < 2) :
    pack s g y < 2^128 := by
  unfold pack
  omega

theorem decode (s g y : Nat) (hg : g < 65536) (hy : y < 2) :
    pack s g y / 131072 = s ∧
    pack s g y / 2 % 65536 = g ∧
    pack s g y % 2 = y := by
  unfold pack
  omega

theorem scoreFirst (a b g h y z : Nat) (less : a < b) (hg : g < 65536) (hy : y < 2) :
    pack a g y < pack b h z := by
  unfold pack
  omega

theorem groupNext (s g h y z : Nat) (less : g < h) (hy : y < 2) :
    pack s g y < pack s h z := by
  unfold pack
  omega

-- Processing a pooled tie as two consecutive blocks would erroneously
-- promote positives from the first block over negatives from the second.
def credit (above p n : Nat) := n * (2 * above + p)

theorem pooled (above p n q m : Nat) :
    credit above (p+q) (n+m) + m*p =
    credit above p n + credit (above+p) q m + n*q := by
  simp only [credit, Nat.add_mul, Nat.mul_add, Nat.two_mul]
  omega

def ordered (bits : Nat) :=
  if bits ≤ 2^31 then (bits % 2^31) + 2^31 else 2^32 - 1 - bits

theorem signedZero : ordered 0 = ordered (2^31) := by decide

end TabRivet.GroupedCurve

open TabRivet.GroupedCurve

def main : IO Unit := do
  for bits in [0, 1, 0x3f800000, 0x7f7fffff, 0x80000000, 0x80000001, 0xbf800000, 0xff7fffff] do
    for group in [0, 1, 2, 1023, 1024, 65535] do
      for y in [0, 1] do
        IO.println s!"{bits} {group} {y} {pack (ordered bits) group y}"
  for bits in [0, 1, 0x0010000000000000, 0x3fe0000000000000, 0x3fe0000000000001,
      0x3fefffffffffffff, 0x3ff0000000000000, 0x8000000000000000] do
    let score := if bits == 2^63 then 0 else bits
    for group in [0, 1, 2, 1023, 1024, 65535] do
      for y in [0, 1] do
        let key := if group == 0 then compact score y else pack score group y
        IO.println s!"{bits} {group} {y} {key}"
