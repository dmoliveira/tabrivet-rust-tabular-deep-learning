import Std

namespace TabRivet.GroupedCurve

-- A score has already been mapped to an order-preserving 32-bit integer.
-- The next 16 bits index a population, and the low bit is the true label.
def pack (s g y : Nat) := s * 131072 + g * 2 + y

theorem fits (s g y : Nat) (hs : s < 2^32) (hg : g < 65536) (hy : y < 2) :
    pack s g y < 2^64 := by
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
