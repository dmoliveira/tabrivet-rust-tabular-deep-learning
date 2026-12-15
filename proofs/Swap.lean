import Std

namespace TabRivet

/- `rest` sums all unaffected rows. Subtract in Int so either position
   can carry the larger discount, including a zero beyond the cutoff. -/
def swapDelta (rest gh gl dh dl : Nat) : Nat :=
  let before := rest + gh * dh + gl * dl
  let after := rest + gh * dl + gl * dh
  Int.natAbs ((before : Int) - after)

theorem swap_factor (rest gh gl dh dl : Nat) (h : gl ≤ gh) :
    swapDelta rest gh gl dh dl = (gh - gl) * Int.natAbs ((dh : Int) - dl) := by
  have diff :
      ((rest + gh * dh + gl * dl : Nat) : Int) - (rest + gh * dl + gl * dh : Nat) =
        ((gh - gl : Nat) : Int) * ((dh : Int) - dl) := by
    simp only [Int.natCast_add, Int.natCast_mul, Int.ofNat_sub h, Int.sub_mul, Int.mul_sub]
    omega
  exact (congrArg Int.natAbs diff).trans (Int.natAbs_mul _ _)

theorem swap_equal_discounts (rest gh gl d : Nat) : swapDelta rest gh gl d d = 0 := by
  simp [swapDelta]

end TabRivet

def main : IO Unit := do
  let grades := [0, 1, 2, 7, 30, 31]
  let discounts := [0, 1, 430677, 500000, 630930, 1000000]
  for high in grades do
    for low in grades do
      if low ≤ high then
        for dh in discounts do
          for dl in discounts do
            let delta := TabRivet.swapDelta 17 (2^high - 1) (2^low - 1) dh dl
            IO.println s!"{high} {low} {dh} {dl} {delta}"
