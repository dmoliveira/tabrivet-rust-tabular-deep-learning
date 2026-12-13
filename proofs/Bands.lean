import Std

/- Fixed-point model of a pair of quantile estimates in either order.
   Both estimates and the label use the same units. -/
namespace TabRivet

def expansion (a b y : Int) : Int :=
  max (max (min a b - y) (y - max a b)) 0

theorem nonnegative (a b y : Int) : 0 ≤ expansion a b y := by
  unfold expansion
  omega

theorem containsBoth (a b r : Int) (hr : 0 ≤ r) :
    min a b - r ≤ a ∧ a ≤ max a b + r ∧
    min a b - r ≤ b ∧ b ≤ max a b + r := by
  omega

theorem coversIff (a b y r : Int) (hr : 0 ≤ r) :
    expansion a b y ≤ r ↔ min a b - r ≤ y ∧ y ≤ max a b + r := by
  unfold expansion
  omega

theorem crossing (a b y : Int) : expansion a b y = expansion b a y := by
  unfold expansion
  omega

end TabRivet

def main : IO Unit := do
  let values : List Int := [-(2^32), -12, -3, -1, 0, 1, 2, 7, 2^32]
  for a in values do
    for b in values do
      for y in values do
        IO.println s!"{a} {b} {y} {TabRivet.expansion a b y}"
