import Std

/- Integer Huber loss, scaled by two, and its signed clipped gradient.
   The theorems assume a positive integer threshold. -/
namespace TabRivet.Huber

def gradient (e δ : Int) : Int :=
  if e < -δ then -δ else if δ < e then δ else e

def twiceLoss (e δ : Int) : Int :=
  if -δ ≤ e ∧ e ≤ δ then e * e else 2 * δ * (Int.natAbs e : Int) - δ * δ

theorem gradientBound (e δ : Int) (positive : 0 < δ) :
    -δ ≤ gradient e δ ∧ gradient e δ ≤ δ := by
  unfold gradient
  repeat split <;> omega

theorem gradientOdd (e δ : Int) (positive : 0 < δ) :
    gradient (-e) δ = -gradient e δ := by
  unfold gradient
  repeat split <;> omega

theorem gradientMonotone (a b δ : Int) (positive : 0 < δ) (h : a ≤ b) :
    gradient a δ ≤ gradient b δ := by
  unfold gradient
  repeat split <;> omega

theorem gradientAtJoins (δ : Int) (positive : 0 < δ) :
    gradient δ δ = δ ∧ gradient (-δ) δ = -δ := by
  unfold gradient
  constructor <;> repeat split <;> omega

end TabRivet.Huber

/- Residual e increases from -40 to 40 (outer loop); for each residual,
   threshold δ increases from 1 to 12 (inner loop). Columns: e δ 2*loss gradient. -/
def main : IO Unit := do
  for i in [0:81] do
    let e : Int := (i : Int) - 40
    for j in [0:12] do
      let δ : Int := (j : Int) + 1
      IO.println s!"{e} {δ} {TabRivet.Huber.twiceLoss e δ} {TabRivet.Huber.gradient e δ}"
