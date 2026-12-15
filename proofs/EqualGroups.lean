import Std

namespace TabRivet.EqualGroups

structure Group (α : Type) where
  rows : List α
  nonempty : rows ≠ []

variable {α : Type}

def mean (f : α → Rat) (g : Group α) :=
  (g.rows.map f).sum / g.rows.length

def contribution (f : α → Rat) (g : Group α) :=
  (g.rows.map fun r => (1 / (g.rows.length : Rat)) * f r).sum

def weighted (f : α → Rat) (gs : List (Group α)) : Option Rat :=
  let mass := (gs.map (contribution fun _ => 1)).sum
  if mass = 0 then none else some ((gs.map (contribution f)).sum / mass)

private theorem scaleSum (xs : List α) (f : α → Rat) (k : Rat) :
    (xs.map fun r => k * f r).sum = k * (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons r xs ih => simp only [List.map_cons, List.sum_cons, ih, Rat.mul_add]

theorem contributionMean (f : α → Rat) (g : Group α) :
    contribution f g = mean f g := by
  unfold contribution mean
  rw [scaleSum, Rat.mul_comm, Rat.div_def, Rat.one_mul, Rat.div_def]

private theorem sumOnes (xs : List α) :
    (xs.map fun _ => (1 : Rat)).sum = xs.length := by
  induction xs with
  | nil => simp
  | cons r xs ih => simp only [List.map_cons, List.sum_cons, ih, List.length_cons,
      Rat.natCast_add, Rat.natCast_ofNat, Rat.add_comm]

theorem unitMass (g : Group α) : contribution (fun _ => 1) g = 1 := by
  rw [contributionMean, mean, sumOnes, Rat.div_def]
  exact Rat.mul_inv_cancel _ (by simp [g.nonempty])

theorem equalGroups (f : α → Rat) (gs : List (Group α)) (h : gs ≠ []) :
    weighted f gs = some ((gs.map (mean f)).sum / gs.length) := by
  have mass : contribution (fun _ : α => 1) = fun _ => 1 := funext unitMass
  simp [weighted, mass, sumOnes, h, funext (contributionMean f)]

def correct (b : Bool) : Rat := if b then 1 else 0

private theorem hits (xs : List Bool) :
    (xs.map correct).sum = (xs.count true : Rat) := by
  induction xs with
  | nil => simp
  | cons b xs ih => cases b <;> simp [correct, ih, Rat.add_comm, Rat.add_zero]

-- One group per observed true label.
theorem balancedAccuracy (gs : List (Group Bool)) (h : gs ≠ []) :
    weighted correct gs = some ((gs.map fun g =>
      (g.rows.count true : Rat) / g.rows.length).sum / gs.length) := by
  have rate : mean correct = fun g => (g.rows.count true : Rat) / g.rows.length := by
    funext g
    rw [mean, hits]
  rw [equalGroups correct gs h, rate]

end TabRivet.EqualGroups

open TabRivet.EqualGroups

private def fixture (n hits : Nat) : Group Bool :=
  ⟨(List.range (n + 1)).map (fun i => decide (i < hits)), by simp⟩

def main : IO Unit := do
  for a in [1:7] do
    for b in [1:7] do
      for x in [0:a+1] do
        for y in [0:b+1] do
          let some s := weighted correct [fixture (a-1) x, fixture (b-1) y]
            | throw (IO.userError "missing positive mass")
          IO.println s!"{a} {b} {x} {y} {s.num} {s.den}"
