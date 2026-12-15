import Std

namespace TabRivet.WeightLaws

-- The class factor, if present, has already been selected by original label.
structure Row where
  weight : Rat
  factor : Option Rat
  loss : Rat
  nonneg : 0 ≤ weight
  positive : 0 < factor.getD 1

def effective (r : Row) := r.weight * r.factor.getD 1
def term (r : Row) := effective r * r.loss
def mass (xs : List Row) := (xs.map effective).sum

def objective (xs : List Row) : Option Rat :=
  if mass xs = 0 then none else some ((xs.map term).sum / mass xs)

theorem massNonneg (xs : List Row) : 0 ≤ mass xs := by
  induction xs with
  | nil => exact Rat.le_refl
  | cons r xs ih =>
    exact Rat.add_nonneg (Rat.mul_nonneg r.nonneg (Rat.le_of_lt r.positive)) ih

theorem massZero (xs : List Row) : mass xs = 0 ↔ ∀ r ∈ xs, r.weight = 0 := by
  induction xs with
  | nil => simp [mass]
  | cons r xs ih =>
    change effective r + mass xs = 0 ↔ _
    rw [List.forall_mem_cons, ← ih]
    have hn := massNonneg xs
    have hr : 0 ≤ effective r := Rat.mul_nonneg r.nonneg (Rat.le_of_lt r.positive)
    have e : effective r = 0 ↔ r.weight = 0 := by
      simp [effective, Rat.mul_eq_zero, Rat.ne_of_gt r.positive]
    rw [← e]
    grind

-- Only the scalar reduction changes here; other logits and losses stay fixed.
theorem zeroRow (before after : List Row) (r : Row) (h : r.weight = 0) :
    objective (before ++ r :: after) = objective (before ++ after) := by
  simp [objective, mass, List.sum_append, term, effective, h, Rat.zero_add]

def scale (k : Rat) (hk : 0 < k) (r : Row) : Row :=
  { r with weight := k * r.weight, nonneg := Rat.mul_nonneg (Rat.le_of_lt hk) r.nonneg }

private theorem scaleSum (xs : List Row) (k : Rat) (hk : 0 < k) (f : Row → Rat)
    (law : ∀ r, f (scale k hk r) = k * f r) :
    ((xs.map (scale k hk)).map f).sum = k * (xs.map f).sum := by
  induction xs with
  | nil => simp
  | cons r xs ih => simp only [List.map_cons, List.sum_cons, ih, law, Rat.mul_add]

theorem rescale (xs : List Row) (k : Rat) (hk : 0 < k) :
    objective (xs.map (scale k hk)) = objective xs := by
  have nz := Rat.ne_of_gt hk
  unfold objective mass
  rw [scaleSum xs k hk effective (by intro r; simp [effective, scale, Rat.mul_assoc]),
      scaleSum xs k hk term (by intro r; simp [term, effective, scale, Rat.mul_assoc])]
  simp only [Rat.mul_eq_zero, nz, false_or]
  split
  · rfl
  · rw [Rat.mul_comm k (xs.map term).sum, Rat.mul_comm k (xs.map effective).sum,
        Rat.div_def, Rat.inv_mul_rev, ← Rat.mul_assoc, Rat.mul_assoc _ k k⁻¹,
        Rat.mul_inv_cancel k nz, Rat.mul_one, Rat.div_def]

structure Progress (State : Type) where
  optimizer : State
  rows : Nat
  batches : Nat
  updates : Nat
  skips : Nat

variable {State : Type} (step : State → Rat → State) (p : Progress State)

def consume (xs : List Row) : Progress State :=
  let next := { p with rows := p.rows + xs.length, batches := p.batches + 1 }
  match objective xs with
  | none => { next with skips := p.skips + 1 }
  | some loss => { next with optimizer := step p.optimizer loss, updates := p.updates + 1 }

theorem skipZero (xs : List Row) (h : ∀ r ∈ xs, r.weight = 0) :
    consume step p xs =
      { p with rows := p.rows + xs.length, batches := p.batches + 1, skips := p.skips + 1 } := by
  simp [consume, objective, (massZero xs).mpr h]

theorem updatePositive (xs : List Row) (h : 0 < mass xs) :
    (consume step p xs).updates = p.updates + 1 ∧
    (consume step p xs).optimizer = step p.optimizer ((xs.map term).sum / mass xs) := by
  simp [consume, objective, Rat.ne_of_gt h]

theorem accounted (xs : List Row) (h : p.updates + p.skips = p.batches) :
    let q := consume step p xs
    q.updates + q.skips = q.batches := by
  simp only [consume]
  split <;> simp <;> omega

end TabRivet.WeightLaws

open TabRivet.WeightLaws

-- Fixed losses 1, 0, 4 and three different true-label factors. Distinguish
-- an update at loss zero from a skip by printing denominator zero for none.
def main : IO Unit := do
  for a in [0:6] do
    for b in [0:6] do
      for c in [0:6] do
        let xs : List Row :=
          [⟨a, some 3, 1, Rat.natCast_nonneg, by decide⟩,
           ⟨b, some 1, 0, Rat.natCast_nonneg, by decide⟩,
           ⟨c, some 2, 4, Rat.natCast_nonneg, by decide⟩]
        match objective xs with
        | none => IO.println s!"{a} {b} {c} 0 0"
        | some loss => IO.println s!"{a} {b} {c} {loss.num} {loss.den}"
