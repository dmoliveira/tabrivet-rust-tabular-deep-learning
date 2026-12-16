import Std

namespace TabRivet.Stopping

-- Nonnegative losses in a common exact unit. Epoch one is always selected.
structure State where
  loss : Nat
  age : Nat

def step (margin : Nat) (s : State) (x : Nat) : State :=
  if x + margin < s.loss then ⟨x, 0⟩ else ⟨s.loss, s.age + 1⟩

-- On every common prefix, the margin checkpoint is within the margin
-- of the strict minimum and at least as old as the strict checkpoint.
def Related (margin : Nat) (a b : State) : Prop :=
  a.loss ≤ b.loss ∧ b.loss ≤ a.loss + margin ∧ a.age ≤ b.age

theorem newMinimum {m x : Nat} {a b : State} (h : Related m a b)
    (replace : x + m < b.loss) : x < a.loss := by
  unfold Related at h
  omega

theorem stepRelated {m : Nat} {a b : State} (h : Related m a b) (x : Nat) :
    Related m (step 0 a x) (step m b x) := by
  unfold Related at *
  unfold step
  split <;> split <;> simp only <;> omega

theorem history {m : Nat} {a b : State} (xs : List Nat) (h : Related m a b) :
    Related m (xs.foldl (step 0) a) (xs.foldl (step m) b) := by
  induction xs generalizing a b with
  | nil => exact h
  | cons x xs ih => exact ih (stepRelated h x)

-- If zero margin exhausts patience on a prefix, a positive margin
-- exhausts it there or has already stopped on a shorter prefix.
theorem noLater (first margin patience : Nat) (xs : List Nat)
    (stale : patience ≤ (xs.foldl (step 0) ⟨first, 0⟩).age) :
    patience ≤ (xs.foldl (step margin) ⟨first, 0⟩).age := by
  have initial : Related margin ⟨first, 0⟩ ⟨first, 0⟩ := by simp [Related]
  exact Nat.le_trans stale (history xs initial).2.2

def run (m p : Nat) (first : Nat) (rest : List Nat) : State × Nat :=
  rest.foldl (fun (s, n) x =>
    if 0 < p ∧ p ≤ s.age then (s, n) else (step m s x, n + 1)) (⟨first, 0⟩, 1)

end TabRivet.Stopping

open TabRivet.Stopping

def main : IO Unit := do
  for i in [0:1024] do
    let a := i % 4
    let b := i / 4 % 4
    let c := i / 16 % 4
    let d := i / 64 % 4
    let e := i / 256
    for m in [0:3] do
      for p in [0:4] do
        let (s, n) := run m p a [b,c,d,e]
        IO.println s!"{a} {b} {c} {d} {e} {m} {p} {n - s.age} {n} {s.loss}"
