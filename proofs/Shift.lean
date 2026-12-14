import Std

namespace TabRivet.Shift

-- Each bin holds (training count × m, comparison count × n), where
-- n and m are the row counts. Each side therefore sums to n × m.
abbrev Bins := List (Nat × Nat)

def reference : Bins → Nat
  | [] => 0
  | (a, _) :: xs => a + reference xs

def incoming : Bins → Nat
  | [] => 0
  | (_, b) :: xs => b + incoming xs

def increases : Bins → Nat
  | [] => 0
  | (a, b) :: xs => (b - a) + increases xs

def absolute : Bins → Nat
  | [] => 0
  | (a, b) :: xs => (a - b) + (b - a) + absolute xs

theorem balance (xs : Bins) :
    2 * increases xs + reference xs = absolute xs + incoming xs := by
  induction xs with
  | nil => rfl
  | cons bin xs ih =>
    rcases bin with ⟨a, b⟩
    simp only [increases, reference, absolute, incoming]
    omega

-- Thus summing just positive gains computes half the L1 distance.
theorem halfL1 (xs : Bins) (equal : reference xs = incoming xs) :
    2 * increases xs = absolute xs := by
  have := balance xs
  omega

-- Merging a set of bins into one rare channel can only hide changes.
-- If all these levels are unseen, merging them is exact.
theorem pool (xs : Bins) :
    incoming xs - reference xs ≤ increases xs ∧ increases xs ≤ incoming xs := by
  induction xs with
  | nil => simp [incoming, reference, increases]
  | cons bin xs ih =>
    rcases bin with ⟨a, b⟩
    simp only [increases, reference, incoming]
    omega

theorem unseen (xs : Bins) (empty : reference xs = 0) :
    increases xs = incoming xs := by
  have := pool xs
  omega

theorem fits (xs : Bins) (n m : Nat) (sum : incoming xs = n * m)
    (hn : n < 2^64) (hm : m < 2^64) : increases xs < 2^128 := by
  have size : n * m < 2^64 * 2^64 := Nat.mul_lt_mul_of_lt_of_lt hn hm
  exact Nat.lt_of_le_of_lt (pool xs).2 (sum ▸ size)

-- Return the independent half-L1 numerator for two rare levels, one
-- frequent level, a missing value and previously unseen values.
def numerator (n m : Nat) (counts : Bins) :=
  absolute (counts.map fun (a,b) => (a * m, b * n)) / 2

end TabRivet.Shift

open TabRivet.Shift

def main : IO Unit := do
  for a in [1:5] do
    for b in [1:5] do
      for x in [:5] do
        for y in [:5] do
          for u in [:4] do
            let n := a + b + 7
            let m := x + y + u + 4
            let rest := [(5,3), (2,1), (0,u)]
            let raw := numerator n m ((a,x) :: (b,y) :: rest)
            let encoded := numerator n m ((a+b,x+y) :: rest)
            IO.println s!"{a} {b} {x} {y} {u} {raw} {encoded}"
