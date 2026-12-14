import Std

namespace TabRivet.Discovery

-- Missing relevance has grade zero. History records membership only.
variable (grade : Nat → Nat) (seen : Nat → Bool)

def positives (ids : List Nat) : List Nat :=
  ids.filter fun i => grade i > 0

def repeats (ids : List Nat) : Nat :=
  ((positives grade ids).filter seen).length

def firstTime (ids : List Nat) : Nat :=
  ((positives grade ids).filter fun i => !seen i).length

theorem splitPositives (ids : List Nat) :
    repeats grade seen ids + firstTime grade seen ids = (positives grade ids).length := by
  unfold repeats firstTime
  generalize positives grade ids = xs
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    cases h : seen i <;> simp [h] <;> omega

theorem gradedOnce (i : Nat) (h : grade i > 0) :
    repeats grade seen [i] + firstTime grade seen [i] = 1 := by
  rw [splitPositives]
  simp [positives, h]

-- Cut the original list before testing relevance or history.
theorem splitHits (ranked : List Nat) (k : Nat) :
    repeats grade seen (ranked.take k) + firstTime grade seen (ranked.take k) =
      (positives grade (ranked.take k)).length :=
  splitPositives grade seen _

end TabRivet.Discovery

open TabRivet.Discovery

-- Set bits mean present. Grades vary by ID to distinguish counts from gains.
def main : IO Unit := do
  let catalog := List.range 4
  let ranked := [2, 0, 3, 1]
  for r in [1:16] do
    let grade := fun i => if r.testBit i then i + 1 else 0
    for h in [:16] do
      let seen := h.testBit
      let rp := repeats grade seen catalog
      let np := firstTime grade seen catalog
      for k in [1:5] do
        let ids := ranked.take k
        let rh := repeats grade seen ids
        let nh := firstTime grade seen ids
        let fields := [r, h, k, rp, np, rh, nh, min 1 rh, min 1 nh]
        IO.println (String.intercalate " " (fields.map toString))
