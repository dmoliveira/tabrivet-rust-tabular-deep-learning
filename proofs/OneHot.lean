import Std

namespace TabRivet.OneHot

-- Missing (0) and rare (1) are ordinary IDs. Only none means unseen.
structure Block where
  width : Nat
  reserved : 2 ≤ width
  id : Option (Fin width)

def expand (b : Block) : List Nat :=
  match b.id with
  | none => List.replicate b.width 0
  | some i => List.replicate i.val 0 ++ [1] ++ List.replicate (b.width - i.val - 1) 0

theorem expand_length (b : Block) : (expand b).length = b.width := by
  unfold expand
  split <;> simp <;> omega

-- Scan the dense categorical suffix, numbering columns after the numeric prefix.
def nonzero : Nat → List Nat → List Nat
  | _, [] => []
  | k, x :: xs =>
    if x = 0 then nonzero (k + 1) xs else k :: nonzero (k + 1) xs

theorem skipZeros (k n : Nat) (xs : List Nat) :
    nonzero k (List.replicate n 0 ++ xs) = nonzero (k + n) xs := by
  induction n generalizing k with
  | zero => simp
  | succ n ih =>
    simp only [List.replicate_succ, List.cons_append, nonzero, ite_true, ih]
    rw [show k + 1 + n = k + (n + 1) by omega]

def encode : Nat → List Block → List Nat
  | _, [] => []
  | k, b :: bs =>
    let tail := encode (k + b.width) bs
    match b.id with
    | none => tail
    | some i => (k + i.val) :: tail

theorem dense_equiv (k : Nat) (bs : List Block) :
    nonzero k (bs.flatMap expand) = encode k bs := by
  induction bs generalizing k with
  | nil => rfl
  | cons b bs ih =>
    cases h : b.id with
    | none => simp [expand, encode, h, skipZeros, ih]
    | some i =>
      simp [expand, encode, h, List.append_assoc, skipZeros, nonzero, ih]
      rw [show k + i.val + 1 + (b.width - i.val - 1) = k + b.width by omega]

theorem bounds (k : Nat) (bs : List Block) :
    ∀ j ∈ encode k bs, k ≤ j ∧ j < k + (bs.flatMap expand).length := by
  induction bs generalizing k with
  | nil => simp [encode]
  | cons b bs ih =>
    intro j hj
    have tail := ih (k + b.width) j
    simp only [List.flatMap_cons, List.length_append, expand_length]
    cases h : b.id with
    | none =>
      simp [encode, h] at hj
      have := tail hj
      omega
    | some i =>
      simp [encode, h] at hj
      rcases hj with rfl | hj
      · omega
      · have := tail hj
        omega

theorem increasing (k : Nat) (bs : List Block) :
    (encode k bs).Pairwise (· < ·) := by
  induction bs generalizing k with
  | nil => exact .nil
  | cons b bs ih =>
    cases h : b.id with
    | none => simpa [encode, h] using ih (k + b.width)
    | some i =>
      simp only [encode, h, List.pairwise_cons]
      refine ⟨?_, ih _⟩
      intro j hj
      have := (bounds _ _ j hj).1
      omega

def casesFor (w : Nat) (hw : 2 ≤ w) : List Block :=
  ⟨w, hw, none⟩ :: (List.finRange w).map fun i => ⟨w, hw, some i⟩

def fixtureId (b : Block) : Int :=
  match b.id with
  | none => -1
  | some i => i.val

end TabRivet.OneHot

open TabRivet.OneHot

def main : IO Unit := do
  let blocks := (List.range 5).flatMap fun n => casesFor (n + 2) (by omega)
  for k in [0, 2, 6] do
    for a in blocks do
      for b in blocks do
        let cols := encode k [a, b]
        let fields : List Int := [k, a.width, b.width, fixtureId a, fixtureId b, cols.length]
        IO.println (String.intercalate " " (fields.map toString ++ cols.map toString))
