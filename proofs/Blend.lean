import Std

/- Each space-separated line: C D k w W neural[C] counts[C] numerators[C] denominator.
   Arrays share class order. The vote weight is w/W; the denominator is unreduced. -/
namespace TabRivet.Blend

abbrev ClassMass := Nat × Nat

-- (1 - w/W) * neural/D + (w/W) * count/k, in units of 1/(W*D*k).
def numerator (D k w W : Nat) (c : ClassMass) : Nat :=
  (W - w) * k * c.1 + w * D * c.2

theorem total (cs : List ClassMass) (D k w W : Nat) :
    (cs.map (numerator D k w W)).sum =
      (W - w) * k * (cs.map Prod.fst).sum + w * D * (cs.map Prod.snd).sum := by
  induction cs with
  | nil => simp
  | cons c cs ih =>
    simp only [List.map_cons, List.sum_cons, ih, numerator, Nat.mul_add]
    omega

theorem mass (cs : List ClassMass) (D k w W : Nat)
    (neural : (cs.map Prod.fst).sum = D) (votes : (cs.map Prod.snd).sum = k)
    (hw : w ≤ W) :
    (cs.map (numerator D k w W)).sum = W * D * k := by
  rw [total, neural, votes, Nat.mul_assoc (W - w), Nat.mul_comm k D,
    Nat.mul_assoc w, ← Nat.add_mul, Nat.sub_add_cancel hw, Nat.mul_assoc]

def share (den n : Nat) : Rat := (n : Rat) / den

theorem sumShares (ns : List Nat) (den : Nat) :
    (ns.map (share den)).sum = share den ns.sum := by
  induction ns with
  | nil => simp [share, Rat.div_def]
  | cons n ns ih =>
    simp only [List.map_cons, List.sum_cons, ih, share, Rat.div_def,
      Rat.natCast_add, Rat.add_mul]

theorem rationalMass (cs : List ClassMass) (D k w W : Nat)
    (neural : (cs.map Prod.fst).sum = D) (votes : (cs.map Prod.snd).sum = k)
    (hD : 0 < D) (hk : 0 < k) (hw : w ≤ W) (hW : 0 < W) :
    (∀ c ∈ cs, 0 ≤ share (W * D * k) (numerator D k w W c)) ∧
    ((cs.map (numerator D k w W)).map (share (W * D * k))).sum = 1 := by
  have pos : 0 < ((W * D * k : Nat) : Rat) :=
    Rat.natCast_pos.mpr (Nat.mul_pos (Nat.mul_pos hW hD) hk)
  constructor
  · intro c _
    rw [share, Rat.div_def]
    exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.mpr pos))
  · rw [sumShares, mass cs D k w W neural votes hw, share, Rat.div_def,
      Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)]

def cases : List (List ClassMass) :=
  [[(3, 0), (1, 1)],
   [(1, 2), (2, 2)],
   [(4, 1), (3, 2), (1, 0)],
   [(0, 1), (1, 1), (2, 1)],
   [(8, 3), (4, 0), (3, 3), (1, 2)]]

end TabRivet.Blend

open TabRivet.Blend

def main : IO Unit := do
  for cs in cases do
    let neural := cs.map Prod.fst
    let counts := cs.map Prod.snd
    let D := neural.sum
    let k := counts.sum
    for (w, W) in [(0, 1), (1, 4), (1, 3), (1, 2), (2, 3), (1, 1)] do
      let row := [cs.length, D, k, w, W] ++ neural ++ counts ++
        cs.map (numerator D k w W) ++ [W * D * k]
      IO.println (String.intercalate " " (row.map toString))
