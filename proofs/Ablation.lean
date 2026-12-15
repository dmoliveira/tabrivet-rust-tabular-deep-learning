import Std

namespace TabRivet.Ablation

-- Baseline plus k reruns. Charge every head weight, even for inactive units.
def work (k h c : Nat) : Nat :=
  let d := if h = 0 then c else h
  let head := if h = 0 then 0 else (h + 1) * c
  k * k * d + (k + 1) * (d + head + c)

theorem visits (k : Nat) : k + k * (k - 1) = k * k := by
  cases k with
  | zero => rfl
  | succ n => simp only [Nat.add_sub_cancel, Nat.mul_succ]; omega

theorem reruns (k h c : Nat) :
    let d := if h = 0 then c else h
    let fixed := d + (if h = 0 then 0 else (h + 1) * c) + c
    k * d + fixed + k * ((k - 1) * d + fixed) = work k h c := by
  unfold work
  dsimp only
  rw [← visits k, Nat.add_mul k (k * (k - 1)), Nat.add_mul k 1, Nat.one_mul,
    Nat.mul_add k, ← Nat.mul_assoc k (k - 1)]
  omega

-- Values are signed numerators at a common positive scale.
abbrev Entry := Nat × Int
def valid (xs : List Entry) : Prop :=
  xs.Pairwise (fun a b => a.1 < b.1) ∧ ∀ e ∈ xs, e.2 ≠ 0

variable {xs : List Entry} {i : Nat}

theorem masked (v : valid xs) (hi : i < xs.length) :
    valid (xs.eraseIdx i) ∧ (xs.eraseIdx i).length = xs.length - 1 :=
  ⟨⟨v.1.sublist (List.eraseIdx_sublist xs i),
    fun e he => v.2 e (List.eraseIdx_subset he)⟩, List.length_eraseIdx_of_lt hi⟩

theorem deleteColumn (v : valid xs) (hi : i < xs.length) :
    xs.eraseIdx i = xs.filter (fun e => e.1 != xs[i].1) := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons a tail ih =>
    obtain ⟨lt, sorted⟩ := List.pairwise_cons.mp v.1
    cases i with
    | zero =>
      simp only [List.eraseIdx_cons_zero, List.getElem_cons_zero, List.filter_cons,
        bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      exact (List.filter_eq_self.mpr fun e he => bne_iff_ne.mpr (Nat.ne_of_gt (lt e he))).symm
    | succ i =>
      have h : i < tail.length := Nat.lt_of_succ_lt_succ hi
      have ne := Nat.ne_of_lt (lt tail[i] (List.getElem_mem h))
      have vt : valid tail := ⟨sorted, fun e he => v.2 e (by simp [he])⟩
      simp [ne, ih vt h]

-- Initial kept = xs.tail. Restoring slot i gives the next mask.
theorem first (xs : List Entry) : xs.tail = xs.eraseIdx 0 := by cases xs <;> rfl

theorem restore (hi : i + 1 < xs.length) :
    (xs.eraseIdx i).set i xs[i] = xs.eraseIdx (i + 1) := by
  induction xs generalizing i with
  | nil => simp at hi
  | cons a tail ih =>
    cases i with
    | zero => cases tail <;> simp at hi <;> rfl
    | succ i => exact congrArg (a :: ·) (ih (Nat.lt_of_succ_lt_succ hi))

-- Subtracting a term works for exact integer contributions.
theorem exactDelete (ts : List Int) (hi : i < ts.length) :
    (ts.eraseIdx i).sum = ts.sum - ts[i] := by
  induction ts generalizing i with
  | nil => simp at hi
  | cons a tail ih =>
    cases i with
    | zero => simp; omega
    | succ i =>
      simp only [List.eraseIdx_cons_succ, List.sum_cons, List.getElem_cons_succ,
        ih (Nat.lt_of_succ_lt_succ hi)]
      omega

-- Toy integer quantizer, not IEEE arithmetic: grid step 4 at large magnitudes.
def big : Int := 2 ^ 54
def rounded (ts : List Int) : Int :=
  ts.foldl (fun acc t =>
    let z := acc + t
    if z.natAbs < big.natAbs then z else 4 * ((z + 2) / 4)) 0

theorem cancellation :
    let ts := [big, 1, -big]
    rounded ts - 1 = -1 ∧ rounded (ts.eraseIdx 1) = 0 := by decide

-- h c work k, then k pairs and k successive masks of k-1 pairs each.
def fixture (h c : Nat) (row : List Entry) : List Int :=
  let pairs := fun xs : List Entry => xs.flatMap fun (j, x) => [Int.ofNat j, x]
  [h, c, work row.length h c, row.length].map Int.ofNat ++ pairs row ++
    (List.range row.length).flatMap fun i => pairs (row.eraseIdx i)

end TabRivet.Ablation

open TabRivet.Ablation

def main : IO Unit := do
  let cases : List (Nat × Nat × List Entry) := [
    (0, 2, []), (3, 2, [(2, -3)]), (2, 2, [(0, 1), (2, 2)]),
    (0, 2, [(0, big), (2, 1), (4, -big)]),
    (2, 3, [(0, 2), (1, -1), (3, 4), (4, -3)])]
  for (h, c, row) in cases do
    IO.println (String.intercalate " " ((fixture h c row).map toString))
