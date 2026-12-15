import Std

namespace TabRivet.FoldBalance

-- Quantifying over ordered pairs avoids choosing extrema or breaking ties.
def Gap (loads : List Nat) (bound : Nat) : Prop :=
  ∀ x ∈ loads, ∀ y ∈ loads, x ≤ y + bound

theorem assignLightest {m n bound : Nat} {rest : List Nat}
    (light : ∀ y ∈ rest, m ≤ y) (old : Gap (m :: rest) bound) :
    Gap ((m + n) :: rest) (max bound n) := by
  intro x hx y hy
  rcases List.mem_cons.mp hx with rfl | hx
  · rcases List.mem_cons.mp hy with rfl | hy
    · omega
    · have := light y hy
      omega
  · have prior := old x (by simp [hx])
    rcases List.mem_cons.mp hy with rfl | hy
    · have := prior m (by simp)
      omega
    · have := prior y (by simp [hy])
      omega

def largest : List Nat → Nat
  | [] => 0
  | n :: ns => max (largest ns) n

-- Groups are recorded newest first. Exposing the heap minimum by permutation
-- preserves every other fold, including repeated loads.
inductive Run (k : Nat) : List Nat → List Nat → Prop where
  | start : Run k [] (List.replicate k 0)
  | push {ns loads rest : List Nat} {m n : Nat}
      (prev : Run k ns loads) (pop : loads.Perm (m :: rest))
      (light : ∀ y ∈ rest, m ≤ y) (positive : 0 < n) :
      Run k (n :: ns) ((m + n) :: rest)

theorem invariants {k : Nat} {ns loads : List Nat} (run : Run k ns loads) :
    Gap loads (largest ns) ∧ loads.sum = ns.sum ∧ loads.length = k ∧
      loads.count 0 = k - ns.length := by
  induction run with
  | start =>
    simp [Gap, largest, List.sum_replicate_nat]
  | @push ns loads rest m n prev pop light positive ih =>
    obtain ⟨gap, total, size, empty⟩ := ih
    refine ⟨assignLightest light ?_, ?_, ?_, ?_⟩
    · intro x hx y hy
      exact gap x (pop.mem_iff.mpr hx) y (pop.mem_iff.mpr hy)
    · rw [pop.sum_nat] at total
      simp only [List.sum_cons] at total ⊢
      omega
    · rw [← size, pop.length_eq]
      rfl
    · rw [pop.count_eq 0] at empty
      simp [Nat.ne_of_gt positive]
      by_cases zero : m = 0
      · simp [zero] at empty
        omega
      · have absent : 0 ∉ rest := fun h => zero (Nat.eq_zero_of_le_zero (light 0 h))
        simp [zero, List.count_eq_zero_of_not_mem absent] at empty ⊢
        omega

-- Both idxOf and replace select the first occurrence in fold-ID order.
def step (loads : List Nat) (n : Nat) : Nat × List Nat :=
  let m := loads.min?.getD 0
  (loads.idxOf m, loads.replace m (m + n))

private theorem expose {xs : List Nat} {m : Nat} (h : m ∈ xs) (v : Nat) :
    (xs.replace m v).Perm (v :: xs.erase m) := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    by_cases e : x = m
    · subst x; simp
    · simp [List.replace_cons, e, beq_eq_false_iff_ne.mpr (Ne.symm e)]
      exact (List.Perm.cons x (ih ((List.mem_cons.mp h).resolve_left (Ne.symm e)))).trans
        (List.Perm.swap _ _ _)

-- Run puts the updated fold first; the executable keeps the original IDs.
theorem step_run {k n : Nat} {ns loads xs : List Nat} (prev : Run k ns loads)
    (order : loads.Perm xs) (hk : 0 < k) (hn : 0 < n) :
    ∃ ys, Run k (n :: ns) ys ∧ ys.Perm (step xs n).2 := by
  have ne : xs ≠ [] := by
    have := (invariants prev).2.2.1
    rw [order.length_eq] at this
    intro empty
    simp [empty] at this
    omega
  have mem := List.min_mem ne
  refine ⟨_, Run.push prev (order.trans (List.perm_cons_erase mem)) ?_ hn, ?_⟩
  · intro y hy
    exact List.min_le_of_mem (List.mem_of_mem_erase hy)
  · simp only [step, List.min?_eq_some_min ne, Option.getD_some]
    exact (expose mem _).symm

def fixture (k : Nat) (sizes : List Nat) : List Nat := Id.run do
  let mut loads := List.replicate k 0
  let mut ids := []
  for n in sizes do
    let (i, next) := step loads n
    ids := i :: ids
    loads := next
  return [k, sizes.length] ++ sizes ++ ids.reverse ++ loads

def cases : Nat → Nat → List (List Nat)
  | 0, _ => [[]]
  | len + 1, cap => (List.range cap).flatMap fun i =>
      (cases len (i + 1)).map ((i + 1) :: ·)

end TabRivet.FoldBalance

open TabRivet.FoldBalance

def main : IO Unit := do
  for len in [2:6] do
    for sizes in cases len 4 do
      for k in [2:min len 4 + 1] do
        IO.println (String.intercalate " " ((fixture k sizes).map toString))
