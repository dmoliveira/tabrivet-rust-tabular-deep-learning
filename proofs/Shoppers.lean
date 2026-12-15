import Std

namespace TabRivet.Shoppers

structure Peer where
  row : Nat
  shared : Nat
  length : Nat

-- Squared binary cosine for a query of length q.
def score (q : Nat) (a : Peer) : Rat :=
  (a.shared ^ 2 : Nat) / ((a.length * q : Nat) : Rat)

def cross (a b : Peer) := a.shared ^ 2 * b.length

def cmp (a b : Peer) :=
  (compare (cross b a) (cross a b)).then (compare a.row b.row)

variable {q : Nat} {a b c : Peer}

theorem cancelQuery (hq : 0 < q) (ha : 0 < a.length) (hb : 0 < b.length) :
    score q a < score q b ↔ cross a b < cross b a := by
  have pos {n : Nat} (h : 0 < n) : (0 : Rat) < ((n * q : Nat) : Rat) := by
    exact_mod_cast Nat.mul_pos h hq
  unfold score cross
  have scale (x y z : Rat) : x / y * z = x * z / y := by
    rw [Rat.mul_comm, Rat.div_def, ← Rat.mul_assoc, Rat.mul_comm z, Rat.div_def]
  rw [Rat.div_lt_iff (pos ha), scale, Rat.lt_div_iff (pos hb)]
  simp only [← Rat.natCast_mul, Rat.natCast_lt_natCast, ← Nat.mul_assoc,
    Nat.mul_lt_mul_right hq]

theorem bestFirst (hq : 0 < q) (ha : 0 < a.length) (hb : 0 < b.length) :
    cmp a b = .lt ↔ score q b < score q a ∨ score q b = score q a ∧ a.row < b.row := by
  rw [cmp, Ordering.then_eq_lt, Nat.compare_eq_lt, Nat.compare_eq_eq, Nat.compare_eq_lt,
      Rat.le_antisymm_iff, ← Rat.not_lt, ← Rat.not_lt,
      cancelQuery hq ha hb, cancelQuery hq hb ha]
  omega

theorem cmpTrans (ha : 0 < a.length) (hb : 0 < b.length) (hc : 0 < c.length)
    (ab : cmp a b = .lt) (bc : cmp b c = .lt) : cmp a c = .lt := by
  rw [bestFirst Nat.zero_lt_one ha hb] at ab
  rw [bestFirst Nat.zero_lt_one hb hc] at bc
  rw [bestFirst Nat.zero_lt_one ha hc]
  grind

theorem fitsU64 (hs : a.shared ≤ 4096) (hl : b.length ≤ 4096) :
    cross a b ≤ 4096 ^ 3 ∧ 4096 ^ 3 < 2 ^ 64 := by
  exact ⟨Nat.mul_le_mul (Nat.pow_le_pow_left hs 2) hl, by decide⟩

namespace Compact

-- Rank in the original stream, before any buffer compactions.
def inTop (k : Nat) (xs : List Peer) (x : Peer) : Prop :=
  x ∈ xs ∧ (xs.filter fun y => cmp y x == .lt).length < k

variable {w x : Peer} {kept seen rest : List Peer} {k : Nat}

theorem loses (fresh : x.row ≠ w.row) (reject : cmp x w ≠ .lt) :
    cmp w x = .lt := by
  simp only [Ne, cmp, Ordering.then_eq_lt, Nat.compare_eq_lt, Nat.compare_eq_eq] at *
  omega

-- With ascending IDs, the later row loses any score tie.
theorem ordered (later : w.row < x.row) :
    cmp x w = .lt ↔ cross w x < cross x w := by
  simp only [cmp, Ordering.then_eq_lt, Nat.compare_eq_lt, Nat.compare_eq_eq]
  omega

-- Contract of partitioning at k-1; the retained k need not be sorted.
def Bound (k : Nat) (kept : List Peer) (w : Peer) : Prop :=
  kept.length = k ∧ w ∈ kept ∧ ∀ y ∈ kept, 0 < y.length ∧ (y = w ∨ cmp y w = .lt)

-- A rejected row cannot enter the final top k, whatever comes next.
theorem excluded (bound : Bound k kept w) (history : seen.Perm (kept ++ rest))
    (hx : 0 < x.length) (fresh : x.row ≠ w.row) (reject : cmp x w ≠ .lt)
    (between future : List Peer) :
    ¬ inTop k (seen ++ between ++ x :: future) x := by
  obtain ⟨size, hw, best⟩ := bound
  have loss := loses fresh reject
  let beats := fun y => cmp y x == .lt
  have all : kept.filter beats = kept := by
    apply List.filter_eq_self.mpr
    intro y hy
    apply beq_iff_eq.mpr
    obtain ⟨pos, rfl | better⟩ := best y hy
    · exact loss
    · exact cmpTrans pos (best w hw).1 hx better loss
  rintro ⟨_, rank⟩
  change ((seen ++ between ++ x :: future).filter beats).length < k at rank
  simp only [List.filter_append, List.length_append] at rank
  rw [(history.filter beats).length_eq, List.filter_append, all, List.length_append] at rank
  omega

theorem noWorse (bound : Bound k kept w) {batch : List Peer}
    (admit : ∀ y ∈ batch, cmp y w = .lt) (pivot : x ∈ kept ++ batch) :
    x = w ∨ cmp x w = .lt := by
  rcases List.mem_append.mp pivot with h | h
  · exact (bound.2.2 x h).2
  · exact Or.inr (admit x h)

end Compact
end TabRivet.Shoppers

open TabRivet.Shoppers

def main : IO Unit := do
  -- (query length, left, right). The near-tie differs by one cross-product unit.
  let cases : List (Nat × Peer × Peer) := [
    (1, ⟨1, 1, 4096⟩, ⟨2, 1, 4095⟩),
    (64, ⟨9, 1, 1⟩, ⟨2, 64, 4096⟩),
    (64, ⟨1, 1, 1⟩, ⟨2, 64, 4096⟩),
    (2047, ⟨9, 2046, 4091⟩, ⟨2, 2047, 4095⟩),
    (4096, ⟨9, 4096, 4096⟩, ⟨2, 4095, 4095⟩),
    (4096, ⟨9, 4096, 4096⟩, ⟨9, 4096, 4096⟩)]
  for (q, a, b) in cases do
    let order := if score q b < score q a then Ordering.lt
      else if score q a < score q b then .gt else compare a.row b.row
    let code := match order with | .lt => 0 | .eq => 1 | .gt => 2
    IO.println s!"{a.row} {a.shared} {a.length} {b.row} {b.shared} {b.length} {code}"
  -- Independent full sort for ascending and out-of-order arrivals.
  let rows : List Peer := [⟨0,0,1⟩, ⟨1,1,1⟩, ⟨2,1,2⟩, ⟨3,1,4⟩, ⟨4,1,3⟩,
    ⟨5,2,8⟩, ⟨6,2,4⟩, ⟨7,2,3⟩, ⟨8,2,4⟩, ⟨9,2,2⟩]
  let shuffled := [0,8,7,3,4,1,6,5,2].filterMap fun i => rows[i]?
  for xs in [rows, shuffled] do
    let sorted := (xs.filter fun p => p.shared > 0).mergeSort fun a b => cmp a b != .gt
    IO.println (String.intercalate " " ((sorted.take 2).map fun p => toString p.row))
