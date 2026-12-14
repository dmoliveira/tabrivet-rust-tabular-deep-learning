import Std

/- Each worker gets the quotient plus at most one leftover row. The Rust
   implementation bounds rows at 65536 and the worker index at 256. -/
namespace TabRivet

def boundary (rows workers i : Nat) : Nat :=
  rows / workers * i + min i (rows % workers)

theorem first (n w : Nat) : boundary n w 0 = 0 := by
  simp [boundary]

theorem last (n w : Nat) (hw : 0 < w) : boundary n w w = n := by
  unfold boundary
  rw [Nat.min_eq_right (Nat.le_of_lt (Nat.mod_lt n hw)), Nat.mul_comm]
  exact Nat.div_add_mod n w

theorem ordered (n w i j : Nat) (h : i ≤ j) :
    boundary n w i ≤ boundary n w j := by
  exact Nat.add_le_add (Nat.mul_le_mul_left _ h) (by omega)

theorem bounded (n w i : Nat) (hw : 0 < w) (hi : i < w) :
    boundary n w (i + 1) ≤ n := by
  have h := ordered n w (i + 1) w hi
  rwa [last n w hw] at h

theorem balanced (n w i : Nat) :
    let size := boundary n w (i + 1) - boundary n w i
    size = n / w ∨ size = n / w + 1 := by
  simp only [boundary, Nat.mul_succ]
  generalize n / w = q
  generalize n % w = r
  omega

theorem noOverlap (n w i j row : Nat) (earlier : i < j)
    (inside : row < boundary n w (i + 1)) : row < boundary n w j :=
  Nat.lt_of_lt_of_le inside (ordered n w (i + 1) j earlier)

theorem covers (n w row : Nat) (hw : 0 < w) (hr : row < n) :
    ∃ i, i < w ∧ boundary n w i ≤ row ∧ row < boundary n w (i + 1) := by
  have coversUpTo (j : Nat) (h : row < boundary n w j) :
      ∃ i, i < j ∧ boundary n w i ≤ row ∧ row < boundary n w (i + 1) := by
    induction j with
    | zero => simp [first] at h
    | succ j ih =>
      by_cases before : row < boundary n w j
      · obtain ⟨i, hi, lo, up⟩ := ih before
        exact ⟨i, by omega, lo, up⟩
      · exact ⟨j, by omega, by omega, h⟩
  exact coversUpTo w (by rwa [last n w hw])

-- Hybrid retrieval buffers a short block of ranked rows per worker.
-- The last block may be smaller, including fewer rows than workers.
def staged (k : Nat) : Nat := max 1 (min 64 (8192 / k))

theorem stagedRows (k : Nat) : 1 ≤ staged k ∧ staged k ≤ 64 := by
  unfold staged
  omega

theorem fitsWorker (n w i b : Nat) (hw : 0 < w) (fits : n ≤ w * b) :
    boundary n w (i + 1) - boundary n w i ≤ b := by
  have eq := Nat.div_add_mod n w
  have le := Nat.le_of_mul_le_mul_left (show w * (n / w) ≤ w * b by omega) hw
  by_cases full : n / w = b
  · rw [full] at eq
    have empty : n % w = 0 := by omega
    simp [boundary, empty, full, Nat.mul_succ]
  · have size := balanced n w i
    omega

theorem stagedPairs (n w i k : Nat) (hw : 0 < w) (fits : n ≤ w * staged k) :
    (boundary n w (i + 1) - boundary n w i) * k ≤ max k 8192 := by
  apply Nat.le_trans (Nat.mul_le_mul_right k (fitsWorker n w i _ hw fits))
  by_cases one : staged k = 1
  · rw [one, Nat.one_mul]
    omega
  · have small : staged k ≤ 8192 / k := by unfold staged at *; omega
    apply Nat.le_trans (Nat.mul_le_mul_right k small)
    rw [Nat.mul_comm]
    have eq := Nat.div_add_mod 8192 k
    omega

end TabRivet

def main (args : List String) : IO Unit := do
  if args == ["hybrid"] then
    for k in [1, 10, 50, 127, 128, 129, 4096, 4097, 8191, 8192, 8193, 65536] do
      for w in [1, 2, 3, 4, 256] do
        let block := w * TabRivet.staged k
        for n in [1, block - 1, block] do
          for i in [0:w] do
            let size := TabRivet.boundary n w (i + 1) - TabRivet.boundary n w i
            IO.println s!"{k} {w} {block} {n} {i} {size * k}"
    return
  for rows in [0, 1, 7, 63, 64, 129, 4093, 65535, 65536] do
    for workers in [1, 2, 3, 8, 16, 127, 256] do
      for i in [0:workers] do
        let lo := TabRivet.boundary rows workers i
        let hi := TabRivet.boundary rows workers (i + 1)
        IO.println s!"{rows} {workers} {i} {lo} {hi}"
