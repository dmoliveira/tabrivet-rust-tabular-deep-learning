import Std

namespace TabRivet.ShuffleRow

-- IEEE binary32 bits, after normalization. No floating-point arithmetic.
abbrev Bits := UInt32
def one : Bits := 0x3f800000
def unseen : UInt16 := 65535

-- As in OneHot: missing and rare are ordinary IDs 0 and 1.
structure Block where
  width : Nat
  reserved : 2 ≤ width
  id : Option (Fin width)

def width (bs : List Block) := (bs.map Block.width).sum

def localDense (b : Block) : List Bits :=
  let zeros := List.replicate b.width (0 : Bits)
  match b.id with
  | none => zeros
  | some i => zeros.set i.val one

-- k starts at 2*n. Advancing even on none keeps subsequent blocks disjoint.
def fits : Nat → List Block → Prop
  | _, [] => True
  | k, b :: bs => (∀ i ∈ b.id, k + i.val < 65535) ∧ fits (k + b.width) bs

theorem fits_of_width (k : Nat) (bs : List Block) (h : k + width bs ≤ 65535) :
    fits k bs := by
  induction bs generalizing k with
  | nil => trivial
  | cons b bs ih =>
    rw [show width (b :: bs) = b.width + width bs by simp [width]] at h
    exact ⟨fun i _ => by omega, ih _ (by omega)⟩

def slots : Nat → List Block → List UInt16
  | _, [] => []
  | k, b :: bs =>
    let col := match b.id with
      | none => unseen
      | some i => UInt16.ofNat (k + i.val)
    col :: slots (k + b.width) bs

theorem slot_count (k : Nat) (bs : List Block) : (slots k bs).length = bs.length := by
  induction bs generalizing k <;> simp [slots, *]

def scatter : List Bits → List UInt16 → List Bits
  | xs, [] => xs
  | xs, j :: js => scatter (if j = unseen then xs else xs.set j.toNat one) js

theorem scatter_slots (xs : List Bits) (bs : List Block) (ok : fits xs.length bs) :
    scatter (xs ++ List.replicate (width bs) 0) (slots xs.length bs) =
      xs ++ bs.flatMap localDense := by
  induction bs generalizing xs with
  | nil => simp [width, slots, scatter]
  | cons b bs ih =>
    obtain ⟨bound, rest⟩ := ok
    have len : (xs ++ localDense b).length = xs.length + b.width := by
      unfold localDense
      split <;> simp
    have tail := ih (xs ++ localDense b) (by rw [len]; exact rest)
    rw [len, List.append_assoc] at tail
    rw [show width (b :: bs) = b.width + width bs by simp [width],
        ← List.replicate_append_replicate, slots, scatter, List.flatMap_cons]
    cases h : b.id with
    | none => simpa [localDense, h] using tail
    | some i =>
      have lt := bound i h
      have exactCol : (UInt16.ofNat (xs.length + i.val)).toNat = xs.length + i.val := by
        rw [UInt16.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
      have active : UInt16.ofNat (xs.length + i.val) ≠ unseen := by
        intro eq
        rw [eq, show unseen.toNat = 65535 by rfl] at exactCol
        omega
      have inside : i.val < (List.replicate b.width (0 : Bits)).length := by simp
      simp only [ite_eq_right active, exactCol, List.set_append_right _ _ (Nat.le_add_right _ _),
        Nat.add_sub_cancel_left, List.set_append_left _ _ inside]
      simpa [localDense, h] using tail

structure Row where
  nums : List (Bits × Bool)
  cats : List Block

structure Packed where
  values : List Bits
  missing : List Bool
  columns : List UInt16

def flag (b : Bool) : Bits := if b then one else 0

def dense (r : Row) :=
  (r.nums.map Prod.fst ++ r.nums.map (fun x => flag x.2)) ++ r.cats.flatMap localDense

def pack (r : Row) : Packed :=
  ⟨r.nums.map Prod.fst, r.nums.map Prod.snd, slots (2 * r.nums.length) r.cats⟩

-- w is the categorical suffix width from the fitted profile.
def expand (w : Nat) (p : Packed) :=
  scatter ((p.values ++ p.missing.map flag) ++ List.replicate w 0) p.columns

def valid (w : Nat) (r : Row) :=
  width r.cats = w ∧ fits (2 * r.nums.length) r.cats

theorem roundtrip (w : Nat) (r : Row) (ok : valid w r) :
    expand w (pack r) = dense r := by
  obtain ⟨rfl, bound⟩ := ok
  let xs := r.nums.map Prod.fst ++ r.nums.map (fun x => flag x.2)
  have len : xs.length = 2 * r.nums.length := by simp [xs, Nat.two_mul]
  have result := scatter_slots xs r.cats (by rw [len]; exact bound)
  rw [len] at result
  simpa [expand, pack, dense, Function.comp_def, xs] using result

-- Skip a prefix of the shuffled schedule. Invalid lookups emit no row.
def gather {α : Type} (rows : List α) (order : List Nat) (skip : Nat) :=
  (order.drop skip).filterMap fun i => rows[i]?

theorem gathered (w : Nat) (rows : List Row) (ok : ∀ r ∈ rows, valid w r)
    (order : List Nat) (skip : Nat) :
    (gather (rows.map pack) order skip).map (expand w) =
      gather (rows.map dense) order skip := by
  unfold gather
  simp only [List.getElem?_map]
  generalize order.drop skip = schedule
  induction schedule with
  | nil => rfl
  | cons i is ih =>
    cases h : rows[i]? with
    | none => simp [h, ih]
    | some r =>
      have eq := roundtrip w r (ok r (List.mem_of_getElem? h))
      simp [h, eq, ih]

-- Exercise the last usable position without emitting a 65535-wide fixture.
example : slots 65533 [⟨2, by decide, some 1⟩, ⟨2, by decide, none⟩] =
    [65534, unseen] := by decide
example : ¬ fits 65534 [⟨2, by decide, some 1⟩] := by simp [fits]

def casesFor (w : Nat) (hw : 2 ≤ w) : List Block :=
  ⟨w, hw, none⟩ :: (List.finRange w).map fun i => ⟨w, hw, some i⟩

def fixtureId (b : Block) : Int :=
  match b.id with
  | none => -1
  | some i => i.val

def numericCases : List (List (Bits × Bool)) :=
  [[(0, false), (0x80000000, false)], [(0, true), (0xbfc00000, false)],
   [(0x3f000001, false), (0, true)], [(0, true), (0, true)]]

def emit (fields : List Int) : IO Unit :=
  IO.println (String.intercalate " " (fields.map toString))

def fixture (group w : Nat) (rows : List Row) : IO Unit := do
  for r in rows do
    let p := pack r
    unless expand w p == dense r do
      throw (IO.userError "row mismatch")
    let head : List Int := [0, group, r.nums.length, r.cats.length]
    emit (head ++ r.cats.map (fun b => Int.ofNat b.width) ++ r.cats.map fixtureId ++
      p.values.map (fun x => Int.ofNat x.toNat) ++
      p.missing.map (fun b => if b then 1 else 0) ++
      p.columns.map (fun j => Int.ofNat j.toNat) ++
      (dense r).map (fun x => Int.ofNat x.toNat))
  let order := [1, 0, rows.length - 1, 2, 0]
  for skip in [0, 2, 5, 6] do
    let result := (gather (rows.map pack) order skip).map (expand w)
    unless result == gather (rows.map dense) order skip do
      throw (IO.userError "gather mismatch")
    let head : List Int := [1, group, skip, result.length]
    emit (head ++ result.flatten.map (fun x => Int.ofNat x.toNat))

end TabRivet.ShuffleRow

open TabRivet.ShuffleRow

def main : IO Unit := do
  let pairs := (casesFor 3 (by decide)).flatMap fun a =>
    (casesFor 4 (by decide)).map fun b => [a, b]
  fixture 0 0 (numericCases.map fun ns => ⟨ns, []⟩)
  fixture 1 7 (pairs.map fun bs => ⟨[], bs⟩)
  fixture 2 7 (numericCases.flatMap fun ns => pairs.map fun bs => ⟨ns, bs⟩)
