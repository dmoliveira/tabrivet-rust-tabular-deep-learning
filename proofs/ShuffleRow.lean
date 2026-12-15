import Std

namespace TabRivet.ShuffleRow

-- IEEE binary32 bits. No floating-point arithmetic.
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

-- k starts after all value spans and flags. Advance even on none.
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

-- Pair each raw input with its encoded bits; the encoder is opaque to the proof.
structure Span where
  raw : Option Bits
  channels : List Bits

structure Row where
  nums : List Span
  cats : List Block

def Row.start (r : Row) :=
  (r.nums.map fun s => s.channels.length).sum + r.nums.length

structure Packed where
  values : List Span
  columns : List UInt16

def flag (s : Span) : Bits := if s.raw.isNone then one else 0

def dense (r : Row) :=
  (r.nums.flatMap Span.channels ++ r.nums.map flag) ++ r.cats.flatMap localDense

def pack (r : Row) : Packed :=
  ⟨r.nums, slots r.start r.cats⟩

-- w is the categorical suffix width from the fitted profile.
def expand (w : Nat) (p : Packed) :=
  scatter ((p.values.flatMap Span.channels ++ p.values.map flag) ++ List.replicate w 0) p.columns

def valid (w : Nat) (r : Row) :=
  width r.cats = w ∧ fits r.start r.cats

theorem roundtrip (w : Nat) (r : Row) (ok : valid w r) :
    expand w (pack r) = dense r := by
  obtain ⟨rfl, bound⟩ := ok
  let xs := r.nums.flatMap Span.channels ++ r.nums.map flag
  have len : xs.length = r.start := by simp [xs, Row.start, List.length_flatMap]
  have result := scatter_slots xs r.cats (by rw [len]; exact bound)
  rw [len] at result
  exact result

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

def scalar (x : Bits) : Span := ⟨some x, [x]⟩
def missing (n : Nat) : Span := ⟨none, List.replicate n 0⟩

def numericCases : List (List Span) :=
  [[scalar 0, scalar 0x80000000], [missing 1, scalar 0xbfc00000],
   [scalar 0x3f000001, missing 1], [missing 1, missing 1]]

-- Knots [0,2,6], identity scalar, knots [-2,0,2,6].
def rampCases : List (List Span) :=
  let half : Bits := 0x3f000000
  let neg : Bits := 0xbf800000 -- -1
  let high : Bits := 0x41000000 -- 8
  [[⟨some one, [half, 0]⟩, scalar neg, ⟨some 0x40400000, [one, one, 0x3e800000]⟩],
   [⟨some neg, [0, 0]⟩, missing 1, ⟨some high, [one, one, one]⟩],
   [missing 2, scalar one, ⟨some neg, [half, 0, 0]⟩],
   [⟨some high, [one, one]⟩, scalar half, missing 3]]

def emit (fields : List Int) : IO Unit :=
  IO.println (String.intercalate " " (fields.map toString))

def fixture (group w : Nat) (rows : List Row) : IO Unit := do
  for r in rows do
    let p := pack r
    unless expand w p == dense r do
      throw (IO.userError "row mismatch")
    let head : List Int := [0, group, r.nums.length, r.cats.length]
    emit (head ++ r.cats.map (fun b => Int.ofNat b.width) ++ r.cats.map fixtureId ++
      p.values.map (fun s => Int.ofNat (s.raw.getD 0).toNat) ++
      p.values.map (fun s => if s.raw.isNone then 1 else 0) ++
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
  fixture 3 0 (rampCases.map fun ns => ⟨ns, []⟩)
  fixture 4 7 (rampCases.flatMap fun ns => pairs.map fun bs => ⟨ns, bs⟩)
