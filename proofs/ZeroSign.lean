import Std

/- Only the case of disjoint supports: every product is a signed zero.
   Omitted coordinates are +0. A sum starting at -0 stays negative
   exactly when each term is -0. Model signs, not floating-point hardware. -/
namespace TabRivet.ZeroSign

inductive Column where
  | absent
  | item (neg : Bool)
  | query (neg : Bool)

def stored : Column → Bool
  | .item _ => true
  | _ => false

def negative : Column → Bool
  | .absent => false
  | .item neg | .query neg => neg

def negativeQuery : Column → Bool
  | .query true => true
  | _ => false

def positiveGap (c : Column) := !stored c && !negative c

-- The CSR walk visits the stored columns. Every other column belongs to
-- exactly one of the other two counts.
theorem partition (row : List Column) :
    (row.filter stored).length + (row.filter negativeQuery).length +
      (row.filter positiveGap).length = row.length := by
  induction row with
  | nil => rfl
  | cons c row ih =>
    simp only [List.filter_cons, List.length_cons]
    cases c with
    | absent => simp [stored, negativeQuery, positiveGap, negative] <;> omega
    | item neg => cases neg <;> simp [stored, negativeQuery, positiveGap, negative] <;> omega
    | query neg => cases neg <;> simp [stored, negativeQuery, positiveGap, negative] <;> omega

-- The left side checks every product; the right side initializes the
-- sign using just two counts, then inspects only stored products.
theorem sparseSign (row : List Column) :
    (∀ c ∈ row, negative c = true) ↔
    row.length ≤ (row.filter stored).length + (row.filter negativeQuery).length ∧
    ∀ c ∈ row.filter stored, negative c = true := by
  have h := partition row
  constructor
  · intro all
    have noGaps : row.filter positiveGap = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro c hc
      simp [positiveGap, all c hc]
    rw [noGaps, List.length_nil] at h
    exact ⟨by omega, fun c hc => all c (List.mem_filter.mp hc).1⟩
  · rintro ⟨count, known⟩ c hc
    by_cases s : stored c = true
    · exact known c (List.mem_filter.mpr ⟨hc, s⟩)
    · apply Classical.byContradiction
      intro bad
      have gap : c ∈ row.filter positiveGap :=
        List.mem_filter.mpr ⟨hc, by simp [positiveGap, s, bad]⟩
      have pos := List.length_pos_of_mem gap
      omega

def queried : Column → Bool
  | .query _ => true
  | _ => false

-- An inverted index need not keep the product rows. For disjoint
-- supports it suffices to know their sizes and whether each is negative.
theorem invertedSign (row : List Column) :
    (∀ c ∈ row, negative c = true) ↔
    (∀ c ∈ row.filter stored, negative c = true) ∧
    (∀ c ∈ row.filter queried, negative c = true) ∧
    (row.filter stored).length + (row.filter queried).length = row.length := by
  have queries (hq : ∀ c ∈ row.filter queried, negative c = true) :
      row.filter negativeQuery = row.filter queried := by
    apply List.filter_congr
    intro c hc
    cases c with
    | query neg =>
      have hn : neg = true := hq _ (List.mem_filter.mpr ⟨hc, rfl⟩)
      rw [hn]
      rfl
    | _ => rfl
  constructor
  · intro all
    have ⟨count, items⟩ := (sparseSign row).mp all
    have hq : ∀ c ∈ row.filter queried, negative c = true :=
      fun c hc => all c (List.mem_filter.mp hc).1
    have h := partition row
    rw [queries hq] at count h
    exact ⟨items, hq, by omega⟩
  · rintro ⟨items, hq, width⟩
    apply (sparseSign row).mpr
    rw [queries hq, width]
    exact ⟨Nat.le_refl _, items⟩

def column : Nat → Column
  | 0 => .absent
  | 1 => .item false
  | 2 => .item true
  | 3 => .query false
  | _ => .query true

end TabRivet.ZeroSign

open TabRivet.ZeroSign

def main : IO Unit := do
  for n in List.range (5 ^ 4) do
    let codes := (List.range 4).map fun j => n / (5 ^ j) % 5
    let row := codes.map column
    if row.any stored && codes.any (· ≥ 3) then
      let sign := if row.all negative then 1 else 0
      IO.println (String.intercalate " " ((sign :: codes).map toString))
