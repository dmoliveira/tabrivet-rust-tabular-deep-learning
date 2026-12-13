import Std

/- One ChaCha stream per update. A shard starts at the absolute offset
   of its first activation in the full layer, not at word zero. -/
namespace TabRivet

def word (layer offset : Nat) : Nat := 2^32 * layer + offset

theorem shard (layer start localIndex : Nat) :
    word layer start + localIndex = word layer (start + localIndex) := by
  simp [word, Nat.add_assoc]

theorem disjoint (a b x y : Nat) (hx : x < 2^24) (hy : y < 2^24) :
    word a x = word b y ↔ a = b ∧ x = y := by
  unfold word
  omega

theorem fits (layer offset : Nat) (hl : layer ≤ 8) (hy : offset < 2^24) :
    word layer offset < 2^68 := by
  unfold word
  omega

end TabRivet

def main : IO Unit := do
  for layer in [:9] do
    for offset in [0, 1, 15, 16, 17, 63, 64, 65, 65535, 2^24 - 1] do
      IO.println s!"{layer} {offset} {TabRivet.word layer offset}"
