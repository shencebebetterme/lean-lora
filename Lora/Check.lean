import Lora.Merge

namespace Lora

/-- The normalized input to the checker. The size indices tie the adapter,
both physical weights, the sample input, base bias and output together. -/
structure Case where
  o : Nat
  i : Nat
  r : Nat
  fan : Bool
  adapter : Adapter o i r
  base : Stored o i fan
  candidate : Stored o i fan
  bias : Vec o
  input : Vec i
  claimedScale : Rat
  output : Vec o

def Case.valid (t : Case) : Bool :=
  decide (t.claimedScale = t.adapter.scale) &&
  accepts t.base t.adapter t.candidate &&
  decide (∀ p, t.output p = forward t.candidate t.bias t.input p)

/-- Meaning of all three independent claims. -/
def Case.Spec (t : Case) : Prop :=
  t.claimedScale = t.adapter.scale ∧
  (∀ x, forward t.candidate t.bias x = separate t.base t.adapter t.bias x) ∧
  t.output = separate t.base t.adapter t.bias t.input

theorem Case.valid_iff (t : Case) : t.valid = true ↔ t.Spec := by
  simp only [valid, Bool.and_eq_true, decide_eq_true_iff, accepts_iff_all_inputs _ _ _ t.bias]
  constructor
  · rintro ⟨⟨hs, hm⟩, ho⟩
    exact ⟨hs, hm, (funext ho).trans (hm t.input)⟩
  · rintro ⟨hs, hm, ho⟩
    exact ⟨⟨hs, hm⟩, fun p => congrFun (ho.trans (hm t.input).symm) p⟩

/-- These constructors are used for self-contained Lean replay files. -/
def vecOf {n : Nat} (v : Vector Rat n) : Vec n := fun j => v[j]

def matOf {m n : Nat} (a : Vector (Vector Rat n) m) : Mat m n :=
  fun i => vecOf a[i]

end Lora
