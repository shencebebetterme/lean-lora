import Lora.Algebra

/-!
A PEFT-style linear projection in evaluation mode. The usual scaling
requires positive rank. Rank-stabilized scaling has an exact rational
denominator here when the rank is a positive perfect square.
-/
namespace Lora
variable {o i r r' : Nat} {fan : Bool}

inductive Rule (r : Nat) where
  | standard (hr : 0 < r)
  | stabilized (root : Nat) (hpos : 0 < root) (hsq : root * root = r)

def Rule.denominator : Rule r → Nat
  | .standard _ => r
  | .stabilized root _ _ => root

theorem Rule.positive (rule : Rule r) : 0 < rule.denominator := by
  cases rule <;> assumption

def Rule.scale (rule : Rule r) (alpha : Rat) : Rat := alpha / rule.denominator

theorem Rule.scale_spec (rule : Rule r) (alpha : Rat) :
    rule.scale alpha * rule.denominator = alpha := by
  apply Rat.div_mul_cancel
  intro h
  have h' := congrArg Rat.num h
  have hp := rule.positive
  simp only [Rat.num_natCast, Rat.zero_num] at h'
  omega

theorem Rule.standard_spec (hr : 0 < r) (alpha : Rat) :
    (Rule.standard hr).scale alpha * r = alpha := scale_spec (.standard hr) alpha

/-- The stabilized multiplier squares to the required ratio. The positive
integer root makes the choice of square root unambiguous. -/
theorem Rule.stabilized_spec (k : Nat) (hk : 0 < k) (he : k * k = r) (alpha : Rat) :
    (Rule.stabilized k hk he).scale alpha ^ 2 * r = alpha ^ 2 := by
  have h : (Rule.stabilized k hk he).scale alpha * k = alpha :=
    scale_spec (.stabilized k hk he) alpha
  subst r
  rw [Rat.natCast_mul]
  grind

structure Adapter (o i r : Nat) where
  a : Mat r i
  b : Mat o r
  alpha : Rat
  rule : Rule r

def Adapter.scale (d : Adapter o i r) : Rat := d.rule.scale d.alpha

def Adapter.delta (d : Adapter o i r) : Mat o i := smul d.scale (mul d.b d.a)

/-- PEFT's `fan_in_fan_out` controls the base and merged weight layouts.
The adapter factors themselves always keep their canonical orientation. -/
def Stored (o i : Nat) : Bool → Type
  | false => Mat o i
  | true => Mat i o

def store (fan : Bool) (w : Mat o i) : Stored o i fan :=
  match fan with
  | false => w
  | true => transpose w

def read {fan : Bool} (w : Stored o i fan) : Mat o i :=
  match fan with
  | false => w
  | true => transpose w

@[simp] theorem read_store (w : Mat o i) : read (store fan w) = w := by cases fan <;> rfl

@[simp] theorem store_read (w : Stored o i fan) : store fan (read w) = w := by cases fan <;> rfl

theorem stored_delta_transposed (d : Adapter o i r) :
    store true d.delta = smul d.scale (mul (transpose d.a) (transpose d.b)) := by
  change smul d.scale (transpose (mul d.b d.a)) = _
  rw [transpose_mul]

/-- Merge in physical storage order, transposing the update when required. -/
def merge (w : Stored o i fan) (d : Adapter o i r) : Stored o i fan :=
  match fan with
  | false => add w d.delta
  | true => add w (transpose d.delta)

@[simp] theorem read_merge (w : Stored o i fan) (d : Adapter o i r) :
    read (merge w d) = add (read w) d.delta := by cases fan <;> rfl

def unmerge (w : Stored o i fan) (d : Adapter o i r) : Stored o i fan :=
  store fan (fun p q => read w p q - d.delta p q)

theorem unmerge_merge (w : Stored o i fan) (d : Adapter o i r) :
    unmerge (merge w d) d = w := by
  simp [unmerge, add, Rat.add_sub_cancel]

theorem merge_commute (w : Stored o i fan) (d : Adapter o i r) (e : Adapter o i r') :
    merge (merge w d) e = merge (merge w e) d := by
  have h : read (merge (merge w d) e) = read (merge (merge w e) d) := by
    funext p q
    simp only [read_merge, add]
    grind
  simpa only [store_read] using congrArg (store fan) h

def forward (w : Stored o i fan) (bias : Vec o) (x : Vec i) : Vec o :=
  fun p => applyMat (read w) x p + bias p

def separate (w : Stored o i fan) (d : Adapter o i r) (bias : Vec o) (x : Vec i) : Vec o :=
  fun p => forward w bias x p + d.scale * applyMat d.b (applyMat d.a x) p

/-- Merging preserves outputs for every input vector, even with base bias. -/
theorem merge_equivalent (w : Stored o i fan) (d : Adapter o i r) (bias : Vec o) (x : Vec i) :
    forward (merge w d) bias x = separate w d bias x := by
  funext p
  simp only [forward, separate, read_merge, apply_add, Adapter.delta, apply_smul, apply_mul]
  grind

/-- Compare every matrix entry. No finite sample of input vectors is trusted. -/
def accepts (w : Stored o i fan) (d : Adapter o i r) (candidate : Stored o i fan) : Bool :=
  decide (∀ p q, read candidate p q = read (merge w d) p q)

theorem accepts_iff_merged (w : Stored o i fan) (d : Adapter o i r) (c : Stored o i fan) :
    accepts w d c = true ↔ c = merge w d := by
  unfold accepts
  rw [decide_eq_true_iff]
  constructor
  · intro h
    have heq : read c = read (merge w d) := funext fun p => funext (h p)
    simpa only [store_read] using congrArg (store fan) heq
  · intro h
    subst c
    exact fun _ _ => rfl

/-- Soundness and completeness. The reverse direction recovers each candidate
column by applying the claimed equality to its standard basis vector. -/
theorem accepts_iff_all_inputs (w : Stored o i fan) (d : Adapter o i r)
    (c : Stored o i fan) (bias : Vec o) :
    accepts w d c = true ↔ ∀ x, forward c bias x = separate w d bias x := by
  constructor
  · intro h x
    rw [(accepts_iff_merged ..).mp h, merge_equivalent]
  · intro h
    unfold accepts
    rw [decide_eq_true_iff]
    intro p q
    have heq := (h (basis q)).trans (merge_equivalent w d bias (basis q)).symm
    have hrow := congrFun heq p
    simp only [forward, apply_basis] at hrow
    exact Rat.add_right_cancel _ hrow

/-- Each wrong coefficient supplies a concrete failing input, regardless of bias. -/
theorem entry_mismatch_witness (w : Stored o i fan) (d : Adapter o i r)
    (c : Stored o i fan) (bias : Vec o) (p : Fin o) (q : Fin i)
    (h : read c p q ≠ read (merge w d) p q) :
    forward c bias (basis q) p ≠ separate w d bias (basis q) p := by
  rw [← merge_equivalent]
  simp only [forward, apply_basis]
  exact fun heq => h (Rat.add_right_cancel _ heq)

end Lora
