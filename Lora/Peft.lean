import Lora.Check

/-!
Exact decoding of finite little-endian tensor elements in the captured
PEFT profile. The adapter, base and actual candidate use the same dtype.
The host extracts tensor slices from the headers and groups bytes by word.
Lean checks each width, byte, sign, exponent and fraction, including
subnormals. This models stored values and does not model machine arithmetic.
-/
namespace Lora.Peft

inductive Format where
  | f16 | bf16 | f32 | f64
  deriving DecidableEq

def Format.exponent : Format → Nat
  | .f16 => 5
  | .bf16 | .f32 => 8
  | .f64 => 11

def Format.fraction : Format → Nat
  | .f16 => 10
  | .bf16 => 7
  | .f32 => 23
  | .f64 => 52

def Format.width (f : Format) := (f.exponent + f.fraction + 1) / 8

abbrev Word := List Nat
abbrev Tensor := List Word

def decodeWord (f : Format) (bs : Word) : Option Rat := do
  unless bs.length == f.width && bs.all (· < 256) do none
  let bits := bs.foldr (fun b n => b + 256 * n) 0
  let unit := 2 ^ f.fraction
  let range := 2 ^ f.exponent
  let exp := (bits / unit) % range
  if exp + 1 == range then none
  let mantissa := bits % unit + (if exp = 0 then 0 else unit)
  let magnitude : Nat := mantissa * 2 ^ (max 1 exp)
  let signed : Int := if bits / unit < range then magnitude else -Int.ofNat magnitude
  return mkRat signed (unit * 2 ^ (range / 2 - 1))

def decode (f : Format) (a : Tensor) := a.mapM (decodeWord f)

def bias (f : Format) (bs : Option Tensor) (n : Nat) : Option (List Rat) :=
  match bs with
  | some data => decode f data
  | none => some (List.replicate n 0)

def matrix {m n : Nat} (a : Mat m n) : List Rat :=
  (List.ofFn fun p => List.ofFn (a p)).flatten

def physical {o i : Nat} {fan : Bool} (a : Stored o i fan) : List Rat :=
  match fan with
  | false => matrix a
  | true => matrix a

structure Payload where
  format : Format
  a : Tensor
  b : Tensor
  base : Tensor
  baseBias : Option Tensor
  candidate : Tensor
  candidateBias : Option Tensor
  input : Tensor
  multiplier : Word
  split : Tensor
  merged : Tensor

/-- Check all captured coefficient bytes in storage order. Missing biases
stand for the zero vector. The observed input must match input.json. -/
def Linked (t : Case) (p : Payload) : Prop :=
  p.format ≠ .f64 ∧
  decode p.format p.a = some (matrix t.adapter.a) ∧
  decode p.format p.b = some (matrix t.adapter.b) ∧
  decode p.format p.base = some (physical t.base) ∧
  bias p.format p.baseBias t.o = some (List.ofFn t.bias) ∧
  decode p.format p.candidate = some (physical t.candidate) ∧
  bias p.format p.candidateBias t.o = some (List.ofFn t.bias) ∧
  decode p.format p.input = some (List.ofFn t.input)

instance (t : Case) (p : Payload) : Decidable (Linked t p) := by unfold Linked; infer_instance

/-- Scale and split output are parsed from actual observations. The last
check uses the stored candidate projection to evaluate the merged sample. -/
def Recorded (t : Case) (p : Payload) : Prop :=
  Linked t p ∧
  decodeWord .f64 p.multiplier = some t.claimedScale ∧
  decode p.format p.split = some (List.ofFn t.output) ∧
  decode p.format p.merged = some (List.ofFn (forward t.candidate t.bias t.input))

instance (t : Case) (p : Payload) : Decidable (Recorded t p) := by unfold Recorded; infer_instance

def check (t : Case) (p : Payload) : Bool := decide (Recorded t p) && t.valid

/-- Byte decoding, universal coefficient preservation and the relation of
both measured outputs to the independently evaluated split projection. -/
def Spec (t : Case) (p : Payload) : Prop :=
  Linked t p ∧
  (∀ x, forward t.candidate t.bias x = separate t.base t.adapter t.bias x) ∧
  decodeWord .f64 p.multiplier = some t.adapter.scale ∧
  decode p.format p.split = some (List.ofFn (separate t.base t.adapter t.bias t.input)) ∧
  decode p.format p.merged = decode p.format p.split

theorem certified {t : Case} {p : Payload} (h : check t p = true) : Spec t p := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, Case.valid_iff] at h
  obtain ⟨⟨link, scale, split, merged⟩, hs, all, out⟩ := h
  rw [hs] at scale
  rw [out] at split
  rw [all] at merged
  exact ⟨link, all, scale, split, merged.trans split.symm⟩

/-- A bad stored coefficient need not be visible at the recorded input.
The basis vector exposes it independently of the observed sample. -/
def Counterexample (t : Case) (p : Payload) (row : Fin t.o) (col : Fin t.i) : Prop :=
  Recorded t p ∧
  forward t.candidate t.bias (basis col) row ≠
    separate t.base t.adapter t.bias (basis col) row ∧
  ¬ Spec t p

theorem rejected {t : Case} {p : Payload} {row : Fin t.o} {col : Fin t.i}
    (h : Recorded t p)
    (bad : read t.candidate row col ≠ read (merge t.base t.adapter) row col) :
    Counterexample t p row col := by
  have witness := entry_mismatch_witness _ _ _ t.bias _ _ bad
  exact ⟨h, witness, fun spec => witness (congrFun (spec.2.1 (basis col)) row)⟩

end Lora.Peft
