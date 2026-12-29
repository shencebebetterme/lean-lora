import Lora.Merge

/-!
A small boundary model for the observed CPU binary16 trace. Inputs are
nonnegative integers within the finite half range. This does not model
general IEEE 754 arithmetic, tensor cores, subnormals or mixed precision.
-/
namespace Lora.Half

/-- Index of the nearest point on a grid, with ties broken toward an even index. -/
def index (n step : Nat) : Nat :=
  if 2 * (n % step) < step ∨ (2 * (n % step) = step ∧ (n / step) % 2 = 0)
  then n / step
  else n / step + 1

def gap (a b : Nat) : Nat := a - b + (b - a)

theorem nearest (n step : Nat) (h : 0 < step) (k : Nat) :
    gap n (index n step * step) ≤ gap n (k * step) := by
  have decomp := Nat.div_add_mod n step
  rw [Nat.mul_comm step] at decomp
  have hmod := Nat.mod_lt n h
  unfold gap index
  by_cases hk : k ≤ n / step
  · have := Nat.mul_le_mul_right step hk
    split
    · omega
    · rw [Nat.succ_mul]; omega
  · have hb := Nat.mul_le_mul_right step (show n / step + 1 ≤ k by omega)
    rw [Nat.succ_mul] at hb
    split
    · omega
    · rw [Nat.succ_mul]; omega

theorem tie_even (n step : Nat) (htie : 2 * (n % step) = step) :
    index n step % 2 = 0 := by
  unfold index
  split <;> omega

/-- Finite binary16 binades, with 10 fraction bits plus the leading one.
All integers through 2048 are exact. -/
def spacing (n : Nat) : Nat :=
  if n < 2048 then 1 else if n < 4096 then 2 else if n < 8192 then 4
  else if n < 16384 then 8 else if n < 32768 then 16 else 32

def round (n : Nat) : Option Nat :=
  if n ≤ 65504 then some (index n (spacing n) * spacing n) else none

theorem round_nearest (n y : Nat) (h : round n = some y) (k : Nat) :
    gap n y ≤ gap n (k * spacing n) := by
  unfold round at h
  split at h
  · cases h
    apply nearest
    unfold spacing
    grind
  · contradiction

def separate (w a b x : Nat) : Option Nat := do
  let base ← round (w * x)
  let low ← round (a * x)
  let update ← round (b * low)
  round (base + update)

def merged (w a b x : Nat) : Option Nat := do
  let update ← round (b * a)
  let weight ← round (w + update)
  round (weight * x)

/-- 2049 is a tie rounded down to 2048. 6147 is nearer 6148 than 6144. -/
theorem peft_trace :
    round 2049 = some 2048 ∧ round 6147 = some 6148 ∧
    separate 2048 1 1 3 = some 6148 ∧ merged 2048 1 1 3 = some 6144 := by decide

theorem noncommutation :
    separate 2048 1 1 3 ≠ merged 2048 1 1 3 := by decide

end Lora.Half
