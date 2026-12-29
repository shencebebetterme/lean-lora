import Std

/-!
Exact linear algebra. The first matrix index is the output coordinate.
All dimensions are arbitrary, including zero. The PEFT profile is stricter.
-/
namespace Lora

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (m n : Nat) := Fin m → Vec n

variable {m n k : Nat}

def total : {n : Nat} → Vec n → Rat
  | 0, _ => 0
  | n + 1, f => total (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem total_zero : total (fun _ : Fin n => (0 : Rat)) = 0 := by
  induction n <;> simp_all [total, Rat.zero_add]

theorem total_add (f g : Vec n) :
    total (fun i => f i + g i) = total f + total g := by
  induction n with
  | zero => simp [total, Rat.add_zero]
  | succ n ih =>
    simp only [total, ih]
    grind

theorem mul_total (c : Rat) (f : Vec n) :
    c * total f = total (fun i => c * f i) := by
  induction n with
  | zero => simp [total]
  | succ n ih => simp only [total, Rat.mul_add, ih]

theorem total_mul (f : Vec n) (c : Rat) :
    total f * c = total (fun i => f i * c) := by
  rw [Rat.mul_comm, mul_total]
  simp only [Rat.mul_comm c]

theorem total_swap (f : Mat m n) :
    total (fun i => total (fun j => f i j)) = total (fun j => total (fun i => f i j)) := by
  induction m with
  | zero => simp [total, total_zero]
  | succ m ih =>
    simp only [total, total_add]
    rw [ih (fun i : Fin m => f i.castSucc)]

def basis (j : Fin n) : Vec n := fun k => if k = j then 1 else 0

theorem total_basis (f : Vec n) (j : Fin n) :
    total (fun i => f i * basis j i) = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    rw [total]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · have h : ∀ i : Fin n, i.castSucc ≠ Fin.last n := by
        intro i h
        have h1 : i.val = n := congrArg Fin.val h
        omega
      simp [basis, h, total_zero, Rat.zero_add]
    · have h : Fin.last n ≠ j.castSucc := by
        intro h
        have h1 : n = j.val := congrArg Fin.val h
        omega
      simpa [basis, h, Rat.add_zero, Fin.castSucc_inj] using ih (fun i => f i.castSucc) j

def transpose (a : Mat m n) : Mat n m := fun j i => a i j
def add (a b : Mat m n) : Mat m n := fun i j => a i j + b i j
def smul (s : Rat) (a : Mat m n) : Mat m n := fun i j => s * a i j
def mul (b : Mat m k) (a : Mat k n) : Mat m n :=
  fun i j => total (fun p => b i p * a p j)

def applyMat (a : Mat m n) (x : Vec n) : Vec m :=
  fun i => total (fun j => a i j * x j)

@[simp] theorem transpose_transpose (a : Mat m n) : transpose (transpose a) = a := rfl

theorem transpose_mul (b : Mat m k) (a : Mat k n) :
    transpose (mul b a) = mul (transpose a) (transpose b) := by
  funext i j
  simp [transpose, mul, Rat.mul_comm]

@[simp] theorem apply_basis (a : Mat m n) (j : Fin n) (i : Fin m) :
    applyMat a (basis j) i = a i j := total_basis (a i) j

theorem apply_add (a b : Mat m n) (x : Vec n) (i : Fin m) :
    applyMat (add a b) x i = applyMat a x i + applyMat b x i := by
  simp only [applyMat, add, Rat.add_mul, total_add]

theorem apply_smul (s : Rat) (a : Mat m n) (x : Vec n) (i : Fin m) :
    applyMat (smul s a) x i = s * applyMat a x i := by
  simp only [applyMat, smul, mul_total, Rat.mul_assoc]

/-- Associativity of a rectangular matrix product acting on a vector. -/
theorem apply_mul (b : Mat m k) (a : Mat k n) (x : Vec n) :
    applyMat (mul b a) x = applyMat b (applyMat a x) := by
  funext i
  simp only [applyMat, mul, total_mul, mul_total, Rat.mul_assoc]
  exact total_swap (fun j p => b i p * (a p j * x j))

end Lora
