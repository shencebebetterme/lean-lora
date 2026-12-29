import Lora.Check

/-!
One evaluation-mode linear projection with a heterogeneous bank of adapters.
Each mixed-batch request names one adapter or the unmodified base. A separate
forward pass applies a list of active adapters to every row. Arithmetic is exact.
-/
namespace Lora.Mixed

/-- The rank is local to an adapter. The last three arrays come from hooks
on A and B, in the order seen within that adapter's mixed sub-batch. -/
structure Entry (o i : Nat) where
  name : String
  rank : Nat
  factors : Adapter o i rank
  multiplier : Rat
  delta : Mat o i
  gather : List (List Rat)
  hidden : List (List Rat)
  response : List (List Rat)

/-- Adapter keys are positions in the supplied name table. A missing key
means PEFT's explicit `__base__` slot. All five outputs use the same inputs. -/
structure Record (n m o i : Nat) where
  base : Mat o i
  bias : Vec o
  bank : Fin n → Entry o i
  inputs : Mat m i
  requested : Fin m → Option (Fin n)
  dispatched : Fin m → Option (Fin n)
  requestNames : Fin m → String
  dispatchNames : Fin m → String
  mixed : Mat m o
  isolated : Mat m o
  disabled : Mat m o
  active : List (Fin n)
  stacked : Mat m o
  mergeOrder : List (Fin n)
  activeNames : List String
  mergeNames : List String
  mergedWeight : Mat o i
  mergedBias : Vec o
  merged : Mat m o

variable {n m o i : Nat}

def label (t : Record n m o i) : Option (Fin n) → String
  | none => "__base__"
  | some a => (t.bank a).name

/-- Check the host's translation from PEFT names to finite indices. -/
def Labels (t : Record n m o i) : Prop :=
  (List.ofFn (fun a => (t.bank a).name)).Nodup ∧
  "__base__" ∉ List.ofFn (fun a => (t.bank a).name) ∧
  (∀ row, t.requestNames row = label t (t.requested row) ∧
    t.dispatchNames row = label t (t.dispatched row)) ∧
  t.activeNames = t.active.map (fun a => (t.bank a).name) ∧
  t.mergeNames = t.mergeOrder.map (fun a => (t.bank a).name)

instance (t : Record n m o i) : Decidable (Labels t) := by
  unfold Labels
  infer_instance

/-- Ordered row indices sent to one pair of adapter modules. -/
def slots (route : Fin m → Option (Fin n)) (key : Fin n) : List (Fin m) :=
  (List.finRange m).filter fun row => decide (route row = some key)

/-- Read back one row by scanning per-adapter groups in any visiting order. -/
def scan (route : Fin m → Option (Fin n)) (visit : List (Fin n)) (row : Fin m) : List (Fin n) :=
  visit.filter fun key => decide (row ∈ slots route key)

/-- The evaluator may skip unused adapters and visit the others in arbitrary
order. Each must be visited at most once and the selected adapter, if any,
must be visited. Neither assumption depends on the numerical output. -/
theorem scan_eq (route : Fin m → Option (Fin n)) (visit : List (Fin n)) (row : Fin m)
    (once : visit.Nodup) (cover : ∀ a, route row = some a → a ∈ visit) :
    scan route visit row = (route row).toList := by
  have h : (scan route visit row).Perm (route row).toList := by
    have keys : (scan route visit row).Nodup :=
      List.Nodup.sublist List.filter_sublist once
    have dest : (route row).toList.Nodup := by cases route row <;> simp
    apply (List.perm_ext_iff_of_nodup keys dest).mpr
    intro key
    simp only [scan, slots, List.mem_filter, List.mem_finRange, true_and, decide_eq_true_eq,
      Option.mem_toList]
    exact ⟨fun h => h.2, fun eq => ⟨cover _ eq, eq⟩⟩
  cases e : route row <;> rw [e] at h
  · exact h.eq_nil
  · exact h.eq_singleton

/-- The finite checker can choose a canonical order. -/
def grouped (route : Fin m → Option (Fin n)) (row : Fin m) : List (Fin n) :=
  scan route (List.finRange n) row

theorem regroup (route : Fin m → Option (Fin n)) (row : Fin m) :
    grouped route row = (route row).toList :=
  scan_eq route _ row (List.nodup_finRange _) (fun a _ => List.mem_finRange a)

/-- The entire request order, including base slots, is recoverable from
the adapter groups. Equality of inputs or outputs plays no role here. -/
theorem slots_injective {u v : Fin m → Option (Fin n)}
    (h : ∀ a, slots u a = slots v a) : u = v := by
  funext row
  have eq : grouped u row = grouped v row := by simp only [grouped, scan, h]
  rw [regroup, regroup] at eq
  cases hu : u row <;> cases hv : v row <;> simp_all

def project (w : Mat o i) (b : Vec o) (x : Vec i) : Vec o :=
  fun p => applyMat w x p + b p

/-- The independent, one-request reference. -/
def selected (t : Record n m o i) (request : Option (Fin n)) (x : Vec i) : Vec o :=
  match request with
  | none => project t.base t.bias x
  | some key => separate (fan := false) t.base (t.bank key).factors t.bias x

/-- Accumulate the observed delta matrices. No factor multiplication here. -/
def assemble (t : Record n m o i) : List (Fin n) → Mat o i
  | [] => t.base
  | key :: rest => add (assemble t rest) (t.bank key).delta

/-- Evaluate each pair separately on the original input. This sum has no
cross terms between different adapter factors. The base bias occurs once. -/
def compose (t : Record n m o i) : List (Fin n) → Vec i → Vec o
  | [], x => project t.base t.bias x
  | key :: rest, x =>
    let d := (t.bank key).factors
    fun p => compose t rest x p + d.scale * applyMat d.b (applyMat d.a x) p

theorem assemble_perm (t : Record n m o i) {xs ys : List (Fin n)} (h : xs.Perm ys) :
    assemble t xs = assemble t ys := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [assemble, ih]
  | swap =>
    funext p q
    simp only [assemble, add]
    grind
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

/-- Check both the observed PEFT scaling and each coefficient produced
by get_delta_weight. The PEFT profile emits the standard alpha/r rule. -/
def Coefficients (t : Record n m o i) : Prop :=
  ∀ key, (t.bank key).multiplier = (t.bank key).factors.scale ∧
    ∀ p q, (t.bank key).delta p q =
      (t.bank key).multiplier * mul (t.bank key).factors.b (t.bank key).factors.a p q

instance (t : Record n m o i) : Decidable (Coefficients t) := by
  unfold Coefficients
  infer_instance

theorem assemble_equivalent {t : Record n m o i} (h : Coefficients t)
    (keys : List (Fin n)) (x : Vec i) :
    project (assemble t keys) t.bias x = compose t keys x := by
  induction keys with
  | nil => rfl
  | cons key rest ih =>
    have delta : (t.bank key).delta = (t.bank key).factors.delta := by
      funext p q
      rw [(h key).2, (h key).1]
      rfl
    funext p
    simp only [assemble, compose, delta, ← ih, project, apply_add, Adapter.delta,
      apply_smul, apply_mul]
    grind

/-- Apply a grouped batch to any input at this row, even a probe the
runtime never evaluated. A base row has an empty update list. -/
theorem grouped_equivalent {t : Record n m o i} (h : Coefficients t)
    (groups : ∀ a, slots t.dispatched a = slots t.requested a) (row : Fin m) (x : Vec i) :
    project (assemble t (grouped t.dispatched row)) t.bias x =
      selected t (t.requested row) x := by
  rw [regroup, slots_injective groups, assemble_equivalent h]
  cases t.requested row <;> rfl

/-- Match the three measured hook arrays against each ordered sub-batch. -/
def Hooks (t : Record n m o i) (route : Fin m → Option (Fin n)) : Prop :=
  ∀ key, let e := t.bank key
    let rows := slots route key
    e.gather = rows.map (fun row => List.ofFn (t.inputs row)) ∧
    e.hidden = rows.map (fun row => List.ofFn (applyMat e.factors.a (t.inputs row))) ∧
    e.response = rows.map (fun row =>
      List.ofFn (applyMat e.factors.b (applyMat e.factors.a (t.inputs row))))

instance (t : Record n m o i) (route : Fin m → Option (Fin n)) : Decidable (Hooks t route) := by
  unfold Hooks
  infer_instance

/-- Finite checks over group indices, factors, stored weights and observations.
Only the sample rows are evaluated. Neither a universal output comparison
nor the composition reference is used to accept the record. -/
def Matches (t : Record n m o i) : Prop :=
  Labels t ∧ Coefficients t ∧
  (∀ a, slots t.dispatched a = slots t.requested a) ∧
  Hooks t t.dispatched ∧
  t.active.Nodup ∧ t.mergeOrder.Perm t.active ∧
  (∀ p q, t.mergedWeight p q = assemble t t.mergeOrder p q) ∧
  (∀ p, t.mergedBias p = t.bias p) ∧
  ∀ row p,
    t.mixed row p = project (assemble t (grouped t.dispatched row)) t.bias (t.inputs row) p ∧
    t.isolated row p = t.mixed row p ∧
    t.disabled row p = project t.base t.bias (t.inputs row) p ∧
    t.merged row p = project t.mergedWeight t.mergedBias (t.inputs row) p ∧
    t.stacked row p = t.merged row p

instance (t : Record n m o i) : Decidable (Matches t) := by
  unfold Matches
  infer_instance

/-- PEFT uses a set of adapter names for the mixed pass. The order of
that traversal need not be captured or fixed by a Python hash seed. -/
def AnyTraversal (t : Record n m o i) : Prop :=
  ∀ visit : List (Fin n), visit.Nodup →
    (∀ row a, t.dispatched row = some a → a ∈ visit) →
    ∀ row x, project (assemble t (scan t.dispatched visit row)) t.bias x =
      selected t (t.requested row) x

/-- The per-request and multi-adapter claims hold for *all* rational inputs.
The five measured arrays and the intermediate hooks have separate obligations
at the recorded sample. Equality of two recorded arrays alone is insufficient. -/
def Spec (t : Record n m o i) : Prop :=
  (∀ row x, project (assemble t (grouped t.dispatched row)) t.bias x =
    selected t (t.requested row) x) ∧
  (∀ order, order.Perm t.active → ∀ x, project t.mergedWeight t.mergedBias x =
    compose t order x) ∧
  AnyTraversal t ∧ t.dispatched = t.requested ∧ t.dispatchNames = t.requestNames ∧
  t.mergeNames.Perm t.activeNames ∧ Hooks t t.requested ∧
  ∀ row, t.mixed row = selected t (t.requested row) (t.inputs row) ∧
    t.isolated row = selected t (t.requested row) (t.inputs row) ∧
    t.disabled row = project t.base t.bias (t.inputs row) ∧
    t.merged row = compose t t.active (t.inputs row) ∧
    t.stacked row = compose t t.active (t.inputs row)

/-- Recover each original request and establish both projection laws from
finite data. In particular any permutation of the active names is sound. -/
theorem sound {t : Record n m o i} (h : Matches t) : Spec t := by
  obtain ⟨⟨_, _, names, active, mergedNames⟩, coeff, groups, hooks, _, order, weight, bias, outputs⟩ := h
  have mixed := grouped_equivalent coeff groups
  have identity := slots_injective groups
  have stacked : ∀ keys, keys.Perm t.active → ∀ x,
      project t.mergedWeight t.mergedBias x = compose t keys x := by
    intro keys hp x
    have hw : t.mergedWeight = assemble t t.mergeOrder :=
      funext fun p => funext (weight p)
    rw [hw, funext bias, assemble_perm t (order.trans hp.symm), assemble_equivalent coeff]
  have labels : t.dispatchNames = t.requestNames := by
    funext row
    rw [(names row).2, (names row).1, identity]
  have perm : t.mergeNames.Perm t.activeNames := by
    rw [active, mergedNames]
    exact order.map _
  have traversal : AnyTraversal t := by
    intro visit once cover row x
    rw [scan_eq _ visit row once (cover row), ← regroup]
    exact mixed row x
  refine ⟨mixed, stacked, traversal, identity, labels, perm, identity ▸ hooks, ?_⟩
  intro row
  have observed : t.mixed row = selected t (t.requested row) (t.inputs row) :=
    (funext fun p => (outputs row p).1).trans (mixed row (t.inputs row))
  have merged : t.merged row = compose t t.active (t.inputs row) :=
    (funext fun p => (outputs row p).2.2.2.1).trans (stacked t.active (.refl _) (t.inputs row))
  exact ⟨observed, (funext fun p => (outputs row p).2.1).trans observed,
    funext fun p => (outputs row p).2.2.1, merged,
    (funext fun p => (outputs row p).2.2.2.2).trans merged⟩

end Lora.Mixed
