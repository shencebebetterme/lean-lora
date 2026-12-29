import Lora.Check
import Lean.Data.Json

namespace Lora.Wire
open Lean

private def keys := ["schema", "out_features", "in_features", "r", "fan_in_fan_out",
  "use_rslora", "lora_alpha", "lora_A", "lora_B", "base", "bias", "input",
  "claimed_scale", "claimed_merged", "claimed_output"]

/-- This deliberately narrow JSON profile has one flat object, literal ASCII
strings and no exponents. Count members before Json.parse can coalesce keys. -/
private def preflight (raw : String) : Except String Unit := do
  if raw.utf8ByteSize > 1048576 then throw "case exceeds 1 MiB"
  let mut quoted := false
  let mut count := 0
  let mut depth := 0
  let mut digits := 0
  for c in raw.toSlice do
    if c == '\\' then throw "escaped strings are outside the profile"
    if c == '"' then quoted := !quoted
    if !quoted then
      if c == ':' then count := count + 1
      if c == '{' || c == '[' then depth := depth + 1
      if depth > 3 then throw "excessive JSON nesting"
      if c == '}' || c == ']' then depth := depth - 1
      if (c == 'e' || c == 'E') && digits > 0 then throw "no JSON exponents"
      digits := if c.isDigit then digits + 1 else 0
      if digits > 2 then throw "oversize JSON integer"
  if count != keys.length then throw "unexpected number of fields (missing, duplicate or extra)"

private def natural (j : Json) (key : String) : Except String Nat := do
  let n ← (← j.getObjVal? key).getNat?
  if n < 1 || n > 64 then throw s!"{key} must be in 1..64"
  return n

private def scalar (j : Json) : Except String Rat := do
  let s ← j.getStr?
  if s.utf8ByteSize > 160 then throw "rational exceeds 160 bytes"
  let (num, den) ← match s.splitOn "/" with
    | [num] => pure (num, "1")
    | [num, den] => pure (num, den)
    | _ => throw "expected a rational"
  let some n := num.toInt? | throw "invalid numerator"
  let some d := den.toNat? | throw "invalid denominator"
  if d == 0 then throw "zero denominator"
  let v := mkRat n d
  if toString v != s then throw s!"noncanonical rational {s}"
  return v

private def row {α : Type} (n : Nat) (f : Json → Except String α) (j : Json) :
    Except String (Fin n → α) := do
  let arr ← j.getArr?
  if arr.size != n then throw s!"expected length {n}, received {arr.size}"
  let items ← arr.mapM f
  if h : items.size = n then
    return fun p => items[p.val]'(h.symm ▸ p.isLt)
  throw "unexpected length after decoding"

private def field {α : Type} (j : Json) (k : String) (f : Json → Except String α) :
    Except String α := do
  let data ← j.getObjVal? k
  match f data with
  | .ok v => return v
  | .error e => throw s!"{k}: {e}"

private def matrix (m n : Nat) := row m (row n scalar)

private def physical (o i : Nat) (fan : Bool) (j : Json) :
    Except String (Stored o i fan) :=
  match fan with
  | false => matrix o i j
  | true => matrix i o j

private def rule (r : Nat) (rs : Bool) : Except String (Rule r) := do
  if rs then
    let k := r.sqrt
    if hk : 0 < k then
      if heq : k * k = r then return .stabilized k hk heq
    throw "use_rslora requires a positive square rank in this rational profile"
  if hr : 0 < r then return .standard hr
  throw "rank must be positive"

def decode (raw : String) : Except String Case := do
  preflight raw
  let j ← Json.parse raw
  let obj ← j.getObj?
  unless obj.size == keys.length && keys.all obj.contains do
    throw "expected exactly the lean-lora/v1 keys"
  unless (← field j "schema" Json.getStr?) == "lean-lora/v1" do throw "unknown schema"
  let o ← natural j "out_features"
  let i ← natural j "in_features"
  let r ← natural j "r"
  let fan ← field j "fan_in_fan_out" Json.getBool?
  let rs ← field j "use_rslora" Json.getBool?
  let d : Adapter o i r := {
    a := ← field j "lora_A" (matrix r i)
    b := ← field j "lora_B" (matrix o r)
    alpha := ← field j "lora_alpha" scalar
    rule := ← rule r rs }
  return {
    o, i, r, fan, adapter := d
    base := ← field j "base" (physical o i fan)
    candidate := ← field j "claimed_merged" (physical o i fan)
    bias := ← field j "bias" (row o scalar)
    input := ← field j "input" (row i scalar)
    claimedScale := ← field j "claimed_scale" scalar
    output := ← field j "claimed_output" (row o scalar) }

private def vec {n : Nat} (v : Vec n) : Json := toJson (List.ofFn (fun j => toString (v j)))

private def mismatch (t : Case) : Json := Id.run do
  if t.claimedScale != t.adapter.scale then
    return Json.mkObj [("ok", false), ("kind", "scale"), ("expected", toString t.adapter.scale)]
  let m := merge t.base t.adapter
  for p in List.finRange t.o do
    for q in List.finRange t.i do
      let expected := read m p q
      let actual := read t.candidate p q
      if actual != expected then
        return Json.mkObj [("ok", false), ("kind", "weight"), ("out", toJson p.val),
          ("in", toJson q.val), ("expected", toString expected), ("actual", toString actual),
          ("witness_input", vec (basis q))]
  return Json.mkObj [("ok", false), ("kind", "output"),
    ("expected", vec (forward t.candidate t.bias t.input))]

def report (t : Case) : Bool × Json :=
  if t.valid then (true, Json.mkObj [("ok", true), ("kind", "verified"), ("scale", toString t.adapter.scale),
    ("output", vec t.output), ("fan_in_fan_out", toJson t.fan)])
  else (false, mismatch t)

theorem report_iff (t : Case) : (report t).1 = true ↔ t.Spec := by
  rw [← Case.valid_iff]
  unfold report
  split <;> simp_all

end Lora.Wire
