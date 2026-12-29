import Lora.Check

/-!
Generate a Lean replay from parsed numbers, dimensions and flags only.
No file names, strings supplied by the user or JSON parser are needed to
check the emitted theorem. The data translation is a separate trust boundary.
-/
namespace Lora.Replay

private def rat (x : Rat) : String := s!"mkRat ({x.num}) {x.den}"

private def items {n : Nat} (xs : Fin n → String) : String :=
  "#v[" ++ String.intercalate ", " (List.ofFn xs) ++ "]"

private def vec {n : Nat} (x : Vec n) : String := items fun i => rat (x i)

private def mat {m n : Nat} (x : Mat m n) : String := "matOf " ++ items fun i => vec (x i)

private def physical {o i : Nat} {fan : Bool} (w : Stored o i fan) : String :=
  match fan with
  | false => mat w
  | true => mat w

private def rule {r : Nat} : Rule r → String
  | .standard _ => ".standard (by decide)"
  | .stabilized k _ _ => s!".stabilized {k} (by decide) (by decide)"

def fits (t : Case) : Bool := t.o * t.i * t.r ≤ 128

def emit (t : Case) : String := String.intercalate "\n" [
  "import Lora.Check",
  "open Lora",
  "",
  "def record : Case := {",
  s!"  o := {t.o}, i := {t.i}, r := {t.r}, fan := {t.fan}",
  "  adapter := {",
  s!"    a := {mat t.adapter.a}",
  s!"    b := {mat t.adapter.b}",
  s!"    alpha := {rat t.adapter.alpha}",
  s!"    rule := {rule t.adapter.rule}" ++ " }",
  s!"  base := {physical t.base}",
  s!"  candidate := {physical t.candidate}",
  s!"  bias := vecOf {vec t.bias}",
  s!"  input := vecOf {vec t.input}",
  s!"  claimedScale := {rat t.claimedScale}",
  s!"  output := vecOf {vec t.output}" ++ " }",
  "",
  "set_option maxHeartbeats 4000000 in",
  if t.valid then "theorem replay : record.Spec := (Case.valid_iff record).mp (by decide +kernel)"
    else "theorem replay : ¬ record.Spec := (not_congr (Case.valid_iff record)).mp (by decide +kernel)",
  "#print axioms replay", ""]

end Lora.Replay
