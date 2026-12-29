import Lora.Peft

open Lora.Peft

private def decimal (f : Format) (bs : List Nat) : String :=
  match decodeWord f bs with
  | some x => toString x
  | none => "nonfinite"

/-- Enumerate both 16-bit formats. The test driver supplies wider words. -/
def main : IO Unit := do
  let output ← IO.getStdout
  for i in [:65536] do
    let bs := [i % 256, i / 256]
    output.putStrLn s!"{decimal .f16 bs} {decimal .bf16 bs}"
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let some bs := (line.trimAscii.toString.splitOn " ").mapM String.toNat?
      | throw (IO.userError "invalid test bytes")
    unless bs.length == 4 || bs.length == 8 do throw (IO.userError "invalid test word width")
    output.putStrLn (decimal (if bs.length == 4 then .f32 else .f64) bs)
