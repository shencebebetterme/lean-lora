import Lora

open Lean Lora

private def usage := "lora [CASE.json]           verify a case, or JSON lines on stdin\n" ++
  "lora --emit-lean CASE.json   produce a kernel replay for a small well-formed case\n" ++
  "lora --rounding             replay the scalar binary16 example\n" ++
  "exit 0 verified or emitted, 1 false claim, 2 input or I/O error"

private def badInput (reason : String) : Json :=
  Json.mkObj [("ok", false), ("kind", "input"), ("error", reason)]

private def checkCase (raw : String) : IO UInt32 := do
  match Wire.decode raw with
  | .error e => IO.println (badInput e).compress; return 2
  | .ok t =>
    let (ok, report) := Wire.report t
    IO.println report.compress
    return if ok then 0 else 1

private def run : List String → IO UInt32
  | ["--help"] => do IO.println usage; return 0
  | ["--rounding"] => do
    IO.println (Json.mkObj [
      ("exact", toJson ((2048 + 1 * 1) * 3 : Nat)),
      ("separate", toJson (Half.separate 2048 1 1 3)),
      ("merged", toJson (Half.merged 2048 1 1 3))]).compress
    return 0
  | ["--emit-lean", path] => do
    match Wire.decode (← IO.FS.readFile path) with
    | .error e => IO.eprintln e; return 2
    | .ok t =>
      unless Replay.fits t do IO.eprintln "replay limited to out * in * rank ≤ 128"; return 2
      IO.print (Replay.emit t)
      return 0
  | [path] => do
    if path.startsWith "--" then IO.eprintln usage; return 2
    checkCase (← IO.FS.readFile path)
  | [] => do
    let input ← IO.getStdin
    let mut status : UInt32 := 0
    let mut seen := false
    repeat
      let line ← input.getLine
      if line.isEmpty then break
      unless line.trimAscii.isEmpty do
        seen := true
        status := max status (← checkCase line)
    unless seen do IO.eprintln "no input cases"; return 2
    return status
  | _ => do IO.eprintln usage; return 2

def main (args : List String) : IO UInt32 := do
  try run args
  catch e => IO.eprintln (toString e); return 2
