import Lora

open Lora

namespace Demo

-- Three input features, two outputs, rank two, stored as [in, out].
def adapter : Adapter 2 3 2 :=
  { a := matOf #v[#v[1, 0, -1], #v[2, 1, 0]],
    b := matOf #v[#v[1, -2], #v[3, 1]],
    alpha := 3, rule := .standard (by decide) }

def base : Stored 2 3 true := matOf #v[#v[1, 0], #v[2, -2], #v[-1, 4]]
def correct : Stored 2 3 true := matOf #v[#v[-7/2, 15/2], #v[-1, -1/2], #v[-5/2, -1/2]]
def hidden : Stored 2 3 true := matOf #v[#v[-7/2, 15/2], #v[-1, -1/2], #v[0, -1/2]]
def x := vecOf #v[2, -1, 0]
def bias := vecOf #v[1/2, -1]

example : adapter.scale = 3 / 2 := by decide +kernel

example : accepts base adapter correct := by decide +kernel

example (v : Vec 3) : forward correct bias v = separate base adapter bias v :=
  (accepts_iff_all_inputs base adapter correct bias).mp (by decide +kernel) v

-- This sample never uses the last column, so one corrupted weight is invisible.
example : ∀ p, forward hidden bias x p = separate base adapter bias x p := by decide +kernel
example : accepts base adapter hidden = false := by decide +kernel
example : forward hidden bias (basis 2) 0 ≠ separate base adapter bias (basis 2) 0 :=
  entry_mismatch_witness base adapter hidden bias 0 2 (by decide +kernel)

-- A real half-precision trace with exact mathematical result 6147.
def one : Adapter 1 1 1 :=
  { a := matOf #v[#v[1]], b := matOf #v[#v[1]], alpha := 1, rule := .standard (by decide) }
def large : Stored 1 1 false := matOf #v[#v[2048]]
example : separate large one (vecOf #v[0]) (vecOf #v[3]) 0 = 6147 := by decide +kernel
example : forward (merge large one) (vecOf #v[0]) (vecOf #v[3]) 0 = 6147 := by decide +kernel

end Demo

namespace PeftWords
open Lora.Peft

example : decodeWord .f16 [0,0] = some 0 := by decide +kernel
example : decodeWord .f32 [0,0,0,128] = some 0 := by decide +kernel
example : decodeWord .f16 [1,0] = some (mkRat 1 (2^24)) := by decide +kernel
example : decodeWord .bf16 [1,0] = some (mkRat 1 (2^133)) := by decide +kernel
example : decodeWord .f32 [1,0,0,128] = some (mkRat (-1) (2^149)) := by decide +kernel
example : decodeWord .f64 [0,0,0,0,0,0,248,63] = some (3/2) := by decide +kernel
example : decodeWord .f16 [255,123] = some 65504 := by decide +kernel
example : decodeWord .f16 [0,124] = none := by decide +kernel
example : decodeWord .bf16 [129,127] = none := by decide +kernel
example : decodeWord .f64 [0,0,0,0,0,0,240,255] = none := by decide +kernel
example : decodeWord .f32 [0,0,0,256] = none := by decide +kernel
example : decodeWord .f16 [0] = none := by decide +kernel
example : decodeWord .f16 [1,110] = some 6148 := by decide +kernel
example : decodeWord .f16 [0,110] = some 6144 := by decide +kernel

end PeftWords
