import Lean
import Lora
import Main

#print axioms Lora.apply_mul
#print axioms Lora.Rule.scale_spec
#print axioms Lora.Rule.standard_spec
#print axioms Lora.Rule.stabilized_spec
#print axioms Lora.stored_delta_transposed
#print axioms Lora.unmerge_merge
#print axioms Lora.merge_commute
#print axioms Lora.merge_equivalent
#print axioms Lora.accepts_iff_all_inputs
#print axioms Lora.entry_mismatch_witness
#print axioms Lora.Half.nearest
#print axioms Lora.Half.peft_trace
#print axioms Lora.Half.noncommutation
#print axioms Lora.Case.valid_iff
#print axioms Lora.Wire.report_iff
#print axioms Lora.Peft.certified
#print axioms Lora.Peft.rejected
#print axioms Lora.Mixed.scan_eq
#print axioms Lora.Mixed.slots_injective
#print axioms Lora.Mixed.assemble_equivalent
#print axioms Lora.Mixed.assemble_perm
#print axioms Lora.Mixed.sound

open Lean in
run_cmd do
  let header := (← getEnv).header
  let mut count : Nat := 0
  for name in header.moduleNames, data in header.moduleData do
    if name.getRoot == `Lora || name == `Main then
      for c in data.constants do
        if c.isAxiom then throwError "unproved declaration {c.name}"
        if c.isTheorem then
          count := count + 1
          for ax in ← collectAxioms c.name do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
              throwError "unexpected dependency {ax} in {c.name}"
  if count == 0 then throwError "no declarations inspected"
  logInfo m!"Axiom audit passed for {count} theorem declarations including generated proofs."
