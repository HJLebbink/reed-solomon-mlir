import KernelProofs
import Faults

/-! Flips single bits of real kernels, and lists the changed kernels that still pass the check. -/

open Kernels

def main (args : List String) : IO UInt32 := do
  -- Each argument: the inputs, the outputs, the width, the pass, the size of a table or 0, 1 for a kernel that adds,
  -- the bytes of stack, the step or 0 for no changes, the name, and the bytes.
  for file in args do
    let text ← IO.FS.readFile file
    for line in text.splitOn "\n" do
      let [i, o, w, p, t, adds, frame, step, name, bytes] := line.splitOn " " | continue
      let code : ByteArray := ⟨((bytes.splitOn ",").filterMap String.toNat?).toArray.map UInt8.ofNat⟩
      let n (text : String) : Nat := text.toNat?.getD 0
      let tables := if t == "0" then none else some (n t)
      let c : Claim := ⟨n i, n o, n w, n p, n frame, tables, none, adds == "1"⟩
      if n step = 0 then
        IO.println s!"{name} {passes_ c code}"
        continue
      let (count, out) := accepted c code (n step)
      IO.println s!"{name}: unchanged {passes_ c code}, {count} changes, {out.length} accepted"
      for line in out do IO.println s!"  {(line.replace "Kernels." "").replace "\n" " "}"
  return 0
