import KernelProofs

/-! Counts how many deliberate faults the check notices: every byte of the code of a kernel, changed in one bit. -/

open Kernels

def passes_ (c : Claim) (code : ByteArray) : Bool :=
  let program := X86.program code
  match c.plan program with | none => false | some plan => c.check program plan

/-- The faults of a kernel that the check accepts: the byte, the bit, and the instruction before and after. -/
def accepted (c : Claim) (code : ByteArray) (step : Nat) : Nat × List String := Id.run do
  let mut count := 0
  let mut out := #[]
  -- The start of each instruction.
  let mut starts := #[]
  let mut at_ := 0
  for _ in List.range 20000 do
    match (X86.program code).fetch at_ with
    | some (i, next) => starts := starts.push (at_, next, i); at_ := next; if i = .return_ then break
    | none => break
  for (start, next, i) in starts do
    for byte in List.range (next - start) do
      for bit in List.range 8 do
        if (8 * (start + byte) + bit) % step ≠ 0 then continue
        count := count + 1
        let changed := code.set! (start + byte) (code[start + byte]! ^^^ (1 <<< bit.toUInt8))
        if passes_ c changed then
          let part (code : ByteArray) : String := " ".intercalate ((List.range (next - start)).map fun k => toString code[start + k]!)
          let same := ((X86.program changed).fetch start).map Prod.fst = some i
          out := out.push s!"{if same then "same" else "other"};{part code};{part changed}"
  return (count, out.toList)
