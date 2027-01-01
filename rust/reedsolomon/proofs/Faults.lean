import Emulate

/-! Deliberate faults: every byte of the code of a kernel, changed in one bit. -/

open Kernels

def passes_ (c : Claim) (code : ByteArray) : Bool :=
  let program := X86.program code
  match c.plan program with | none => false | some plan => c.check program plan

/-- The calls of an ordinary test: 1, 2, 3 and 20 passes, at two starts. -/
def tries (c : Claim) : List Prepared :=
  [⟨c, 0, c.pass, 1⟩, ⟨c, 0, 2 * c.pass, 2⟩, ⟨c, 32, 3 * c.pass, 3⟩, ⟨c, 0, 20 * c.pass, 4⟩].map Try.prepare

/-- What the tests say about a changed kernel. -/
def tested (calls : List Prepared) (program : Program) (rights : Try → Rights) : Outcome := Id.run do
  let mut out := Outcome.good
  for p in calls do
    match p.run program (rights p.try_) with
    | .good => pure ()
    | .register => out := .register
    | bad => return bad
  return out

/-- The places of the instructions of a kernel. -/
def places (code : ByteArray) : Array (Nat × Nat × Instruction) := Id.run do
  let mut out := #[]
  let mut at_ := 0
  for _ in List.range 20000 do
    match (X86.program code).fetch at_ with
    | some (i, next) => out := out.push (at_, next, i); at_ := next; if i = .return_ then break
    | none => break
  return out

/-- Goes through the changes. `see` gets the place, the changed code, and whether the check accepts it. -/
def changes (c : Claim) (code : ByteArray) (step : Nat) (see : Nat × Nat × Instruction → ByteArray → Bool → IO Unit) : IO Unit := do
  for (start, next, i) in places code do
    for byte in List.range (next - start) do
      for bit in List.range 8 do
        if (8 * (start + byte) + bit) % step ≠ 0 then continue
        let changed := code.set! (start + byte) (code[start + byte]! ^^^ (1 <<< bit.toUInt8))
        see (start, next, i) changed (passes_ c changed)
