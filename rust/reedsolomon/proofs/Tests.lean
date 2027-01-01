import Faults
import Std.Data.HashMap

/-!
Flips single bits of real kernels. `tests <file>...` lists the changed kernels that pass the check. `tests gain <file>...`
runs the changed kernels that the check refuses, as an ordinary test would, and counts those that the test does not notice.
-/

open Kernels

/-- One line: the inputs, the outputs, the width, the pass, the size of a table or 0, 1 for a kernel that adds, the bytes of
stack, the step or 0 for the kernel alone, the name, and the bytes. -/
def readLine (line : String) : Option (Claim × Nat × String × ByteArray) := do
  let [i, o, w, p, t, adds, frame, step, name, bytes] := line.splitOn " " | none
  let n (text : String) : Nat := text.toNat?.getD 0
  let code : ByteArray := ⟨((bytes.splitOn ",").filterMap String.toNat?).toArray.map UInt8.ofNat⟩
  return (⟨n i, n o, n w, n p, n frame, if t == "0" then none else some (n t), none, adds == "1"⟩, n step, name, code)

def main (args : List String) : IO UInt32 := do
  let gain := args.head? == some "gain"
  for file in if gain then args.drop 1 else args do
    for line in (← IO.FS.readFile file).splitOn "\n" do
      let some (c, step, name, code) := readLine line | continue
      if step = 0 then
        IO.println s!"{name}: the check says {passes_ c code}, an ordinary test says {repr (tested (tries c) (X86.program code) fun _ => anywhere)}"
        continue
      let calls := tries c
      let count ← IO.mkRef 0
      let accepted ← IO.mkRef 0
      let tally ← IO.mkRef (Std.HashMap.emptyWithCapacity : Std.HashMap String Nat)
      let add (key : String) : IO Unit := tally.modify fun t => t.insert key (t.getD key 0 + 1)
      changes c code step fun (start, next, i) changed ok => do
        count.modify (· + 1)
        let part (code : ByteArray) : String := " ".intercalate ((List.range (next - start)).map fun k => toString code[start + k]!)
        let program := X86.program changed
        if ok then
          accepted.modify (· + 1)
          if !gain then
            let same := (program.fetch start).map Prod.fst = some i
            IO.println s!"  {if same then "same" else "other"};{part code};{part changed}"
          else if tested calls program (·.strict) != .good then IO.println s!"  ACCEPTED BUT WRONG {part code};{part changed}"
        else if gain then
          if (program.fetch start).isNone then add "no meaning" else
            match tested calls program fun _ => anywhere with
            | .good =>
              let why := match tested calls program (·.strict) with
                | .crash _ => "missed: touches memory without a right" | .good => "missed: no call of the test shows it" | _ => "missed: other"
              add why
              IO.println s!"  {why};{part code};{part changed}"
            | .register => add "missed: changes a register of the caller"
            | .wrongBytes => add "seen: wrong bytes"
            | .crash _ => add "seen: crash"
      let kinds ← tally.get
      let found := if gain then toString kinds.toList else ""
      let whole := tested calls (X86.program code) (·.strict) == .good
      IO.println s!"{name}: unchanged {passes_ c code} and {whole}, {← count.get} changes, {← accepted.get} accepted {found}"
  return 0
