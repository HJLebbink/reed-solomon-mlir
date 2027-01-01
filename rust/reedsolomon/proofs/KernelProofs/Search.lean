import KernelProofs.Check

/-!
Finds the parts of a kernel: the loops, and what holds at their starts. No proof rests on the page, because
`Claim.check` tests what it proposes.
-/

namespace Kernels

/-- The start of the loop behind a place: the target of the next jump back. -/
def loopStart (program : Program) : Nat → Nat → Option Nat
  | 0, _ => none
  | fuel + 1, at_ => do
    let (i, next) ← program.fetch at_
    match i with
    | .jumpIf _ to => if to ≤ at_ then some to else loopStart program fuel next
    | .jump to => loopStart program fuel to
    | .return_ => none
    | _ => loopStart program fuel next

/-- What holds at the start of every turn of `step` passes, from the state before the first one. -/
def Claim.findLoop (c : Claim) (program : Program) (step : Nat) (from_ : Bound) (start : Nat) (first : Symbolic) : Option Loop := do
  let (_, second) ← c.walk program { room := step, loose := true } none fuel start first
  let turn : Linear := Linear.sub (.name current) from_.linear
  let always := first.keep (fun _ later e => do
    match (← later).sub e with
    | ⟨change, []⟩ => if change.toInt % step = 0 then some (.addTimes (BitVec.ofInt 64 (change.toInt / step)) turn (e.settle from_)) else none
    | _ => none) second
  let (_, last) ← c.walk program { room := step } none fuel start always
  return { start, always := always.keep (fun _ later e => if later = some (e.next step) then some e else none) last }

def Claim.plan (c : Claim) (program : Program) : Option Plan := do
  let (at_, s) ← c.walk program { room := 0 } none fuel 0 .first
  let (_, next) ← program.fetch at_
  match c.walk program { room := 0 } none fuel next s with
  | none =>
    let start ← loopStart program fuel next
    let (_, first) ← c.walk program { room := 0 } (some start) fuel next s
    return .one (← c.findLoop program 1 .zero start first)
  | some (branch, s) =>
    let (.jumpIf condition to, next) ← program.fetch branch | none
    (List.range 10).findSome? fun k => do
      let taken ← c.few k s.flag condition
      let (short, main) := if taken then (to, next) else (next, to)
      let s := { s with flag := none }
      let start ← loopStart program fuel main
      let (_, first) ← c.walk program { room := 0 } (some start) fuel main s
      let l ← c.findLoop program (2 ^ k) .zero start first
      let (jump, _) ← c.walk program { room := 2 ^ k } none fuel start l.always
      let (_, after) ← program.fetch jump
      let (branch, long) ← c.walk program { room := 0 } none fuel after l.always
      let (_, join) ← program.fetch branch
      let (_, few) ← c.walk program { room := 0 } (some join) fuel short s
      let always := long.keep (fun _ other e => if other.map (.settle .zero) = some (e.settle .zero) then some e else none) few
      let rest ← match loopStart program fuel join with
        | none => pure Rest.pass
        | some start =>
          (c.walk program { room := 0 } (some start) fuel join always).bind fun (_, first) =>
            (c.findLoop program 1 (.long k) start first).map Rest.loop
      return .long k l ⟨join, always⟩ rest

end Kernels
