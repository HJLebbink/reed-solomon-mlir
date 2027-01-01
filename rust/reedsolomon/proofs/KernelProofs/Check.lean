import KernelProofs.Symbolic

/-!
The check of a kernel with one loop.

The check runs the kernel once with a symbol for the number of the pass. It finds what the registers hold
at the start of every pass, and it runs one pass from there to see that the next pass starts alike.
-/

namespace Kernels

/-- The value at the start of the first pass. -/
def Linear.atFirst (e : Linear) : Linear := { e with parts := e.parts.filter fun p => p.1 ≠ current }

/-- The number that a number of pass `i` is in pass `i + 1`. -/
def Linear.next (e : Linear) : Linear :=
  { e with constant := e.constant + (e.parts.filter fun p => p.1 = current).foldr (fun p s => p.2 + s) 0 }

/-- What a number is at the start of pass `i`, from the first two passes. This is a proposal, and the check proves it. -/
def propose (first second : Linear) : Option Linear :=
  match second.sub first with
  | ⟨step, []⟩ => some (.addTimes step (.name current) first)
  | _ => none

/-- What holds at the start of every pass, from the starts of the first two passes. -/
def Symbolic.propose (first second : Symbolic) : Symbolic where
  general := (Array.range 16).map fun r => do Kernels.propose (← first.register r) (← second.register r)
  vector := (Array.range 32).map fun r => do
    let v ← first.vectorRegister r
    if v.steady ∧ second.vectorRegister r = some v then some v else none
  zero := none
  words := first.words.filterMap fun (p, e) => do return (p, ← Kernels.propose e (← second.words.lookup p))
  vectors := first.vectors.filter fun (p, v) => v.steady ∧ second.vectors.lookup p = some v
  writes := []

/-- `always` without the numbers that a pass, which ends in `last`, does not carry over to the next pass. -/
def Symbolic.refine (always last : Symbolic) : Symbolic :=
  { always with
    general := (Array.range 16).map fun r => (always.register r).filter fun e => last.register r = some e.next
    words := always.words.filter fun (p, e) => last.words.lookup p = some e.next }

/-- Whether everything that `later` knows follows from `s`, where a number `e` of `later` is `change e` of `s`. -/
def Symbolic.gives (s later : Symbolic) (same change : Linear → Linear) : Bool :=
  (List.range 16).all (fun r => match later.register r with | none => true | some e => (s.register r).map same = some (change e))
  && later.general.size = 16 && later.vector.size = 32 && later.zero = none && later.writes = []
  && (List.range 32).all (fun r => match later.vectorRegister r with | none => true | some v => v.steady ∧ s.vectorRegister r = some v)
  && later.words.all (fun w => (s.words.any fun w' => w'.1 = w.1 ∧ same w'.2 = change w.2))
  && later.vectors.all (fun w => w.2.steady && s.vectors.contains w)

/-- The factor of input `r` in output `o`. -/
def Claim.term (c : Claim) (r o distance : Nat) : Key × Word :=
  match c.fixed with
  | none => (⟨[r * c.outputs + o], dataName r distance⟩, identity)
  | some factors => (⟨[], dataName r distance⟩, matrixOf (factors.getD (o * c.inputs + r) 0))

/-- The sum that belongs into the vector of output `o` at a distance of a pass, over the inputs `0` to `n - 1`. -/
def Claim.expected (c : Claim) (o distance : Nat) : Nat → Sum
  | 0 => if c.adds then [(⟨[], dataName (c.inputs + o) distance⟩, identity)] else []
  | r + 1 => let t := c.term r o distance; insertTerm t.1 t.2 (c.expected o distance r)

/-- Whether the pass wrote every vector of every output with the right value. -/
def Claim.passDone (c : Claim) (s : Symbolic) : Bool :=
  (List.range c.outputs).all fun o => (List.range (c.pass / c.width)).all fun u =>
    s.writes.any fun w => w.1 = o ∧ w.2.1 = u * c.width ∧ w.2.2 = .sum (c.expected o (u * c.width) c.inputs)

/-- Whether the kernel may return to the caller now. -/
def Symbolic.finished (s : Symbolic) : Bool :=
  s.register stackPointer = some (.name stackPointer) && Claim.keptRegisters.all fun r => s.register r = some (.name r)

/-- The number of passes minus the number of the pass that ends. -/
def lastPass : Linear := (Linear.sub (.sub (.name passes) (.name current)) (.number 1))

/-- The start of the loop behind a place: the target of the next jump. No proof rests on it. -/
def loopStart (program : Program) : Nat → Nat → Option Nat
  | 0, _ => none
  | fuel + 1, at_ => do
    let (i, next) ← program.fetch at_
    match i with | .jumpIf _ to => some to | .return_ => none | _ => loopStart program fuel next

/-- The sizes for which the proof holds. -/
def Claim.sized (c : Claim) : Bool :=
  (c.width = 32 || c.width = 64) && 0 < c.pass && c.pass ≤ 4096 && c.pass % c.width = 0 && c.frame ≤ 65536
    && c.inputs + c.outputs ≤ 256

/-- How far a check got, for a message. -/
inductive Verdict where
  | correct
  | failed (reason : String) (at_ : Nat)
  deriving DecidableEq, Repr

/-- The most instructions of one run. -/
def fuel : Nat := 20000

/-- The parts that a check finds out. No proof rests on how they are found. -/
structure Plan where
  /-- The start of the loop. -/
  start : Nat
  /-- What holds at the start of every pass. -/
  always : Symbolic
  deriving Repr, DecidableEq

def Claim.plan (c : Claim) (program : Program) : Option Plan := do
  let (at_, s) ← c.walk program { data := false } none fuel 0 .first
  let (_, next) ← program.fetch at_
  let start ← loopStart program fuel next
  let (_, first) ← c.walk program { data := false } (some start) fuel next s
  let (_, second) ← c.walk program { data := true, loose := true } none fuel start first
  let always := first.propose second
  let (_, last) ← c.walk program { data := true } none fuel start always
  return { start, always := always.refine last }

/-- Whether the kernel, run from a place behind the loop, returns to the caller in good order. -/
def Claim.ends (c : Claim) (program : Program) (at_ : Nat) (s : Symbolic) : Bool :=
  match c.walk program { data := false } none fuel at_ s with
  | some (at_, s) => (program.fetch at_).map Prod.fst = some .return_ && s.finished && s.writes = []
  | none => false

/-- The check. -/
def Claim.check (c : Claim) (program : Program) (plan : Plan) : Bool :=
  c.sized &&
  match c.walk program { data := false } none fuel 0 .first with
  | none => false
  | some (branch, s) =>
    match program.fetch branch with
    | some (.jumpIf true exit, next) =>
      s.zero = some (.name passes) && s.writes = [] && c.ends program exit { s with zero := none } &&
      match c.walk program { data := false } (some plan.start) fuel next s with
      | none => false
      | some (head, first) =>
        head = plan.start && first.writes = [] && first.gives plan.always .atFirst .atFirst &&
        match c.walk program { data := true } none fuel plan.start plan.always with
        | none => false
        | some (jump, last) =>
          match program.fetch jump with
          | some (.jumpIf false again, after) =>
            again = plan.start && last.zero = some lastPass && c.passDone last && last.gives plan.always id .next
              && c.ends program after plan.always
          | _ => false
    | _ => false

end Kernels
