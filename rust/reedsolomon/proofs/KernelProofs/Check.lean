import KernelProofs.Symbolic

/-!
The check of a kernel. A kernel has one loop, or a long loop that takes several passes at once and then a rest: one
more pass, or a short loop. The check runs each loop once with a symbol for the number of the pass. It finds what the
registers hold at the start of every turn, and it runs one turn from there to see that the next turn starts alike.
-/

namespace Kernels

/-! ### Numbers at the start of a loop -/

/-- Where a loop starts or ends, as a count of passes. -/
inductive Bound where
  | zero
  | passes
  /-- The passes of a loop that takes `2 ^ k` of them at once. -/
  | long (k : Nat)
  /-- All passes, as the sum of those of the long loop and those that it leaves. -/
  | whole (k : Nat)
  deriving DecidableEq, Repr

def Bound.linear : Bound → Linear
  | .zero => .number 0
  | .passes => .name Kernels.passes
  | .long k => .name (Kernels.long k)
  | .whole k => .add (.name (Kernels.long k)) (.name (left k))

/-- How often a number holds the number of the pass. -/
def Linear.times (e : Linear) : Word := (e.parts.filter fun p => p.1 = current).foldr (fun p s => p.2 + s) 0

/-- A number where a pass starts whose number is known. -/
def Linear.settle (start : Bound) (e : Linear) : Linear :=
  .addTimes e.times start.linear { e with parts := e.parts.filter fun p => p.1 ≠ current }

/-- The number that a number of pass `i` is in pass `i + step`. -/
def Linear.next (step : Nat) (e : Linear) : Linear := { e with constant := e.constant + e.times * BitVec.ofNat 64 step }

/-! ### What holds at the start of every turn -/

/-- Whether everything that `later` knows follows from `s`, where a number `e` of `later` is `change e` of `s`. -/
def Symbolic.gives (s later : Symbolic) (same change : Linear → Linear) : Bool :=
  (List.range 16).all (fun r => match later.register r with | none => true | some e => (s.register r).map same = some (change e))
  && later.general.size = 16 && later.vector.size = 32 && later.flag = none && later.writes = []
  && (List.range 32).all (fun r => match later.vectorRegister r with | none => true | some v => v.steady ∧ s.vectorRegister r = some v)
  && later.words.all (fun w => (s.words.any fun w' => w'.1 = w.1 ∧ same w'.2 = change w.2))
  && later.vectors.all (fun w => w.2.steady && s.vectors.contains w)

/-- The part of `s` that a later state keeps, where a number `e` of `s` becomes `change e` there. This is a proposal: `gives` proves it. -/
def Symbolic.keep (s : Symbolic) (change : Nat → Option Linear → Linear → Option Linear) (other : Symbolic) : Symbolic where
  general := (Array.range 16).map fun r => (s.register r).bind (change r (other.register r))
  vector := (Array.range 32).map fun r => (s.vectorRegister r).filter fun v => v.steady ∧ other.vectorRegister r = some v
  flag := none
  words := s.words.filterMap fun (p, e) => (change 0 (other.words.lookup p) e).map (p, ·)
  vectors := s.vectors.filter fun w => w.2.steady ∧ other.vectors.contains w
  writes := []

/-! ### The answer of a pass -/

/-- The factor of input `r` in output `o`. -/
def Claim.term (c : Claim) (r o distance : Nat) : Key × Word :=
  match c.fixed with
  | none => (⟨[r * c.outputs + o], dataName r distance⟩, identity)
  | some factors => (⟨[], dataName r distance⟩, matrixOf (factors.getD (o * c.inputs + r) 0))

/-- The sum that belongs into the vector of output `o` at a distance of a pass, over the inputs `0` to `n - 1`. -/
def Claim.expected (c : Claim) (o distance : Nat) : Nat → Sum
  | 0 => if c.adds then [(⟨[], dataName (c.inputs + o) distance⟩, identity)] else []
  | r + 1 => let t := c.term r o distance; insertTerm t.1 t.2 (c.expected o distance r)

/-- Whether `step` passes wrote every vector of every output with the right value, and nothing behind them. -/
def Claim.passDone (c : Claim) (step : Nat) (s : Symbolic) : Bool :=
  step * c.pass ≤ 65536 && (s.writes.all fun w => w.2.1 + c.width ≤ step * c.pass) &&
  (List.range c.outputs).all fun o => (List.range (step * c.pass / c.width)).all fun u =>
    s.writes.any fun w => w.1 = o ∧ w.2.1 = u * c.width ∧ w.2.2 = .sum (c.expected o (u * c.width) c.inputs)

/-! ### Jumps -/

/-- The number whose zero the zero flag tells. -/
def Flag.number : Flag → Option Linear
  | .result e => some e
  | .compared a b => some (a.sub b)
  | .countByte _ => none

/-- Whether the zero flag tells that a turn of `step` passes was the last one before `stop`. The code may count in
passes or in bytes, up or down. -/
def Claim.lastTurn (c : Claim) (step : Nat) (stop : Bound) (f : Option Flag) : Bool :=
  let turns := (stop.linear.sub (.name current)).sub (.number (BitVec.ofNat 64 step))
  match f.bind Flag.number with
  | none => false
  | some e => [1, -1, BitVec.ofNat 64 c.pass, -BitVec.ofNat 64 c.pass].any fun by_ => e = .addTimes by_ turns (.number 0)

/-- Whether a jump leaves when fewer than `2 ^ k` passes exist, or whether it leaves in the other case: the answer is
the value of "fewer" with which the jump is taken. The kernel has at least one pass. -/
def Claim.few (c : Claim) (k : Nat) (f : Option Flag) (condition : Condition) : Option Bool :=
  match f, condition with
  | some (.compared a b), .zero v => if k = 1 ∧ a = .name passes ∧ b = .number 1 then some v else none
  | some (.compared a b), .below v => if a = .name 8 ∧ b = .number (BitVec.ofNat 64 (2 ^ k * c.pass)) then some v else none
  | _, _ => none

/-- Whether a jump is taken when the long loop leaves no pass, and in no other case. -/
def Claim.nothingLeft (c : Claim) (k : Nat) (f : Option Flag) (condition : Condition) : Bool :=
  match f, condition with
  | some (.compared a b), .zero true => a = .name (left k) ∧ b = .number 0
  | some (.countByte mask), .zero true => k = 1 ∧ (List.range 8).any fun j => c.pass = 2 ^ j ∧ mask = BitVec.ofNat 8 (2 ^ j)
  | some (.countByte mask), .sign false => k = 1 ∧ c.pass = 128 ∧ mask = 0xFF
  | _, _ => false

/-! ### The parts of a kernel -/

/-- The most instructions of one run. -/
def fuel : Nat := 20000

/-- A loop: its first place, and what holds there at the start of every turn. -/
structure Loop where
  start : Nat
  always : Symbolic
  deriving Repr, DecidableEq

/-- The check of a loop that takes `step` passes per turn, from `from_` to `to`. The answer is the place behind it. -/
def Claim.loop (c : Claim) (program : Program) (step : Nat) (from_ to : Bound) (l : Loop) (first : Symbolic) : Option Nat :=
  if first.writes = [] && first.gives l.always (.settle from_) (.settle from_) then
    (c.walk program { room := step } none fuel l.start l.always).bind fun (jump, last) =>
      match program.fetch jump with
      | some (.jumpIf (.zero false) again, after) =>
        if again = l.start && c.lastTurn step to last.flag && c.passDone step last && last.gives l.always id (.next step) then some after else none
      | _ => none
  else none

/-- Whether the kernel may return to the caller at a place. -/
def Claim.returns (program : Program) (at_ : Nat) (s : Symbolic) : Bool :=
  (program.fetch at_).map Prod.fst = some .return_ && s.writes = [] &&
    s.register stackPointer = some (.name stackPointer) && Claim.keptRegisters.all fun r => s.register r = some (.name r)

/-- Whether the kernel, run from a place where every pass is done, returns to the caller in good order. -/
def Claim.ends (c : Claim) (program : Program) (at_ : Nat) (s : Symbolic) : Bool :=
  match c.walk program { room := 0 } none fuel at_ s with
  | some (at_, s) => Claim.returns program at_ s
  | none => false

/-- What a pass keeps: the numbers that do not name the pass. -/
def Symbolic.still (s : Symbolic) : Symbolic := s.keep (fun _ _ e => if e.next 1 = e then some e else none) s

/-- The rest behind the long loop. -/
inductive Rest where
  /-- One more pass. -/
  | pass
  /-- A loop. -/
  | loop (l : Loop)
  deriving Repr, DecidableEq

/-- Whether the kernel, run from the start of its rest, codes the rest and returns. -/
def Claim.rest (c : Claim) (program : Program) (k : Nat) (at_ : Nat) (s : Symbolic) : Rest → Bool
  | .pass =>
    match c.walk program { room := 1 } none fuel at_ s with
    | some (at_, last) => k = 1 && c.passDone 1 last && last.gives last.still id (.next 1) && Claim.returns program at_ last.still
    | none => false
  | .loop l =>
    match c.walk program { room := 0 } (some l.start) fuel at_ s with
    | some (head, first) => head = l.start && match c.loop program 1 (.long k) (.whole k) l first with
      | some after => c.ends program after l.always
      | none => false
    | none => false

/-- The parts of a kernel. No proof rests on how they are found. -/
inductive Plan where
  | one (l : Loop)
  /-- A loop that takes `2 ^ k` passes per turn, the place where the rest starts with what holds there, and the rest. -/
  | long (k : Nat) (l : Loop) (join : Loop) (rest : Rest)
  deriving Repr, DecidableEq

/-- The sizes for which the proof holds. -/
def Claim.sized (c : Claim) : Bool :=
  (c.width = 32 || c.width = 64) && 0 < c.pass && c.pass ≤ 4096 && c.pass % c.width = 0 && c.frame ≤ 65536
    && c.inputs + c.outputs ≤ 256

/-- The check of what follows the first jump, where at least one pass exists. -/
def Claim.body (c : Claim) (program : Program) (at_ : Nat) (s : Symbolic) : Plan → Bool
  | .one l =>
    match c.walk program { room := 0 } (some l.start) fuel at_ s with
    | some (head, first) => head = l.start && match c.loop program 1 .zero .passes l first with
      | some after => c.ends program after l.always
      | none => false
    | none => false
  | .long k l join rest =>
    0 < k && k < 10 &&
    match c.walk program { room := 0 } none fuel at_ s with
    | none => false
    | some (branch, s) =>
      match program.fetch branch with
      | some (.jumpIf condition to, next) =>
        match c.few k s.flag condition with
        | none => false
        | some taken =>
          let (short, main) := if taken then (to, next) else (next, to)
          -- Fewer passes than one turn: the kernel goes straight to the rest.
          (match c.walk program { room := 0 } (some join.start) fuel short { s with flag := none } with
            | some (at_, s) => at_ = join.start && s.writes = [] && s.gives join.always (.settle .zero) (.settle .zero)
            | none => false) &&
          (match c.walk program { room := 0 } (some l.start) fuel main { s with flag := none } with
            | some (head, first) => head = l.start && match c.loop program (2 ^ k) .zero (.long k) l first with
              | some after => match c.walk program { room := 0 } none fuel after l.always with
                | some (branch, s) => match program.fetch branch with
                  | some (.jumpIf condition exit, next) =>
                    c.nothingLeft k s.flag condition && s.writes = [] && c.ends program exit { s with flag := none } &&
                      next = join.start && s.gives join.always id id
                  | _ => false
                | none => false
              | none => false
            | none => false) &&
          c.rest program k join.start join.always rest
      | _ => false

/-- The check. -/
def Claim.check (c : Claim) (program : Program) (plan : Plan) : Bool :=
  c.sized &&
  match c.walk program { room := 0 } none fuel 0 .first with
  | none => false
  | some (branch, s) =>
    match program.fetch branch with
    | some (.jumpIf (.zero true) exit, next) =>
      s.flag = some (.result (.name passes)) && s.writes = [] && c.ends program exit { s with flag := none } && c.body program next s plan
    | _ => false

end Kernels
