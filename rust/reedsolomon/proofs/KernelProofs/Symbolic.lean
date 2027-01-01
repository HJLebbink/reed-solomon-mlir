import KernelProofs.Claims

/-!
The symbolic machine: it runs a kernel once for all calls.
-/

namespace Kernels

/-! ### Names

The names 0 to 15 stand for the arguments and the other general registers at the first instruction. -/

/-- The name of the count of passes. -/
def passes : Nat := 16
/-- The name of the number of the pass that runs. -/
def current : Nat := 17
/-- The name of the lowest 32 bits of the count of passes. -/
def passesLow : Nat := 18
/-- The name of the count of passes, rounded down to a multiple of `2 ^ k`: the passes that a loop codes that takes
`2 ^ k` of them at once. -/
def long (k : Nat) : Nat := 20 + k
/-- The name of the count of passes that such a loop leaves. -/
def left (k : Nat) : Nat := 30 + k
/-- The name of the address of a buffer. -/
def bufferName (r : Nat) : Nat := 40 + r

/-- The number behind a name, in pass `i`. -/
def Claim.names (c : Claim) (call : Call) (i n : Nat) : Word :=
  if n < 16 then call.state.general n
  else if n = passes then BitVec.ofNat 64 (call.count / c.pass)
  else if n = current then BitVec.ofNat 64 i
  else if n = passesLow then BitVec.ofNat 64 (call.count / c.pass % 2 ^ 32)
  else if n < 30 then BitVec.ofNat 64 (call.count / c.pass / 2 ^ (n - 20) * 2 ^ (n - 20))
  else if n < 40 then BitVec.ofNat 64 (call.count / c.pass % 2 ^ (n - 30))
  else call.buffer (n - 40)

/-- The name of the vector of data that starts at a distance in the current pass of a buffer. -/
def dataName (r distance : Nat) : Nat := 65536 * r + distance

/-- What the names of a sum stand for in pass `i`. -/
def Claim.meaning (c : Claim) (call : Call) (i : Nat) : Meaning where
  factor := call.factor
  data name k := call.state.memory (call.place (name / 65536) (i * c.pass + name % 65536 + k))

/-! ### The state -/

/-- What the flags tell. -/
inductive Flag where
  /-- The zero flag: whether a number is zero. -/
  | result (e : Linear)
  /-- The flags of a comparison of two numbers. -/
  | compared (a b : Linear)
  /-- The flags of the lowest byte of the count of bytes, after an `and` with a mask. -/
  | countByte (mask : Byte)
  deriving DecidableEq, Repr, Inhabited

structure Symbolic where
  general : Array (Option Linear)
  vector : Array (Option Value)
  flag : Option Flag
  /-- Numbers on the stack, by their distance from the lowest byte. -/
  words : List (Nat × Linear)
  /-- Vectors on the stack. -/
  vectors : List (Nat × Value)
  /-- What the current pass wrote: the output, the distance in the pass, and the value. -/
  writes : List (Nat × Nat × Value)
  deriving Repr, Inhabited, DecidableEq

namespace Symbolic

def register (s : Symbolic) (r : Nat) : Option Linear := (s.general[r]?).join
def vectorRegister (s : Symbolic) (r : Nat) : Option Value := (s.vector[r]?).join

def setGeneral (s : Symbolic) (r : Nat) (e : Option Linear) : Symbolic := { s with general := s.general.setIfInBounds r e }
def setVector (s : Symbolic) (r : Nat) (v : Option Value) : Symbolic := { s with vector := s.vector.setIfInBounds r v }

/-- Before the first instruction. -/
def first : Symbolic where
  general := (Array.range 16).map fun r => some (.name r)
  vector := Array.replicate 32 none
  flag := none
  words := []
  vectors := []
  writes := []

/-- Whether `a` bytes at `p` and `b` bytes at `q` share no byte. -/
def apart (p a q b : Nat) : Bool := p + a ≤ q || q + b ≤ p

/-- The stack without what overlaps `count` bytes at `p`. -/
def forget (c : Claim) (s : Symbolic) (p count : Nat) : Symbolic :=
  { s with words := s.words.filter fun w => apart w.1 8 p count, vectors := s.vectors.filter fun w => apart w.1 c.width p count }

end Symbolic

/-! ### Places in memory -/

inductive Spot where
  | frame (p : Nat)
  | header (r : Nat)
  | factor (distance : Nat)
  | data (r distance : Nat)
  deriving Repr, DecidableEq

/-- The address of a place. -/
def Claim.addressOf (c : Claim) : Spot → Linear
  | .frame p => ⟨BitVec.ofNat 64 p - BitVec.ofNat 64 c.frame, [(stackPointer, 1)]⟩
  | .header r => if r < c.inputs then ⟨BitVec.ofNat 64 (24 * r), [(6, 1)]⟩ else ⟨BitVec.ofNat 64 (24 * (r - c.inputs)), [(2, 1)]⟩
  | .factor distance => ⟨BitVec.ofNat 64 distance, [(7, 1)]⟩
  | .data r distance => ⟨BitVec.ofNat 64 distance, [(1, 1), (current, BitVec.ofNat 64 c.pass), (bufferName r, 1)]⟩

/-- Guesses the place of an address. -/
def Claim.guess (c : Claim) (e : Linear) : Option Spot :=
  match e.parts with
  | [(name, _)] =>
    if name = stackPointer then some (.frame (e.constant + BitVec.ofNat 64 c.frame).toNat)
    else if name = 6 then some (.header (e.constant.toNat / 24))
    else if name = 2 then some (.header (c.inputs + e.constant.toNat / 24))
    else if name = 7 then some (.factor e.constant.toNat)
    else none
  | [_, _, (name, _)] => some (.data (name - 40) e.constant.toNat)
  | _ => none

/-- The place of an address, where the address is one of a place that the page knows. -/
def Claim.spot (c : Claim) (e : Linear) : Option Spot :=
  (c.guess e).filter fun spot => c.addressOf spot = e

def Symbolic.base (s : Symbolic) : Option Nat → Option Linear
  | none => some (.number 0)
  | some r => s.register r

def Symbolic.index (s : Symbolic) : Option (Nat × Word) → Option Linear
  | none => some (.number 0)
  | some (r, scale) => (s.register r).map fun e => .addTimes scale e (.number 0)

def Symbolic.address (s : Symbolic) (a : Address) : Option Linear :=
  (s.base a.base).bind fun base => (s.index a.index).map fun index => (base.add index).add (.number a.distance)

/-- How the symbolic machine runs. It may read and write the data of `room` passes from the current one on. `loose`
tells whether an address counts as one of the current pass although it does not name the pass. That serves only to
find out what a loop changes, and no proof rests on such a run. -/
structure Mode where
  room : Nat
  loose : Bool := false

def Claim.find (c : Claim) (mode : Mode) (s : Symbolic) (a : Address) : Option Spot := do
  let e ← s.address a
  if mode.loose then
    let bytes := BitVec.ofNat 64 c.pass
    c.spot e <|> c.spot (.addTimes bytes (.name current) e)
      <|> (List.range 10).findSome? fun k => c.spot (.addTimes bytes (.sub (.name current) (.name (long k))) e)
  else c.spot e

/-! ### Reads and writes -/

def Claim.readWord (c : Claim) (s : Symbolic) : Spot → Option Linear
  | .frame p => s.words.lookup p
  | .header r => if r < c.inputs + c.outputs then some (.name (bufferName r)) else none
  | _ => none

def Claim.source (c : Claim) (mode : Mode) (s : Symbolic) : Source → Option Linear
  | .register r => s.register r
  | .number v => some (.number v)
  | .memory a => (c.find mode s a).bind (c.readWord s)

/-- The number whose lowest byte a source holds. -/
def Claim.lowByte (c : Claim) (mode : Mode) (s : Symbolic) : Source → Option Linear
  | .register r => s.register r
  | .number _ => none
  | .memory a => (c.find mode s a).bind fun | .frame p => s.words.lookup p | _ => none

/-- Whether the current pass wrote no byte of the vector at a distance of an output. -/
def Symbolic.fresh (c : Claim) (s : Symbolic) (o distance : Nat) : Bool :=
  s.writes.all fun w => w.1 ≠ o || Symbolic.apart w.2.1 c.width distance c.width

/-- The value of eight bytes, again and again. -/
def repeated (w : Word) : Value :=
  if (List.range 8).all fun k => byteOf w k == byteOf w 0 then .fill (byteOf w 0) else .word w

def Claim.readVector (c : Claim) (mode : Mode) (s : Symbolic) (count : Nat) : Spot → Option Value
  | .frame p => if count = c.width then s.vectors.lookup p else none
  | .header _ => none
  | .factor distance =>
    if c.fixed ≠ none then none
    else match c.tables with
    | some size =>
      let f := distance / (2 * size)
      let high := decide (size ≤ distance % (2 * size))
      if f < c.inputs * c.outputs ∧ distance = 2 * size * f + (if high then size else 0) ∧ count ≤ size ∧ (count = 16 ∨ count = 32 ∨ count = 64) then
        some (.table f high) else none
    | none => if distance / 8 < c.inputs * c.outputs ∧ distance % 8 = 0 ∧ count = 8 then some (.factor (distance / 8)) else none
  | .data r distance =>
    if count = c.width ∧ distance + c.width ≤ mode.room * c.pass ∧ distance < 65536 ∧ (r < c.inputs ∨ (r < c.inputs + c.outputs ∧ s.fresh c (r - c.inputs) distance))
    then some (.sum [(⟨[], dataName r distance⟩, identity)]) else none

def Claim.vectorSource (c : Claim) (program : Program) (mode : Mode) (s : Symbolic) : VectorSource → Option Value
  | .register r => s.vectorRegister r
  | .memory a count => (c.find mode s a).bind (c.readVector mode s count)
  | .constant at_ count => do
    let byte (k : Nat) : Byte := (program.byte (at_ + k % count)).getD 0
    let w := wordOf byte
    if (List.range count).all (fun k => (program.byte (at_ + k)).isSome) && (List.range c.width).all (fun k => byte k == byteOf w (k % 8)) then some (repeated w) else none

def Claim.writeWord (c : Claim) (s : Symbolic) (e : Linear) : Spot → Option Symbolic
  | .frame p => if p + 8 ≤ c.frame then
      let s := s.forget c p 8
      some { s with words := (p, e) :: s.words } else none
  | _ => none

def Claim.writeVector (c : Claim) (mode : Mode) (s : Symbolic) (v : Value) : Spot → Option Symbolic
  | .frame p => if p + c.width ≤ c.frame then
      let s := s.forget c p c.width
      some { s with vectors := (p, v) :: s.vectors } else none
  | .data r distance =>
    if c.inputs ≤ r ∧ r - c.inputs < c.outputs ∧ distance + c.width ≤ mode.room * c.pass ∧ s.fresh c (r - c.inputs) distance then
      some { s with writes := (r - c.inputs, distance, v) :: s.writes } else none
  | _ => none

/-! ### Steps -/

def Symbolic.answer (s : Symbolic) (target : Nat) (e : Linear) : Symbolic := { s.setGeneral target (some e) with flag := some (.result e) }

/-- One instruction that goes on to the next one. -/
def Claim.step (c : Claim) (program : Program) (mode : Mode) (i : Instruction) (s : Symbolic) : Option Symbolic :=
  match i with
  | .move target (.register r) => some (s.setGeneral target (s.register r))
  | .moveLow target source => if s.register source = some (.name passes) then some (s.setGeneral target (some (.name passesLow))) else none
  | .move target source => (c.source mode s source).map fun e => s.setGeneral target (some e)
  | .save target source => do c.writeWord s (← s.register source) (← c.find mode s target)
  | .address target source => (s.address source).map fun e => s.setGeneral target (some e)
  | .add target source => do return s.answer target ((← s.register target).add (← c.source mode s source))
  | .sub target source => do return s.answer target ((← s.register target).sub (← c.source mode s source))
  | .subMemory target value => do
    let spot ← c.find mode s target
    let e := (← c.readWord s spot).sub (.number value)
    return { ← c.writeWord s e spot with flag := some (.result e) }
  | .compare left right => do return { s with flag := some (.compared (← s.register left) (← c.source mode s right)) }
  | .testByte source mask =>
    if c.lowByte mode s source = some (.name 8) then some { s with flag := some (.countByte mask) } else none
  -- The two uses of `and`: the passes of a loop that takes several at once, and those that it leaves.
  | .and target value => do
    let e ← s.register target
    let k ← (List.range 10).find? fun k => value = -BitVec.ofNat 64 (2 ^ k)
    if e = .name passes then some (s.answer target (.name (long k))) else none
  | .andLow target value => do
    let e ← s.register target
    let k ← (List.range 10).find? fun k => value = BitVec.ofNat 32 (2 ^ k - 1)
    if e = .name passesLow then some (s.answer target (.name (left k))) else none
  | .shiftLeft target count => do
    if 0 < count ∧ count < 64 then some (s.answer target (.addTimes (BitVec.ofNat 64 (2 ^ count)) (← s.register target) (.number 0))) else none
  | .shiftLeftLow target count => do
    let e ← s.register target
    let k ← (List.range 10).find? fun k => e = .name (left k)
    if 0 < count ∧ k + count ≤ 31 then some (s.answer target (.addTimes (BitVec.ofNat 64 (2 ^ count)) e (.number 0))) else none
  | .shiftRight target count =>
    if s.register target = some (.name 8) ∧ 2 ^ count = c.pass ∧ 0 < count ∧ count < 64 then some (s.answer target (.name passes)) else none
  | .clear target => some (s.answer target (.number 0))
  | .push source => do
    let top := (← s.register stackPointer).sub (.number 8)
    let s' ← c.writeWord s (← s.register source) (← c.spot top)
    return s'.setGeneral stackPointer (some top)
  | .pop target => do
    let top ← s.register stackPointer
    let e ← c.readWord s (← c.spot top)
    return (s.setGeneral stackPointer (some (top.add (.number 8)))).setGeneral target (some e)
  | .vector target bytes operation sources =>
    match operation, sources with
    | .xor, [.register a, .register b] =>
      if a = b then some (s.setVector target (some (.sum []))) else
        if bytes = c.width then ((sources.mapM (c.vectorSource program mode s)).bind (operate operation)).map fun v => s.setVector target (some v) else none
    | _, _ =>
      if bytes = c.width then ((sources.mapM (c.vectorSource program mode s)).bind (operate operation)).map fun v => s.setVector target (some v) else none
  | .saveVector target bytes source => do
    if bytes = c.width then c.writeVector mode s (← s.vectorRegister source) (← c.find mode s target) else none
  | .clearUpper => some { s with vector := Array.replicate 32 none }
  | .nothing => some s
  | .jumpIf .. | .jump _ | .return_ => none

/-- Runs up to a jump that depends on the zero flag, up to the return, or up to the place `stop`. -/
def Claim.walk (c : Claim) (program : Program) (mode : Mode) (stop : Option Nat) : Nat → Nat → Symbolic → Option (Nat × Symbolic)
  | 0, _, _ => none
  | fuel + 1, at_, s =>
    if stop = some at_ then some (at_, s) else
      (program.fetch at_).bind fun (i, next) =>
        match i with
        | .jumpIf .. | .return_ => some (at_, s)
        | .jump to => c.walk program mode stop fuel to s
        | i => (c.step program mode i s).bind (c.walk program mode stop fuel next)

end Kernels
