import KernelProofs.Search
import KernelProofs.Decode
import KernelProofs.Rules

/-!
Runs a kernel on the machine of `Machine.lean`, with real numbers. This serves two tests: what an ordinary test of
a kernel notices, and what the proof notices beyond it.
-/

open Kernels

/-- A memory of `bytes` from address 0 on. An address behind it holds zero, and no right covers it. -/
def ofArena (bytes : ByteArray) : Word → Byte := fun a => if h : a.toNat < bytes.size then bytes[a.toNat].toBitVec else 0

/-- The bytes that an instruction stores: the first address and the count. -/
def Kernels.Instruction.stores (i : Instruction) (s : State) : Option (Word × Nat) :=
  match i with
  | .save a _ | .subMemory a _ => some (a.at s.general, 8)
  | .push _ => some (s.general stackPointer - 8, 8)
  | .saveVector a n _ => some (a.at s.general, n)
  | _ => none

inductive Ending where
  | returned (to : Word) (s : State) (arena : ByteArray)
  /-- An access without the right to it, or an instruction without a meaning. -/
  | stopped (at_ : Nat)
  | endless

/-- Runs up to `fuel` instructions. Each answer is worked out at once, so a run stays fast. -/
def emulate (program : Program) (rights : Rights) (arena : ByteArray) (start : State) (fuel : Nat) : Ending := Id.run do
  let mut arena := arena
  let mut s := { start with memory := ofArena arena }
  let mut at_ := 0
  for _ in List.range fuel do
    let some (i, next) := program.fetch at_ | return .stopped at_
    match i.run program rights next s with
    | none => return .stopped at_
    | some (.back to, out) => return .returned to { out with memory := ofArena arena } arena
    | some (.go to, out) =>
      let mut out := out
      if let some (a, n) := i.stores s then
        let bytes := (Array.range n).map fun k => out.memory (a + BitVec.ofNat 64 k)
        for k in List.range n do arena := arena.set! ((a + BitVec.ofNat 64 k).toNat) ⟨bytes[k]!⟩
        out := { out with memory := ofArena arena }
      if let .vector t .. := i then
        let lanes := (Array.range 64).map (out.vector t)
        let old := s.vector
        out := { out with vector := set old t fun k => lanes[k]! }
      let numbers := (Array.range 16).map out.general
      s := { out with general := fun r => numbers[r]! }
      at_ := to
  return .endless

/-- A stream of numbers that looks random. -/
def mix (seed n : Nat) : UInt64 :=
  let z : UInt64 := UInt64.ofNat seed * 0x9E3779B97F4A7C15 + UInt64.ofNat (n + 1) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  z ^^^ (z >>> 31)

def randomByte (seed n : Nat) : UInt8 := (mix seed (n / 8) >>> (8 * (n % 8)).toUInt64).toUInt8

/-! ### A call as a test makes it -/

def arenaSize : Nat := 0x40000
def headersIn : Nat := 0x1000
def headersOut : Nat := 0x1800
def factorsAt : Nat := 0x2000
def stackTop : Nat := 0x7000
/-- Each buffer has a page of its own, and starts at an odd place in it. -/
def bufferAt (r : Nat) : Nat := 0x8000 + 0x1800 * r + 64 + (2 * r + 1) % 64
def returnTo : Word := 0x123456789ABC

/-- The memory of every call before the call puts its own numbers there. -/
def noise : ByteArray := ⟨(Array.range arenaSize).map (randomByte 5)⟩

structure Try where
  claim : Claim
  start : Nat
  count : Nat
  seed : Nat

def Try.factor (t : Try) (f : Nat) : Byte :=
  match t.claim.fixed with
  | some factors => factors.getD (f % t.claim.outputs * t.claim.inputs + f / t.claim.outputs) 0
  | none => (randomByte (t.seed + 77) f).toBitVec

def Try.arena (t : Try) : ByteArray := Id.run do
  let c := t.claim
  let mut a := noise
  let putWord (a : ByteArray) (at_ : Nat) (w : Word) : ByteArray := (List.range 8).foldl (fun a k => a.set! (at_ + k) ⟨byteOf w k⟩) a
  for r in List.range c.inputs do a := putWord a (headersIn + 24 * r) (BitVec.ofNat 64 (bufferAt r - t.start))
  for o in List.range c.outputs do a := putWord a (headersOut + 24 * o) (BitVec.ofNat 64 (bufferAt (c.inputs + o) - t.start))
  -- The inputs differ from call to call.
  for r in List.range c.inputs do for q in List.range (t.count + 8) do a := a.set! (bufferAt r + q) (randomByte t.seed (0x1000 * r + q))
  for f in List.range (c.inputs * c.outputs) do
    let m := matrixOf (t.factor f)
    match c.tables with
    | none => a := putWord a (factorsAt + 8 * f) m
    | some size => for high in [false, true] do
        for k in List.range size do a := a.set! (factorsAt + 2 * size * f + (if high then size else 0) + k) ⟨tableByte m high (k % 16)⟩
  return putWord a stackTop returnTo

def Try.state (t : Try) : State where
  general r := match r with
    | 7 => BitVec.ofNat 64 factorsAt | 6 => BitVec.ofNat 64 headersIn | 2 => BitVec.ofNat 64 headersOut
    | 1 => BitVec.ofNat 64 t.start | 8 => BitVec.ofNat 64 t.count | 4 => BitVec.ofNat 64 stackTop
    | r => (mix t.seed (1000 + r)).toBitVec
  vector r k := (randomByte t.seed (100000 + 64 * r + k)).toBitVec
  zero := some false
  below := some false
  sign := some false
  memory := fun _ => 0

/-- What a process allows: every byte of the arena. A real process is about as generous. -/
def anywhere : Rights := ⟨fun a => a.toNat < arenaSize, fun a => a.toNat < arenaSize⟩

/-- What `Claim.Ready` allows, and no byte more. -/
def Try.strict (t : Try) : Rights :=
  let c := t.claim
  let factorBytes := if c.fixed.isSome then 0 else c.inputs * c.outputs * (match c.tables with | none => 8 | some size => 2 * size)
  let output (a : Nat) := (List.range c.outputs).any fun o => bufferAt (c.inputs + o) ≤ a && a < bufferAt (c.inputs + o) + t.count
  let stack (a : Nat) := stackTop - c.frame ≤ a && a < stackTop
  let header (from_ n a : Nat) := from_ ≤ a && a < from_ + 24 * n && (a - from_) % 24 < 8
  ⟨fun a => let a := a.toNat
      stack a || output a || (stackTop ≤ a && a < stackTop + 8) || (factorsAt ≤ a && a < factorsAt + factorBytes)
        || header headersIn c.inputs a || header headersOut c.outputs a
        || (List.range c.inputs).any fun r => bufferAt r ≤ a && a < bufferAt r + t.count,
   fun a => stack a.toNat || output a.toNat⟩

inductive Outcome where
  | good
  /-- The bytes in or around an output are wrong. -/
  | wrongBytes
  /-- The process would crash or hang, or the simulator knows no meaning. -/
  | crash (at_ : Nat)
  /-- All bytes are right, but a register of the caller changed. -/
  | register
  deriving BEq, Repr

/-- A call that shows that the rules of a claim can be kept: one pass and one more byte. -/
def Kernels.Claim.possible (c : Claim) : Bool :=
  let t : Try := ⟨c, 32, c.pass + 1, 1⟩
  let factors := (Array.range (c.inputs * c.outputs)).map fun f => matrixOf (t.factor f)
  let memory := ofArena t.arena
  c.keeps ⟨{ t.state with memory }, fun r => BitVec.ofNat 64 (bufferAt r - t.start), fun f => factors.getD f 0⟩ t.strict

/-- A call with its memory, and what each output must hold afterwards, with 64 bytes on both sides. -/
structure Prepared where
  try_ : Try
  before : ByteArray
  want : Array ByteArray

def Try.prepare (t : Try) : Prepared := Id.run do
  let c := t.claim
  let before := t.arena
  let coded := t.count / c.pass * c.pass
  let factors := (Array.range (c.inputs * c.outputs)).map fun f => matrixOf (t.factor f)
  let want := (Array.range c.outputs).map fun o => ByteArray.mk <| (Array.range (t.count + 128)).map fun q =>
    let old := before[bufferAt (c.inputs + o) - 64 + q]!
    if 64 ≤ q ∧ q < 64 + coded then
      (List.range c.inputs).foldl (fun x r => x ^^^ ⟨apply factors[r * c.outputs + o]! (before[bufferAt r + (q - 64)]!).toBitVec⟩) (if c.adds then old else 0)
    else old
  return ⟨t, before, want⟩

/-- Runs one call and looks at what a test looks at: every output with 64 bytes on both sides. -/
def Prepared.run (p : Prepared) (program : Program) (rights : Rights) : Outcome := Id.run do
  let t := p.try_
  let c := t.claim
  match emulate program rights p.before t.state 20000 with
  | .stopped at_ => return .crash at_
  | .endless => return .crash 0
  | .returned to s after =>
    if to != returnTo || s.general stackPointer != BitVec.ofNat 64 (stackTop + 8) then return .crash 0
    for o in List.range c.outputs do
      let at_ := bufferAt (c.inputs + o) - 64
      if after.extract at_ (at_ + t.count + 128) != p.want[o]! then return .wrongBytes
    if Claim.keptRegisters.any fun r => s.general r != t.state.general r then return .register
    return .good
