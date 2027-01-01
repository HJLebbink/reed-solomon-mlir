import KernelProofs.Field

/-!
The machine that runs a kernel: registers, the zero flag, and a memory of 2^64 bytes.

No theorem checks this page. It says what an instruction does, so read it with the manual of the
processor beside it. An access to a byte without the right to it stops the machine without an answer.
-/

namespace Kernels

/-! ### Bytes and words -/

/-- Eight bytes as one number, the lowest byte first. -/
def wordOf (bytes : Nat → Byte) : Word := ofBits (fun k => (bytes (k / 8)).getLsbD (k % 8)) 64

/-- Byte `k` of a number. -/
def byteOf (word : Word) (k : Nat) : Byte := ofBits (fun i => word.getLsbD (8 * k + i)) 8

theorem wordOf_congr {f g : Nat → Byte} (h : ∀ k, k < 8 → f k = g k) : wordOf f = wordOf g := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [wordOf, getLsbD_ofBits, hi, h (i / 8) (by omega)]

theorem wordOf_byteOf (w : Word) : wordOf (byteOf w) = w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have h1 : i % 8 < 8 := by omega
  have h2 : 8 * (i / 8) + i % 8 = i := by omega
  simp only [wordOf, byteOf, getLsbD_ofBits, hi, h1, h2, decide_true, Bool.true_and]

theorem byteOf_wordOf (f : Nat → Byte) {k : Nat} (h : k < 8) : byteOf (wordOf f) k = f k := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have h1 : 8 * k + i < 64 := by omega
  have h2 : (8 * k + i) / 8 = k := by omega
  have h3 : (8 * k + i) % 8 = i := by omega
  simp only [wordOf, byteOf, getLsbD_ofBits, hi, h1, h2, h3, decide_true, Bool.true_and]

/-! ### The state -/

/-- A function with another value at one place. -/
def set (f : Nat → α) (at_ : Nat) (value : α) : Nat → α := fun k => if k = at_ then value else f k

structure State where
  /-- The general registers, in the order of the encoding: `rax`, `rcx`, `rdx`, `rbx`, `rsp`, ... -/
  general : Nat → Word
  /-- The 64 bytes of each vector register. -/
  vector : Nat → Nat → Byte
  /-- The flags of the last result: whether it is zero, whether a subtraction borrowed (the carry flag), and the
  highest bit. A flag is nothing where this page does not say what an instruction leaves in it. -/
  zero : Option Bool
  below : Option Bool
  sign : Option Bool
  memory : Word → Byte

/-- The bytes that the kernel may read, and the bytes that it may write. -/
structure Rights where
  read : Word → Bool
  write : Word → Bool

/-- An address: a register, a register times a scale, and a distance. -/
structure Address where
  base : Option Nat
  index : Option (Nat × Word)
  distance : Word
  deriving DecidableEq, Repr, Inhabited

def Address.at (a : Address) (general : Nat → Word) : Word :=
  (match a.base with | none => 0 | some r => general r)
    + (match a.index with | none => 0 | some (r, scale) => scale * general r) + a.distance

/-- `count` bytes from an address on, where the kernel may read them all. -/
def State.load (s : State) (rights : Rights) (a : Word) (count : Nat) : Option (Nat → Byte) :=
  if ∀ k, k < count → rights.read (a + BitVec.ofNat 64 k) = true then some fun k => s.memory (a + BitVec.ofNat 64 k) else none

/-- A memory with `count` other bytes from an address on. -/
def put (memory : Word → Byte) (a : Word) (count : Nat) (bytes : Nat → Byte) : Word → Byte :=
  fun b => if (b - a).toNat < count then bytes (b - a).toNat else memory b

/-- Writes `count` bytes from an address on, where the kernel may write them all. -/
def State.store (s : State) (rights : Rights) (a : Word) (count : Nat) (bytes : Nat → Byte) : Option State :=
  if ∀ k, k < count → rights.write (a + BitVec.ofNat 64 k) = true then some { s with memory := put s.memory a count bytes } else none

/-! ### Instructions -/

/-- What a general instruction reads. -/
inductive Source where
  | register (r : Nat)
  | number (value : Word)
  | memory (a : Address)
  deriving DecidableEq, Repr, Inhabited

/-- What a vector instruction reads. A source in memory gives `count` bytes, again and again. A constant
stands in the code, at the given distance from the first instruction. -/
inductive VectorSource where
  | register (r : Nat)
  | memory (a : Address) (count : Nat)
  | constant (at_ count : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- What a vector instruction computes. -/
inductive Operation where
  | move
  | xor
  | and
  | add
  /-- Ones where the first byte is the greater one of two signed bytes. -/
  | greater
  /-- Any function of three bits: bit `4 * a + 2 * b + c` of the number is the answer. -/
  | ternary (table : Byte)
  /-- Lanes of 16 bits, shifted right. -/
  | shiftRight (count : Nat)
  /-- A byte of the first source, from the same block of 16 bytes, by the index in the second source. -/
  | lookup
  /-- The product of a matrix of the second source and a byte of the first source. -/
  | affine
  deriving DecidableEq, Repr, Inhabited

/-- Byte `k` of a register whose lanes of 16 bits move right by `count` bits. -/
def shiftLanes (count : Nat) (a : Nat → Byte) (k : Nat) : Byte :=
  ofBits (fun i => let j := 8 * (k % 2) + i + count
    if j < 8 then (a (2 * (k / 2))).getLsbD j else if j < 16 then (a (2 * (k / 2) + 1)).getLsbD (j - 8) else false) 8

/-- Byte `k` of the answer of an operation. -/
def Operation.at : Operation → List (Nat → Byte) → Nat → Byte
  | .move, [a], k => a k
  | .xor, [a, b], k => a k ^^^ b k
  | .and, [a, b], k => a k &&& b k
  | .add, [a, b], k => a k + b k
  | .greater, [a, b], k => if (b k).slt (a k) then 0xFF#8 else 0#8
  | .ternary table, [a, b, c], k =>
    ofBits (fun i => table.getLsbD (4 * ((a k).getLsbD i).toNat + 2 * ((b k).getLsbD i).toNat + ((c k).getLsbD i).toNat)) 8
  | .shiftRight count, [a], k => shiftLanes count a k
  | .lookup, [table, index], k => if (index k).getLsbD 7 then 0#8 else table (16 * (k / 16) + (index k).toNat % 16)
  | .affine, [x, matrix], k => apply (wordOf fun b => matrix (8 * (k / 8) + b)) (x k)
  | _, _, _ => 0#8

/-- The number of the stack pointer. -/
def stackPointer : Nat := 4

/-- What a jump asks: a flag has the given value. -/
inductive Condition where
  | zero (value : Bool)
  | below (value : Bool)
  | sign (value : Bool)
  deriving DecidableEq, Repr, Inhabited

/-- Whether the jump is taken, where the flag is known. -/
def Condition.holds : Condition → State → Option Bool
  | .zero value, s => s.zero.map (· == value)
  | .below value, s => s.below.map (· == value)
  | .sign value, s => s.sign.map (· == value)

inductive Instruction where
  | move (target : Nat) (source : Source)
  /-- The lowest 32 bits of a register. The upper half of the target becomes zero, as for every operation on 32 bits. -/
  | moveLow (target source : Nat)
  | save (target : Address) (source : Nat)
  | address (target : Nat) (source : Address)
  | add (target : Nat) (source : Source)
  | sub (target : Nat) (source : Source)
  /-- Takes a number from eight bytes in memory. -/
  | subMemory (target : Address) (value : Word)
  | compare (left : Nat) (right : Source)
  /-- Ands a byte with a mask, for the flags only. The byte is the lowest one of the source. -/
  | testByte (source : Source) (mask : Byte)
  | and (target : Nat) (value : Word)
  /-- `and` on the lowest 32 bits. -/
  | andLow (target : Nat) (value : BitVec 32)
  | shiftRight (target count : Nat)
  | shiftLeft (target count : Nat)
  /-- `shl` on the lowest 32 bits. -/
  | shiftLeftLow (target count : Nat)
  | clear (target : Nat)
  | push (source : Nat)
  | pop (target : Nat)
  | jumpIf (condition : Condition) (to : Nat)
  | jump (to : Nat)
  /-- Computes the lowest `bytes` bytes of a vector register, and clears the other bytes. -/
  | vector (target bytes : Nat) (operation : Operation) (sources : List VectorSource)
  | saveVector (target : Address) (bytes source : Nat)
  /-- `vzeroupper`. -/
  | clearUpper
  | nothing
  | return_
  deriving DecidableEq, Repr, Inhabited

/-- A program: the instruction at a place with the place of the next one, and the bytes of the code. -/
structure Program where
  fetch : Nat → Option (Instruction × Nat)
  byte : Nat → Option Byte

/-- Where the machine goes: to a place of the code, or back to the caller at an address. -/
inductive Next where
  | go (at_ : Nat)
  | back (to : Word)

def Source.read (source : Source) (rights : Rights) (s : State) : Option Word :=
  match source with
  | .register r => some (s.general r)
  | .number value => some value
  | .memory a => (s.load rights (a.at s.general) 8).map wordOf

def VectorSource.read (source : VectorSource) (program : Program) (rights : Rights) (s : State) : Option (Nat → Byte) :=
  match source with
  | .register r => some (s.vector r)
  | .memory a count => (s.load rights (a.at s.general) count).map fun bytes k => bytes (k % count)
  | .constant at_ count =>
    if ∀ k, k < count → (program.byte (at_ + k)).isSome then some fun k => (program.byte (at_ + k % count)).getD 0 else none

/-- The state after a result: the zero flag tells whether the number is zero. -/
def State.result (s : State) (value : Word) : State := { s with zero := some (value == 0), below := none, sign := none }

/-- The state with another number in a register, and the zero flag of that number. -/
def State.answer (s : State) (target : Nat) (value : Word) : State := { s with general := set s.general target value }.result value

/-- The lowest 32 bits of a number, with zeros above. -/
def low32 (value : Word) : Word := (value.setWidth 32).setWidth 64

/-- One instruction. -/
def Instruction.run (i : Instruction) (program : Program) (rights : Rights) (next : Nat) (s : State) : Option (Next × State) :=
  match i with
  | .move target source => (source.read rights s).map fun v => (.go next, { s with general := set s.general target v })
  | .moveLow target source => some (.go next, { s with general := set s.general target (low32 (s.general source)) })
  | .save target source => (s.store rights (target.at s.general) 8 (byteOf (s.general source))).map fun s => (.go next, s)
  | .address target source => some (.go next, { s with general := set s.general target (source.at s.general) })
  | .add target source => (source.read rights s).map fun v => (.go next, s.answer target (s.general target + v))
  | .sub target source => (source.read rights s).map fun v => (.go next, s.answer target (s.general target - v))
  | .subMemory target value =>
    ((s.load rights (target.at s.general) 8).map wordOf).bind fun old =>
      (s.store rights (target.at s.general) 8 (byteOf (old - value))).map fun s => (.go next, s.result (old - value))
  | .compare left right => (right.read rights s).map fun v =>
      (.go next, { s with zero := some (s.general left - v == 0), below := some (decide (s.general left < v)), sign := none })
  | .testByte source mask =>
    let byte : Option Byte := match source with
      | .register r => some (byteOf (s.general r) 0)
      | .number _ => none
      | .memory a => (s.load rights (a.at s.general) 1).map fun bytes => bytes 0
    byte.map fun b => (.go next, { s with zero := some (b &&& mask == 0), below := none, sign := some ((b &&& mask).getLsbD 7) })
  | .and target value => some (.go next, s.answer target (s.general target &&& value))
  | .andLow target value => some (.go next, s.answer target (low32 (s.general target) &&& value.setWidth 64))
  | .shiftRight target count =>
    if 0 < count ∧ count < 64 then some (.go next, s.answer target (s.general target >>> count)) else none
  | .shiftLeft target count => if 0 < count ∧ count < 64 then some (.go next, s.answer target (s.general target <<< count)) else none
  | .shiftLeftLow target count => if 0 < count ∧ count < 32 then some (.go next, s.answer target (low32 (s.general target <<< count))) else none
  | .clear target => some (.go next, s.answer target 0)
  | .push source =>
    let top := s.general stackPointer - 8
    (s.store rights top 8 (byteOf (s.general source))).map fun s => (.go next, { s with general := set s.general stackPointer top })
  | .pop target =>
    let top := s.general stackPointer
    ((s.load rights top 8).map wordOf).map fun v =>
      (.go next, { s with general := set (set s.general stackPointer (top + 8)) target v })
  | .jumpIf condition to => (condition.holds s).map fun taken => (.go (if taken then to else next), s)
  | .jump to => some (.go to, s)
  | .vector target bytes operation sources =>
    (sources.mapM fun (source : VectorSource) => source.read program rights s).map fun lanes =>
      (.go next, { s with vector := set s.vector target fun k => if k < bytes then operation.at lanes k else 0 })
  | .saveVector target bytes source => (s.store rights (target.at s.general) bytes (s.vector source)).map fun s => (.go next, s)
  | .clearUpper => some (.go next, { s with vector := fun r k => if r < 16 ∧ 16 ≤ k then 0 else s.vector r k })
  | .nothing => some (.go next, s)
  | .return_ =>
    let top := s.general stackPointer
    ((s.load rights top 8).map wordOf).map fun v => (.back v, { s with general := set s.general stackPointer (top + 8) })

/-- One step from a place of the code. -/
def Program.step (program : Program) (rights : Rights) (at_ : Nat) (s : State) : Option (Next × State) :=
  (program.fetch at_).bind fun (i, next) => i.run program rights next s

/-- The machine starts at a place of the code, makes every step with the right to it, and goes back to
the caller: `to` is the address that it goes back to, and `out` is the state then. -/
inductive Returns (program : Program) (rights : Rights) : Nat → State → Word → State → Prop
  | back : program.step rights at_ s = some (.back to, out) → Returns program rights at_ s to out
  | go : program.step rights at_ s = some (.go next, middle) → Returns program rights next middle to out → Returns program rights at_ s to out

/-! ### Facts about memory -/

theorem add_sub_word (a b : Word) : a + b - a = b := by
  rw [BitVec.add_comm, BitVec.add_sub_cancel]

theorem put_inside (memory : Word → Byte) (a : Word) {count : Nat} (bytes : Nat → Byte) {k : Nat} (h : k < count) (h' : k < 2 ^ 64) :
    put memory a count bytes (a + BitVec.ofNat 64 k) = bytes k := by
  simp only [put, add_sub_word, BitVec.toNat_ofNat, Nat.mod_eq_of_lt h', h, ite_true]

theorem put_outside (memory : Word → Byte) {a b : Word} {count : Nat} (bytes : Nat → Byte) (h : ¬ (b - a).toNat < count) :
    put memory a count bytes b = memory b := by
  simp only [put, h, ite_false]

end Kernels
