import KernelProofs.Machine

/-!
Reads x86-64 machine code.

No theorem checks this page. An encoding that the page does not name has no meaning, so a kernel with
such an instruction never passes.
-/

namespace Kernels.X86

/-- The operand that a ModRM byte names. -/
inductive Operand where
  | register (r : Nat)
  | memory (a : Address)
  /-- A distance from the end of the instruction. -/
  | code (distance : Int)
  deriving Repr, Inhabited

variable (code : ByteArray)

def byte (at_ : Nat) : Option Nat := (code[at_]?).map UInt8.toNat

/-- `count` bytes as a number, the lowest byte first. -/
def unsigned (at_ : Nat) : Nat → Option Nat
  | 0 => some 0
  | count + 1 => do return (← byte code at_) + 256 * (← unsigned (at_ + 1) count)

def signed (at_ count : Nat) : Option Int := do
  let v ← unsigned code at_ count
  return if 2 * v < 256 ^ count then v else (v : Int) - (256 ^ count : Nat)

def bit (v k : Nat) : Nat := v / 2 ^ k % 2

/-- Reads a ModRM byte with what follows. `r`, `x` and `b` are the higher bits of the three register numbers, and
`step` is the size that multiplies a distance of one byte. The answer is the first register, the
second operand, and the place behind both. -/
def operands (at_ r x b step : Nat) (vector : Bool := false) : Option (Nat × Operand × Nat) := do
  let m ← byte code at_
  let reg := m / 8 % 8 + 8 * r
  let rm := m % 8
  if m / 64 = 3 then return (reg, .register (rm + 8 * b + if vector then 16 * x else 0), at_ + 1)
  let x := x % 2
  let b := b % 2
  if m / 64 = 0 ∧ rm = 5 then return (reg, .code (← signed code (at_ + 1) 4), at_ + 5)
  let (base, index, at_) ← if rm = 4 then do
      let s ← byte code (at_ + 1)
      let index := s / 8 % 8 + 8 * x
      -- A base of 5 without a distance means that no base register exists. No kernel has one.
      if m / 64 = 0 ∧ s % 8 = 5 then none
      pure (s % 8 + 8 * b, if index = 4 then none else some (index, BitVec.ofNat 64 (2 ^ (s / 64))), at_ + 2)
    else pure (rm + 8 * b, none, at_ + 1)
  let (distance, at_) ← (match m / 64 with
    | 0 => some ((0 : Int), at_)
    | 1 => (signed code at_ 1).map fun d => (d * step, at_ + 1)
    | _ => (signed code at_ 4).map fun d => (d, at_ + 4) : Option (Int × Nat))
  return (reg, .memory ⟨some base, index, BitVec.ofInt 64 distance⟩, at_)

/-- The place in the code at a distance from the end of the instruction. -/
def target (end_ : Nat) (distance : Int) : Option Nat := if 0 ≤ end_ + distance then some (end_ + distance).toNat else none

def Operand.general : Operand → Option Source
  | .register r => some (.register r)
  | .memory a => some (.memory a)
  | .code _ => none

/-- An operand of a vector instruction whose memory holds `count` bytes. -/
def Operand.vector (operand : Operand) (end_ count : Nat) : Option VectorSource :=
  match operand with
  | .register r => some (.register r)
  | .memory a => some (.memory a count)
  | .code distance => (target end_ distance).map fun at_ => .constant at_ count

/-- An instruction on general registers behind the prefixes. `prefix_` tells whether the prefix of the higher registers
stands there, and `w` whether it names operands of 64 bits. -/
def general (at_ : Nat) (prefix_ w : Bool) (r x b : Nat) : Option (Instruction × Nat) := do
  let op ← byte code at_
  let next := at_ + 1
  if 0x50 ≤ op ∧ op < 0x58 then return (.push (op - 0x50 + 8 * b), next)
  if 0x58 ≤ op ∧ op < 0x60 then return (.pop (op - 0x58 + 8 * b), next)
  if 0xB8 ≤ op ∧ op < 0xC0 ∧ !w then return (.move (op - 0xB8 + 8 * b) (.number (BitVec.ofNat 64 (← unsigned code next 4))), next + 4)
  match op with
  | 0xC3 => return (.return_, next)
  | 0x90 => return (.nothing, next)
  | 0x73 => return (.jumpIf (.below false) (← target (next + 1) (← signed code next 1)), next + 1)
  | 0x79 => return (.jumpIf (.sign false) (← target (next + 1) (← signed code next 1)), next + 1)
  | 0x74 => return (.jumpIf (.zero true) (← target (next + 1) (← signed code next 1)), next + 1)
  | 0x75 => return (.jumpIf (.zero false) (← target (next + 1) (← signed code next 1)), next + 1)
  | 0xEB => return (.jump (← target (next + 1) (← signed code next 1)), next + 1)
  | 0xE9 => return (.jump (← target (next + 4) (← signed code next 4)), next + 4)
  | 0x0F =>
    match ← byte code next with
    | 0x83 => return (.jumpIf (.below false) (← target (next + 5) (← signed code (next + 1) 4)), next + 5)
    | 0x89 => return (.jumpIf (.sign false) (← target (next + 5) (← signed code (next + 1) 4)), next + 5)
    | 0x84 => return (.jumpIf (.zero true) (← target (next + 5) (← signed code (next + 1) 4)), next + 5)
    | 0x85 => return (.jumpIf (.zero false) (← target (next + 5) (← signed code (next + 1) 4)), next + 5)
    | 0x1F => return (.nothing, (← operands code (next + 1) r x b 1).2.2)
    | _ => none
  | 0x31 =>
    let (reg, .register rm, next) ← operands code next r x b 1 | none
    if reg = rm then return (.clear reg, next) else none
  | 0xF6 =>
    let (reg, rm, next) ← operands code next r x b 1
    -- Without a prefix, the numbers 4 to 7 name the second byte of the first four registers.
    let source ← rm.general
    if reg % 8 ≠ 0 ∨ (b = 0 ∧ !prefix_ ∧ source ∈ [4, 5, 6, 7].map Source.register) then none
    return (.testByte source (BitVec.ofNat 8 (← byte code next)), next + 1)
  | 0x84 =>
    let (reg, .register rm, next) ← operands code next r x b 1 | none
    if reg ≠ rm ∨ (!prefix_ ∧ 4 ≤ rm) then none
    return (.testByte (.register rm) 0xFF, next)
  | _ =>
    if !w then
      let (reg, .register rm, next) ← operands code next r x b 1 | none
      return ← match op, reg % 8 with
        | 0x89, _ => some (.moveLow rm reg, next)
        | 0xC1, 4 => (byte code next).map fun n => (.shiftLeftLow rm n, next + 1)
        | 0x83, 4 => (signed code next 1).map fun v => (.andLow rm (BitVec.ofInt 32 v), next + 1)
        | _, _ => none
    if op = 0x05 then return (.add 0 (.number (BitVec.ofInt 64 (← signed code next 4))), next + 4)
    let (reg, rm, next) ← operands code next r x b 1
    match op, rm with
    | 0x89, .register rm => return (.move rm (.register reg), next)
    | 0x89, .memory a => return (.save a reg, next)
    | 0x8B, rm => return (.move reg (← rm.general), next)
    | 0x8D, .memory a => return (.address reg a, next)
    | 0x01, .register rm => return (.add rm (.register reg), next)
    | 0x03, rm => return (.add reg (← rm.general), next)
    | 0x39, .register rm => return (.compare rm (.register reg), next)
    | 0x85, .register rm => if reg = rm then return (.compare rm (.number 0), next) else none
    | 0xC1, .register rm =>
      if reg % 8 = 5 then return (.shiftRight rm (← byte code next), next + 1)
      else if reg % 8 = 4 then return (.shiftLeft rm (← byte code next), next + 1) else none
    | 0xC7, .register rm => if reg % 8 = 0 then return (.move rm (.number (BitVec.ofInt 64 (← signed code next 4))), next + 4) else none
    | 0xFF, .register rm =>
      if reg % 8 = 0 then return (.add rm (.number 1), next) else if reg % 8 = 1 then return (.sub rm (.number 1), next) else none
    | 0xFF, .memory a => if reg % 8 = 1 then return (.subMemory a 1, next) else none
    | 0x81, rm | 0x83, rm =>
      let count := if op = 0x81 then 4 else 1
      let v := BitVec.ofInt 64 (← signed code next count)
      match reg % 8, rm with
      | 0, .register rm => return (.add rm (.number v), next + count)
      | 4, .register rm => return (.and rm v, next + count)
      | 5, .register rm => return (.sub rm (.number v), next + count)
      -- To add a number is to subtract its negative.
      | 0, .memory a => return (.subMemory a (-v), next + count)
      | 5, .memory a => return (.subMemory a v, next + count)
      | 7, .register rm => return (.compare rm (.number v), next + count)
      | _, _ => none
    | _, _ => none

/-- A vector instruction behind the prefix. `map` and `pp` name the group of the encoding, `v` is the register
of the prefix, and `bytes` is the size of a vector. `repeats` tells that a source in memory is one number,
again and again. `evex` tells the two prefixes apart, because a distance of one byte counts in steps behind one of them. -/
def vector (at_ map pp : Nat) (w : Bool) (v bytes r x b : Nat) (evex repeats : Bool) : Option (Instruction × Nat) := do
  let op ← byte code at_
  if map = 1 ∧ pp = 0 ∧ op = 0x77 then if bytes = 16 ∧ v = 0 ∧ !evex then return (.clearUpper, at_ + 1) else none
  -- The bytes that the instruction reads from memory.
  let count := if repeats then (if w then 8 else 4) else match map, op with
    | 2, 0x78 => 1 | 2, 0x58 => 4 | 2, 0x59 => 8 | 2, 0x19 => 8 | 2, 0x5A => 16 | 2, 0x1A => 16 | _, _ => bytes
  let (reg, rm, next) ← operands code (at_ + 1) r x b (if evex then count else 1) true
  -- An instruction with one source leaves the register of the prefix unused, and a processor refuses any
  -- other number than zero there.
  let one (operation : Operation) : Option (Instruction × Nat) := do
    if v ≠ 0 then none
    return (.vector reg bytes operation [← rm.vector next count], next)
  let two (operation : Operation) (extra : Nat := 0) : Option (Instruction × Nat) := do
    return (.vector reg bytes operation [.register v, ← rm.vector (next + extra) count], next + extra)
  -- A processor refuses an aligned move at another address. The code starts at a multiple of 64 bytes, so
  -- the page knows the alignment of a constant, and of no other place in memory.
  let aligned : Bool := match rm with
    | .register _ => true
    | .memory _ => false
    | .code distance => (target next distance).any fun at_ => at_ % bytes = 0
  let save : Option (Instruction × Nat) := if v ≠ 0 then none else match rm with
    | .register rm => some (.vector rm bytes .move [.register reg], next)
    | .memory a => some (.saveVector a bytes reg, next)
    | .code _ => none
  -- A processor refuses the bit of the repeated number beside a register.
  let fromRegister : Bool := match rm with | .register _ => true | _ => false
  if repeats && (fromRegister || !(map = 3 && op = 0xCE)) then none
  match map, pp, op with
  | 1, 0, 0x10 => if evex ∧ w then none else one .move
  | 1, 0, 0x11 => if evex ∧ w then none else save
  | 1, 2, 0x6F => one .move
  | 1, 2, 0x7F => save
  | 1, 1, 0x6F => if aligned then one .move else none
  | 1, 1, 0x7F => if aligned then save else none
  | 1, 3, 0x6F => if evex then one .move else none
  | 1, 3, 0x7F => if evex then save else none
  | 2, 1, 0x78 | 2, 1, 0x58 => if w then none else one .move
  | 2, 1, 0x59 => if w = evex then one .move else none
  | 2, 1, 0x19 => if w = evex ∧ 16 < bytes then one .move else none
  | 2, 1, 0x5A | 2, 1, 0x1A =>
    -- The form with 16 bytes has no register as a source.
    match rm with
    | .register _ => none
    | _ => if w ∨ bytes = 16 then none else one .move
  | 1, 0, 0x57 => if evex ∧ w then none else two .xor
  | 1, 1, 0xEF => two .xor
  | 1, 1, 0xDB => two .and
  | 1, 1, 0xFC => two .add
  | 1, 1, 0x64 => if evex then none else two .greater
  | 1, 1, 0x71 =>
    -- The register field holds a part of the operation, and the prefix names the target.
    if reg % 8 = 2 then return (.vector v bytes (.shiftRight (← byte code next)) [← rm.vector (next + 1) count], next + 1) else none
  | 2, 1, 0x00 => two .lookup
  | 3, 1, 0xCE => if w ∧ (← byte code next) = 0 then two .affine 1 else none
  | 3, 1, 0x25 =>
    if evex ∧ w then return (.vector reg bytes (.ternary (BitVec.ofNat 8 (← byte code next))) [.register reg, .register v, ← rm.vector (next + 1) count], next + 1)
    else none
  | _, _, _ => none

/-- Reads one instruction. The answer holds the place of the next one. -/
def fetch (at_ : Nat) : Option (Instruction × Nat) := do
  let first ← byte code at_
  match first with
  | 0xC5 =>
    let p ← byte code (at_ + 1)
    vector code (at_ + 2) 1 (p % 4) false (15 - p / 8 % 16) (if bit p 2 = 1 then 32 else 16) (1 - bit p 7) 0 0 false false
  | 0xC4 =>
    let p ← byte code (at_ + 1)
    let q ← byte code (at_ + 2)
    vector code (at_ + 3) (p % 32) (q % 4) (bit q 7 = 1) (15 - q / 8 % 16) (if bit q 2 = 1 then 32 else 16)
      (1 - bit p 7) (1 - bit p 6) (1 - bit p 5) false false
  | 0x62 =>
    let p ← byte code (at_ + 1)
    let q ← byte code (at_ + 2)
    let s ← byte code (at_ + 3)
    -- No kernel that this page reads has a mask.
    if s % 8 ≠ 0 ∨ bit s 7 = 1 ∨ bit p 3 = 1 ∨ bit q 2 = 0 then none
    let bytes ← match s / 32 % 4 with | 0 => some 16 | 1 => some 32 | 2 => some 64 | _ => none
    vector code (at_ + 4) (p % 8) (q % 4) (bit q 7 = 1) (15 - q / 8 % 16 + 16 * (1 - bit s 3)) bytes
      (1 - bit p 7 + 2 * (1 - bit p 4)) (1 - bit p 6) (1 - bit p 5) true (bit s 4 = 1)
  | _ =>
    -- Prefixes stand in front of instructions that do nothing, and nowhere else.
    if first = 0x66 ∨ first = 0x2E then
      let rec skip (fuel at_ : Nat) : Option (Instruction × Nat) := match fuel with
        | 0 => none
        | fuel + 1 => do
          let b ← byte code at_
          if b = 0x66 ∨ b = 0x2E then skip fuel (at_ + 1)
          else match ← general code at_ false false 0 0 0 with
            | (.nothing, next) => return (.nothing, next)
            | _ => none
      skip 15 at_
    else if 0x40 ≤ first ∧ first < 0x50 then general code (at_ + 1) true (bit first 3 = 1) (bit first 2) (bit first 1) (bit first 0)
    else general code at_ false false 0 0 0

/-- The program of a piece of machine code. -/
def program (code : ByteArray) : Program where
  fetch := fetch code
  byte k := (code[k]?).map fun b => b.toBitVec

end Kernels.X86
