import KernelProofs.Claims

/-!
A caller can keep the rules of `Claim.Ready`. Without this page, the rules could contradict each other, and a
statement about calls that cannot exist would say nothing.
-/

namespace Kernels.Example

/-- Two inputs and one output, with vectors of 64 bytes. -/
def claim : Claim := ⟨2, 1, 64, 64, 256, none, none, false⟩

/-- The factors 3 and 7. -/
def factor (f : Nat) : Word := matrixOf (if f = 0 then 3 else 7)

/-- The address of a buffer. -/
def buffer (r : Nat) : Word := BitVec.ofNat 64 (0x10000 * (r + 1))

def registers (r : Nat) : Word :=
  match r with
  | 7 => 0x1000 | 6 => 0x2000 | 2 => 0x3000 | 1 => 16 | 8 => 100 | 4 => 0x8000 | _ => 0

/-- The factors at 0x1000, the headers of the inputs at 0x2000, and the header of the output at 0x3000. -/
def memory (a : Word) : Byte :=
  let n := a.toNat
  if n < 0x1010 ∧ 0x1000 ≤ n then byteOf (factor ((n - 0x1000) / 8)) (n % 8)
  else if n < 0x2030 ∧ 0x2000 ≤ n ∧ (n - 0x2000) % 24 < 8 then byteOf (buffer ((n - 0x2000) / 24)) ((n - 0x2000) % 24)
  else if n < 0x3008 ∧ 0x3000 ≤ n then byteOf (buffer 2) (n % 8)
  else BitVec.ofNat 8 n

def call : Call := ⟨⟨registers, fun _ _ => 0, none, none, none, memory⟩, buffer, factor⟩

/-- The caller gives the right to write only for the stack and for the output. -/
def rights : Rights where
  read _ := true
  write a := (0x7F00 ≤ a.toNat && a.toNat < 0x8000) || (0x30010 ≤ a.toNat && a.toNat < 0x30074)

instance (a : Word) : Decidable (claim.InFrame call a) := inferInstanceAs (Decidable (_ < _))
instance (o : Nat) (a : Word) : Decidable (claim.InOutput call o a) := inferInstanceAs (Decidable (_ < _))
instance (a : Word) : Decidable (claim.Kept call a) := inferInstanceAs (Decidable (_ ∧ _))
instance (a : Word) : Decidable (claim.ReadOnly call rights a) := inferInstanceAs (Decidable (_ ∧ _))

theorem ready : claim.Ready call rights where
  inputHeaders := by decide +kernel
  outputHeaders := by decide +kernel
  matrices _ _ := by decide +kernel
  tables _ _ h := by cases h
  fixed _ h := by cases h
  inputs := by decide +kernel
  outputs := by decide +kernel
  stack := by decide +kernel
  back := by decide +kernel

end Kernels.Example
